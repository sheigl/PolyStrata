// expert_cache_test.cpp - the expert cache's LRU policy, on the CPU (no device): ExpertCache (src/expert_cache.cpp).
//
//   strata_vulkan_expert_cache_test
//
// The story's cases: the eviction order (least recently used first, and a slot is reused before a free slot is left
// behind), the rule that an eviction may never take a slot holding one of the current layer's picks (all of them have
// to stay readable until the layer's matvecs are done), and the hit accounting.  Every expectation is a property of
// the policy the model relies on, not a recorded trace, so a changed implementation has to keep the behaviour.
//
// The other cases: a full cache (slots == n_expert) never evicts; a pick repeated within one plan points both picks at
// one slot; and a cache with fewer slots than picks refuses rather than placing two picks in one slot.
#include "expert_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

using strata::vk::ExpertCache;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("  FAILED: %s\n", what);
        ++failures;
    }
}

// The eight picks a Gemma 4 layer's router makes.
const std::vector<int32_t> kPicks0 = {0, 1, 2, 3, 4, 5, 6, 7};

std::vector<int32_t> picks(std::initializer_list<int32_t> ids) { return std::vector<int32_t>(ids); }

// A cache of `slots` slots over 32 experts, filled with experts 0..7 by a first plan.  Returns the cache by value.
ExpertCache filled(uint32_t slots) {
    ExpertCache cache(slots, 32);
    cache.plan(kPicks0);
    return cache;
}

void test_first_token_is_all_misses() {
    ExpertCache cache(12, 32);
    const auto& plan = cache.plan(kPicks0);
    bool all_miss = true;
    bool distinct = true;
    for (size_t e = 0; e < plan.size(); ++e) {
        all_miss = all_miss && !plan[e].hit && plan[e].slot == e;   // empty slots are taken in index order
        for (size_t o = 0; o < e; ++o) distinct = distinct && plan[e].slot != plan[o].slot;
    }
    check(all_miss, "the first token misses every pick");
    check(distinct, "each pick of the first token takes its own slot");
    check(cache.hits() == 0 && cache.misses() == kPicks0.size(), "hits and misses count the first token's picks");
    check(cache.evictions() == 0, "filling empty slots evicts nothing");
}

void test_second_token_hits() {
    ExpertCache cache = filled(12);
    const auto& plan = cache.plan(kPicks0);
    bool all_hit = true;
    for (size_t e = 0; e < plan.size(); ++e) all_hit = all_hit && plan[e].hit && plan[e].slot == e;
    check(all_hit, "the same picks next token all hit the same slots");
    check(cache.hits() == kPicks0.size(), "the second token's picks are hits");
    check(cache.misses() == kPicks0.size(), "and nothing else was counted as a miss");
}

// A free slot is taken before any resident expert is evicted, even when the resident one is older.
void test_free_slot_before_a_victim() {
    ExpertCache cache = filled(12);
    const auto& plan = cache.plan(picks({0, 1, 2, 3, 4, 5, 6, 20}));
    check(!plan[7].hit, "expert 20 is not resident");
    check(plan[7].slot == 8, "expert 20 takes the first free slot (8), not expert 7's slot");
    check(cache.occupant(7) == 7, "expert 7 was not evicted while a free slot existed");
    check(cache.evictions() == 0, "no eviction was needed");
}

// The eviction order is least recently used first.  Slots 0..11 hold experts 0..7 then 8..11 (two more tokens with
// four new picks each); the LRU order after that is 0,1,2,3,4,5,6,7,8,9,10,11 by tick, so a plan of eight new experts
// must take 0..7's slots in that order.
void test_eviction_order_is_lru() {
    ExpertCache cache = filled(12);
    cache.plan(picks({8, 9, 10, 11, 0, 1, 2, 3}));   // fills 8..11, then hits 0..3 (their ticks become newest)
    // Now the LRU order of the residents is: 4 (slot 4), 5, 6, 7, then 8 (slot 8), 9, 10, 11, then 0, 1, 2, 3.
    const auto& plan = cache.plan(picks({20, 21, 22, 23, 24, 25, 26, 27}));
    check(!plan[0].hit, "eight unpicked experts all miss");
    check(plan[0].slot == 4, "the first victim is the least recently used slot (expert 4 in slot 4)");
    check(plan[1].slot == 5, "then expert 5's slot");
    check(plan[2].slot == 6 && plan[3].slot == 7, "then experts 6 and 7's slots");
    check(plan[4].slot == 8 && plan[7].slot == 11, "then the slots 8..11 that experts 8..11 held");
    check(cache.evictions() == 8, "eight evictions for eight new experts");
    bool victims_were_4_to_11 = true;
    for (uint32_t slot = 0; slot < 12; ++slot) {
        const int32_t held = cache.occupant(slot);
        victims_were_4_to_11 = victims_were_4_to_11 && (held == 20 + static_cast<int32_t>(slot) - 4 || held == slot);
    }
    check(victims_were_4_to_11, "only experts 4..11 lost their slots: 0..3 were the most recently used");
}

// The rule that keeps a token correct: with only eight slots, a token whose picks are half hits and half misses may
// only evict the four experts it did not pick.  The current picks must all be resident when the plan returns.
void test_never_evicts_a_current_pick() {
    ExpertCache cache = filled(8);
    check(cache.slots() == 8, "eight slots");
    const auto& plan = cache.plan(picks({0, 1, 2, 3, 10, 11, 12, 13}));
    bool hits_stay = true;
    bool misses_evict_the_unpicked = true;
    for (uint32_t e = 0; e < 4; ++e) {
        hits_stay = hits_stay && plan[e].hit && plan[e].slot == e;
        misses_evict_the_unpicked = misses_evict_the_unpicked && !plan[4 + e].hit && plan[4 + e].slot == 4 + e;
    }
    check(hits_stay, "the four resident picks stay in their slots");
    check(misses_evict_the_unpicked, "the four misses take exactly the slots of experts 4..7, which this token did not pick");
    bool all_current_resident = true;
    for (uint32_t e = 0; e < 4; ++e) {
        all_current_resident = all_current_resident && cache.slot_of(static_cast<uint32_t>(e)) == static_cast<int32_t>(e);
    }
    for (uint32_t e = 0; e < 4; ++e) {
        all_current_resident = all_current_resident && cache.slot_of(10 + e) == static_cast<int32_t>(4 + e);
    }
    check(all_current_resident, "all eight of the token's picks are resident when the plan returns");
    check(cache.slot_of(4) == -1 && cache.slot_of(7) == -1, "the four experts it displaced are no longer resident");
    check(cache.evictions() == 4, "four evictions");
}

// With slots == n_expert every expert is resident: only the first token misses, and no eviction can ever run.
void test_full_cache_never_evicts() {
    ExpertCache cache(32, 32);
    check(cache.full(), "slots == n_expert is the full cache");
    cache.plan(kPicks0);
    check(cache.misses() == kPicks0.size() && cache.hits() == 0, "the first token fills eight experts");
    const auto& plan = cache.plan(kPicks0);
    bool all_hit = true;
    for (size_t e = 0; e < plan.size(); ++e) all_hit = all_hit && plan[e].hit && plan[e].slot == e;
    check(all_hit, "the second token hits all eight, each in its own id's slot");
    for (uint32_t e = 0; e < 32; e += 4) {
        const auto& other = cache.plan({static_cast<int32_t>(e), static_cast<int32_t>(e + 1)});
        check(other[0].slot == e && other[1].slot == e + 1, "an expert's slot is its own id");
        check(cache.evictions() == 0, "a full cache evicts nothing");
    }
}

// A forced duplicate pick (--force-expert can produce one) is the same expert twice: one slot, one miss, one hit.
void test_duplicate_picks_share_a_slot() {
    ExpertCache cache(12, 32);
    const auto& plan = cache.plan(picks({5, 5, 1, 2, 3, 4, 6, 7}));
    check(plan[0].slot == plan[1].slot, "the same expert picked twice is one slot");
    check(!plan[0].hit && plan[1].hit, "the first occurrence misses and the second hits");
    check(cache.misses() == 7 && cache.hits() == 1, "the accounting counts one miss for the duplicate expert");
}

// A layer with fewer slots than picks cannot hold a whole token: the model refuses that layout, and so does plan().
void test_too_few_slots_refuses() {
    ExpertCache cache(4, 32);
    bool threw = false;
    try {
        cache.plan(kPicks0);
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "eight picks for four slots throws instead of overwriting a pick's slot");

    ExpertCache none;   // the default cache a layer that fell back to S5 holds
    threw = false;
    try {
        none.plan(kPicks0);
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "a cache with no slots throws on any pick");
    check(none.slots() == 0 && !none.full(), "the default cache reports itself as empty");
}

// An expert id outside the layer's experts is a caller bug, not something to place.
void test_bad_expert_refuses() {
    ExpertCache cache(12, 32);
    bool threw = false;
    try {
        cache.plan(picks({0, 1, 2, 3, 4, 5, 6, 32}));
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "expert 32 of 32 experts throws");
}

// Many tokens of the same eight picks against a 16-slot cache: the first token misses each, then every token hits.
void test_repeated_tokens_stay_hot() {
    ExpertCache cache(16, 128);
    cache.plan(kPicks0);
    uint64_t hits_before = cache.hits();
    for (int token = 0; token < 40; ++token) cache.plan(kPicks0);
    check(cache.hits() - hits_before == 40 * kPicks0.size(), "forty repeats of the same picks are all hits");
    check(cache.evictions() == 0, "a working set that fits is never evicted");
}

// The CPU-miss tier's resident set: preload() makes exactly those experts resident without a plan(), and a later
// plan() sees them as hits.  A refused list changes nothing.
void test_preload_resident_set() {
    ExpertCache cache(8, 32);
    cache.preload({7, 3, 20});
    check(cache.slot_of(7) == 0 && cache.slot_of(3) == 1 && cache.slot_of(20) == 2, "preload places its list in slots");
    check(cache.occupant(0) == 7 && cache.occupant(2) == 20 && cache.occupant(3) == -1, "preload leaves the rest free");
    check(cache.hits() == 0 && cache.misses() == 0 && cache.evictions() == 0, "preload is not a token's plan");

    bool threw = false;
    try {
        cache.preload({1, 1});
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "a duplicated resident expert throws");
    threw = false;
    try {
        cache.preload({1, 32});
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "a resident expert outside the layer throws");
    threw = false;
    try {
        cache.preload({0, 1, 2, 3, 4, 5, 6, 7, 8});
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "more residents than slots throws");
    check(cache.slot_of(7) == 0 && cache.slot_of(3) == 1 && cache.slot_of(20) == 2, "a refused preload changes nothing");

    const std::vector<ExpertCache::Choice>& choices = cache.plan({7, 3, 20, 0, 1, 2, 4, 5});
    check(choices[0].hit && choices[0].slot == 0 && choices[1].hit && choices[1].slot == 1 && choices[2].hit &&
              choices[2].slot == 2,
          "the preloaded experts are plan hits in their slots");
    check(!choices[3].hit && cache.evictions() == 0, "a new pick takes a free slot, never a resident one");
}

}  // namespace

int main() {
    test_first_token_is_all_misses();
    test_second_token_hits();
    test_free_slot_before_a_victim();
    test_eviction_order_is_lru();
    test_never_evicts_a_current_pick();
    test_full_cache_never_evicts();
    test_duplicate_picks_share_a_slot();
    test_too_few_slots_refuses();
    test_bad_expert_refuses();
    test_repeated_tokens_stay_hot();
    test_preload_resident_set();
    if (failures != 0) {
        std::printf("%d expert cache check(s) failed\n", failures);
        return 1;
    }
    std::printf("expert cache checks passed\n");
    return 0;
}

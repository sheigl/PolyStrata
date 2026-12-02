// expert_cache.cpp - see expert_cache.hpp.
#include "expert_cache.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace strata::vk {

ExpertCache::ExpertCache(uint32_t slots, uint32_t n_expert)
    : slots_(slots),
      n_expert_(n_expert),
      occupant_(slots, -1),
      slot_of_(n_expert, -1),
      last_used_(slots, 0),
      in_picks_(n_expert, 0) {}

void ExpertCache::preload(const std::vector<int32_t>& experts) {
    if (experts.size() > slots_) {
        throw std::logic_error("expert cache: " + std::to_string(experts.size()) + " resident experts for only " +
                               std::to_string(slots_) + " slots");
    }
    std::vector<uint8_t> seen(n_expert_, 0);
    for (const int32_t id : experts) {
        if (id < 0 || static_cast<uint32_t>(id) >= n_expert_) {
            throw std::logic_error("expert cache: expert " + std::to_string(id) + " is outside " +
                                   std::to_string(n_expert_) + " experts");
        }
        if (seen[static_cast<size_t>(id)] != 0) {
            throw std::logic_error("expert cache: expert " + std::to_string(id) + " is in the resident list twice");
        }
        seen[static_cast<size_t>(id)] = 1;
    }
    // Validated first, so a refused list leaves the previous residents alone.
    std::fill(occupant_.begin(), occupant_.end(), -1);
    std::fill(slot_of_.begin(), slot_of_.end(), -1);
    std::fill(last_used_.begin(), last_used_.end(), 0);
    for (size_t i = 0; i < experts.size(); ++i) {
        const int32_t id = experts[i];
        occupant_[i] = id;
        slot_of_[static_cast<size_t>(id)] = static_cast<int32_t>(i);
        last_used_[i] = ++tick_;
    }
}

const std::vector<ExpertCache::Choice>& ExpertCache::plan(const std::vector<int32_t>& picks) {
    if (picks.size() > slots_) {
        throw std::logic_error("expert cache: " + std::to_string(picks.size()) + " picks for only " +
                               std::to_string(slots_) + " slots (a layer needs at least one slot per pick)");
    }
    for (const int32_t id : picks) {
        if (id < 0 || static_cast<uint32_t>(id) >= n_expert_) {
            throw std::logic_error("expert cache: expert " + std::to_string(id) + " is outside " +
                                   std::to_string(n_expert_) + " experts");
        }
    }
    // Marked only after every id is known good: a throw above must not leave a mark behind for the next plan.
    for (const int32_t id : picks) in_picks_[static_cast<size_t>(id)] = 1;   // every pick of this token, not just the
                                                                            // ones placed so far

    choices_.assign(picks.size(), Choice{});
    plan_evictions_ = 0;
    for (size_t e = 0; e < picks.size(); ++e) {
        const uint32_t id = static_cast<uint32_t>(picks[e]);
        Choice& choice = choices_[e];
        const int32_t home = slot_of_[id];
        uint32_t slot = 0;
        if (full()) {
            // Every expert is resident in its own slot: the first token fills it, every later one hits.
            slot = id;
            choice.hit = home == static_cast<int32_t>(id);
            if (!choice.hit) {
                slot_of_[id] = static_cast<int32_t>(id);
                occupant_[id] = static_cast<int32_t>(id);
            }
        } else if (home >= 0) {
            slot = static_cast<uint32_t>(home);
            choice.hit = true;
            last_used_[slot] = ++tick_;
        } else {
            // A miss.  An empty slot costs nothing, so it is taken before any victim; otherwise the victim is the
            // least recently used slot whose expert is not one of this token's picks.
            int32_t victim = -1;
            for (uint32_t s = 0; s < slots_ && victim < 0; ++s) {
                if (occupant_[s] < 0) victim = static_cast<int32_t>(s);
            }
            if (victim < 0) {
                uint64_t oldest = std::numeric_limits<uint64_t>::max();
                for (uint32_t s = 0; s < slots_; ++s) {
                    const int32_t other = occupant_[s];
                    if (other < 0 || in_picks_[static_cast<size_t>(other)] != 0) continue;
                    if (last_used_[s] < oldest) {
                        oldest = last_used_[s];
                        victim = static_cast<int32_t>(s);
                    }
                }
            }
            if (victim < 0) {
                // Unreachable while slots_ >= picks, which plan() checked above: the resident picks are at most
                // picks.size() distinct slots, so at least one slot is free or evictable.
                throw std::logic_error("expert cache: no free or evictable slot for expert " + std::to_string(id));
            }
            slot = static_cast<uint32_t>(victim);
            if (occupant_[slot] >= 0) {
                slot_of_[static_cast<size_t>(occupant_[slot])] = -1;
                ++evictions_;
                ++plan_evictions_;
            }
            occupant_[slot] = static_cast<int32_t>(id);
            slot_of_[id] = static_cast<int32_t>(slot);
            last_used_[slot] = ++tick_;
            choice.hit = false;
        }
        choice.slot = slot;
        if (choice.hit) {
            ++hits_;
        } else {
            ++misses_;
        }
    }

    for (const int32_t id : picks) in_picks_[static_cast<size_t>(id)] = 0;
    return choices_;
}

int32_t ExpertCache::occupant(uint32_t slot) const {
    if (slot >= occupant_.size()) throw std::logic_error("expert cache: slot " + std::to_string(slot) + " is out of range");
    return occupant_[slot];
}

int32_t ExpertCache::slot_of(uint32_t expert) const {
    if (expert >= slot_of_.size()) {
        throw std::logic_error("expert cache: expert " + std::to_string(expert) + " is out of range");
    }
    return slot_of_[expert];
}

}  // namespace strata::vk

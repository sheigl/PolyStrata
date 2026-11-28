// loop_test.cpp - the 24-as-48 visit plan, without a model.
#include "loop.hpp"

#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

bool check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAILED: %s\n", what);
    }
    return ok;
}

template <typename F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

}  // namespace

int main() {
    bool ok = true;
    std::vector<bool> window(24, true);
    for (int il : {5, 11, 17, 23}) {
        window[il] = false;
    }
    const auto plan = strata::vk::LoopPlan::make(24, 6, 18, 3, window);
    ok = check(plan.visits().size() == 48, "48 visits") && ok;
    ok = check(plan.window_visits() == 40 && plan.full_visits() == 8, "40 window and 8 full visits") && ok;
    ok = check(strata::vk::describe(plan) == "0 1 2 3 4 5 [6..17]x3 18 19 20 21 22 23", "the visit order line") && ok;

    bool slots = true;
    bool order = true;
    for (uint32_t i = 0; i < plan.visits().size(); ++i) {
        slots = slots && plan.visits()[i].slot == i;
    }
    for (uint32_t i = 0; i < 6; ++i) {
        order = order && plan.visits()[i].layer == i && plan.visits()[i].pass == 0;
    }
    for (uint32_t pass = 0; pass < 3; ++pass) {
        for (uint32_t layer = 6; layer < 18; ++layer) {
            const auto& visit = plan.visits()[6 + pass * 12 + (layer - 6)];
            order = order && visit.layer == layer && visit.pass == pass;
        }
    }
    for (uint32_t i = 0; i < 6; ++i) {
        const auto& visit = plan.visits()[42 + i];
        order = order && visit.layer == 18 + i && visit.pass == 0;
    }
    ok = check(slots, "every visit has its own slot") && ok;
    ok = check(order, "the order is prefix, three cores, suffix") && ok;

    ok = check(throws([] { (void)strata::vk::LoopPlan::make(24, 6, 18, 1, std::vector<bool>(24, true)); }),
               "one pass is refused") &&
         ok;
    ok = check(throws([] { (void)strata::vk::LoopPlan::make(24, 0, 18, 3, std::vector<bool>(24, true)); }),
               "a loop from layer 0 is refused") &&
         ok;
    ok = check(throws([] { (void)strata::vk::LoopPlan::make(24, 6, 25, 3, std::vector<bool>(24, true)); }),
               "a loop past the layers is refused") &&
         ok;
    ok = check(throws([] { (void)strata::vk::LoopPlan::make(24, 6, 18, 3, std::vector<bool>(23, true)); }),
               "a short window pattern is refused") &&
         ok;

    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}

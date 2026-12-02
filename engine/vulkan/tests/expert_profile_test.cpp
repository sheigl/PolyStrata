// expert_profile_test.cpp - the CPU-miss tier's resident-set ranking, on the host (no card, no GGUF):
// ExpertProfile (src/expert_profile.cpp).
//
// The format is the reference engine's "layer expert count" lines.  The checks are the properties the model relies
// on: a write/read round trip, out-of-range and zero entries ignored, the top-N order with ties going to the lower id,
// the fill with unused ids so a caller always gets a full resident set, and the refusals.
#include "expert_profile.hpp"

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::vk::ExpertProfile;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("  FAILED: %s\n", what);
        ++failures;
    }
}

bool same(const std::vector<int32_t>& got, const std::vector<int32_t>& want) {
    if (got.size() != want.size()) return false;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != want[i]) return false;
    }
    return true;
}

std::string temp_path(const char* name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

}  // namespace

int main() {
    {
        ExpertProfile p(2, 5);
        check(p.layers() == 2 && p.experts() == 5 && p.use(0, 0) == 0, "a fresh profile is all zero");
        p.add(0, 3, 7);
        p.add(0, 1, 7);
        p.add(1, 4, 2);
        check(p.use(0, 3) == 7 && p.use(1, 4) == 2, "add counts per layer and expert");

        const std::vector<int32_t> top0 = p.top(0, 3);
        check(same(top0, {1, 3, 0}), "ties go to the lower id, then the unused ids fill the list");
        const std::vector<int32_t> top_one = p.top(1, 5);
        check(same(top_one, {4, 0, 1, 2, 3}), "one used expert first, the rest by id");
        check(p.top(2, 3).empty(), "a layer outside the profile has no ranking");

        const std::string path = temp_path("expert_profile_roundtrip.txt");
        p.write(path);
        ExpertProfile q(2, 5);
        q.read(path);
        check(q.use(0, 3) == 7 && q.use(0, 1) == 7 && q.use(1, 4) == 2, "the round trip keeps every count");
        check(q.use(0, 0) == 0 && q.use(1, 0) == 0, "the round trip writes no zero count");
        std::remove(path.c_str());
    }
    {
        // A hand-written file in the reference's format: extra whitespace, out-of-range ids, zero/negative counts and
        // a malformed line are all skipped, and a later line for the same pair replaces the count.
        const std::string path = temp_path("expert_profile_input.txt");
        std::FILE* f = std::fopen(path.c_str(), "w");
        check(f != nullptr, "the temporary profile opens");
        if (f != nullptr) {
            std::fputs("0 2 9\n 1 1 4\n0 9 100\n2 0 5\n0 2 11\n0 0 0\nnot a line\n", f);
            std::fclose(f);
        }
        ExpertProfile p(2, 4);
        p.read(path);
        check(p.use(0, 2) == 11, "a later line replaces the earlier count");
        check(p.use(1, 1) == 4, "a line with leading spaces is read");
        check(p.use(0, 0) == 0, "a zero count is ignored");
        const std::vector<int32_t> top = p.top(0, 4);
        check(same(top, {2, 0, 1, 3}), "the hand-written ranking is deterministic");
        std::remove(path.c_str());
    }
    {
        ExpertProfile p(1, 2);
        bool threw = false;
        try {
            p.read(temp_path("this_profile_does_not_exist.txt"));
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "a missing profile file throws");
        threw = false;
        try {
            p.write(std::filesystem::temp_directory_path().string());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "a directory as the output path throws");
    }

    if (failures != 0) {
        std::printf("%d expert profile check(s) failed\n", failures);
        return 1;
    }
    std::printf("expert profile checks passed\n");
    return 0;
}

#!/usr/bin/env python3
"""cpu_experts_check.py - the CPU-miss expert tier's token ids against the all-GPU path's.

    python3 engine/vulkan/tools/cpu_experts_check.py --runner build-vulkan/strata_vulkan_gemma4_run
    python3 engine/vulkan/tools/cpu_experts_check.py --runner ... --write-profile --adaptive

The tier changes arithmetic (float products on the host where the card runs its matvec shaders), so the gate is the
ids it generates, not raw logits (docs/VULKAN_NEXT.md §0.3).  The base arms are a 128-token greedy decode, a
64-token sampled decode, and a ~1,000-token prompt through the grouped/batched path at --prompt-batch 256.  With
--adaptive two more arms run the same 128 greedy and 64 sampled decodes with --cpu-experts --cpu-adaptive, i.e. the
runner collects the 6-token prompt's own picks and preloads the hot set before the decode.  Every arm starts the
runner twice with --dump-ids: once with the default all-GPU path and once with --cpu-experts.  The two id lists must
be identical; a mismatch prints the first differing index and both sequences.

--write-profile sends the all-GPU greedy run's per-(layer, expert) counts (--dump-expert-use) to a temporary file and
passes it to the CPU runs with --expert-profile, so the resident-set path is covered too.  Without it the CPU runs use
the tier's default resident set (each layer's first slots).

The model comes from STRATA_VK_MODEL or --model; without it the script exits 77, the project's skip code.  Python 3
standard library only.
"""

import argparse
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
VULKAN_DIR = os.path.dirname(HERE)
REPO_DIR = os.path.dirname(os.path.dirname(VULKAN_DIR))
DEFAULT_RUNNER = os.path.join(REPO_DIR, "build-vulkan", "strata_vulkan_gemma4_run")
PROMPT = "The capital of France is"
LONG_PROMPT = (
    "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. "
    "The capital of Spain is Madrid. The capital of Portugal is Lisbon. The capital of Belgium is Brussels. "
    "The capital of the Netherlands is Amsterdam. The capital of Austria is Vienna. The capital of Poland is Warsaw. "
    "The capital of Sweden is Stockholm. The capital of Norway is Oslo. The capital of Denmark is Copenhagen. "
) * 12

GREEDY = {"name": "greedy", "count": 128, "extra": ["--temp", "0", "--ignore-eos"]}
SAMPLED = {
    "name": "sampled",
    "count": 64,
    "extra": ["--temp", "0.8", "--top-k", "40", "--top-p", "0.95", "--seed", "1234", "--ignore-eos"],
}
# The grouped/batched prompt path: a ~1,000-token prompt in 256-row chunks.  The same cross-prompt profile is used.
BATCH = {
    "name": "batch-256",
    "count": 8,
    "prompt": LONG_PROMPT,
    "extra": ["--temp", "0", "--ignore-eos", "--prompt-batch", "256"],
}
# Workstream A: the same two decodes with the prompt's own picks preloaded after the prompt.
ADAPTIVE_GREEDY = dict(GREEDY, name="adaptive-greedy", adaptive=True)
ADAPTIVE_SAMPLED = dict(SAMPLED, name="adaptive-sampled", adaptive=True)


def run(runner, model, case, ids_path, cpu, profile=None, profile_out=None):
    command = [runner, "--model", model, "--prompt", case.get("prompt", PROMPT), "-n", str(case["count"])]
    command += case["extra"]
    command += ["--dump-ids", ids_path]
    if cpu:
        command.append("--cpu-experts")
        if case.get("adaptive"):
            command.append("--cpu-adaptive")
        if profile:
            command += ["--expert-profile", profile]
    if profile_out:
        command += ["--dump-expert-use", profile_out]
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if done.returncode != 0:
        sys.stderr.write(done.stderr.decode("utf-8", "replace")[-2000:])
        raise RuntimeError("the runner exited %d" % done.returncode)
    with open(ids_path, "r", encoding="ascii") as f:
        return f.read().strip()


def compare(what, gpu_ids, cpu_ids):
    if gpu_ids == cpu_ids:
        print("%s: MATCH (%d ids)" % (what, len(gpu_ids.split(",")) if gpu_ids else 0))
        return True
    gpu = gpu_ids.split(",") if gpu_ids else []
    cpu = cpu_ids.split(",") if cpu_ids else []
    at = 0
    while at < min(len(gpu), len(cpu)) and gpu[at] == cpu[at]:
        at += 1
    print("%s: MISMATCH at token %d" % (what, at))
    print("  all-GPU: %s" % ",".join(gpu[max(0, at - 3) : at + 4]))
    print("  CPU    : %s" % ",".join(cpu[max(0, at - 3) : at + 4]))
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", default=DEFAULT_RUNNER)
    parser.add_argument("--model", default=os.environ.get("STRATA_VK_MODEL", ""))
    parser.add_argument("--adaptive", action="store_true",
                        help="also run the 128 greedy and 64 sampled arms with --cpu-experts --cpu-adaptive")
    parser.add_argument("--write-profile", action="store_true",
                        help="let the all-GPU greedy run write a profile the CPU runs then use")
    parser.add_argument("--profile", default="", help="a profile for the CPU runs (with --write-profile: where to write it)")
    args = parser.parse_args()

    model = args.model
    if not model:
        print("SKIPPED: no model (set STRATA_VK_MODEL or pass --model)")
        return 77
    if not os.path.exists(args.runner):
        print("no runner at %s" % args.runner)
        return 1
    tmp = tempfile.mkdtemp(prefix="strata-vk4-cpu-experts-")
    profile = args.profile if args.profile else os.path.join(tmp, "expert_use.txt")
    ok = True
    cases = [GREEDY, SAMPLED, BATCH]
    if args.adaptive:
        cases += [ADAPTIVE_GREEDY, ADAPTIVE_SAMPLED]
    for case in cases:
        gpu_path = os.path.join(tmp, case["name"] + ".gpu.ids")
        cpu_path = os.path.join(tmp, case["name"] + ".cpu.ids")
        write_profile = args.write_profile and case is GREEDY
        gpu_ids = run(args.runner, model, case, gpu_path, False, profile_out=profile if write_profile else None)
        cpu_ids = run(args.runner, model, case, cpu_path, True,
                      profile=profile if (args.write_profile or args.profile) else None)
        ok = compare(case["name"] + " (%d tokens)" % case["count"], gpu_ids, cpu_ids) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

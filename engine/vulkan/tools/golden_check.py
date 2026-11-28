#!/usr/bin/env python3
"""golden_check.py - the Gemma 4 runner's greedy output against llama.cpp's, byte for byte.

    python3 engine/vulkan/tools/golden_check.py --model MODEL.gguf [--llama-bin DIR]
    python3 engine/vulkan/tools/golden_check.py --model MODEL.gguf --write-golden

For every case in CASES the runner is started with `--temp 0 --ignore-eos --dump-text` and its text is compared with
tests/golden/<case>.txt.  Exit 0 when every case matches, 1 on a mismatch (printing the first differing byte and both
texts), 77 when no model is configured (STRATA_VK_MODEL unset and no --model), the project's skip code.

--write-golden regenerates the golden files from llama.cpp with the reference command:

    llama-completion --jinja -no-cnv -m MODEL -p PROMPT -n N --samplers temperature --temp 0 --ignore-eos
        --repeat-penalty 1.0 -t 16 -c 2048 -ngl 0 --no-warmup --no-display-prompt --simple-io --color off

`-no-cnv` is load-bearing (without it the completion tool applies the model's chat template) and so is `--jinja`
(without it startup aborts on this file's custom template).  llama-completion ends its stdout with a LOG("\\n\\n")
whatever the model produced, so --write-golden drops exactly those two bytes and nothing else; the stored file is the
generated text alone, which is what --dump-text writes.

A case is only written when llama.cpp's own greedy text is the same with `-ub 1` (one prompt token a batch, the shape
this port has: no batched prefill yet) and with fp32 KV (what this port stores where the reference keeps fp16).  A
16-token greedy continuation of this instruct model on a raw prompt is full of near-ties, so a prompt that flips under
those would measure llama.cpp's numerics rather than this port's arithmetic.  Rejected prompts, their top-2 gaps and
llama.cpp's variants are recorded in .opencode/plan/vk4-gemma4-vulkan.md section 9.

Python 3 standard library only.
"""

import argparse
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
VULKAN_DIR = os.path.dirname(HERE)
GOLDEN_DIR = os.path.join(VULKAN_DIR, "tests", "golden")
REPO_DIR = os.path.dirname(os.path.dirname(VULKAN_DIR))
DEFAULT_RUNNER = os.path.join(REPO_DIR, "build-vulkan", "strata_vulkan_gemma4_run")

# The golden cases: (name, prompt, tokens to generate).
#   capital  the case the plan records: a correct answer, then the degeneration of an instruct model on a raw prompt.
#   unicode  a newline and non-ASCII text in the prompt ("Ueber den Wolken" with its umlaut and an LF), which the
#            tokenizer has to split into ids llama.cpp agrees with.
#   code     a code prompt, whose continuation is punctuation-heavy.
#   eog_ban  a prompt with a newline and the model's channel markers, where the largest raw logit is an EOG token
#            (106, <turn|>): with --ignore-eos llama.cpp bans every EOG logit (common/common.cpp:1362-1375), so the
#            greedy first token is 1030 (" It").  This is the regression case for that ban.
CASES = [
    ("capital", "The capital of France is", 16),
    ("unicode", "\u00dcber den Wolken:\ngrenzenlos", 16),
    ("code", "def fib(n):", 16),
    ("eog_ban", "What is the chemical symbol for gold?\n<|channel>thought\n<channel|>The chemical symbol for gold is **Au**.", 4),
]

# The knobs llama.cpp's own greedy text is checked against when a golden file is written: `-ub 1` prefills one token a
# batch, which is the shape this port has (no batched prefill yet), and fp32 KV is what this port stores where the
# reference keeps fp16.  A prompt whose continuation flips under either of those is a reference-numerics lottery, not
# a test of this port, and --write-golden refuses it and says why.  llama.cpp's `-fa off` is not part of the gate: its
# CPU flash-attention path changes the reference's text on almost every prompt, and the port matches the default
# command on all three cases anyway; the measured numbers are in the plan's section 9.
STABILITY_VARIANTS = [["-ub", "1"], ["-ctk", "f32", "-ctv", "f32"]]


def llama_command(llama_bin, model, prompt, count):
    return [
        os.path.join(llama_bin, "llama-completion"),
        "--jinja",
        "-no-cnv",
        "-m",
        model,
        "-p",
        prompt,
        "-n",
        str(count),
        "--samplers",
        "temperature",
        "--temp",
        "0",
        "--ignore-eos",
        "--repeat-penalty",
        "1.0",
        "-t",
        "16",
        "-c",
        "2048",
        "-ngl",
        "0",
        "--no-warmup",
        "--no-display-prompt",
        "--simple-io",
        "--color",
        "off",
    ]


def first_difference(want, got):
    """The index of the first differing byte and the two bytes, or None when they agree."""
    for i in range(min(len(want), len(got))):
        if want[i] != got[i]:
            return i
    if len(want) != len(got):
        return min(len(want), len(got))
    return None


def show(data, limit=400):
    text = repr(data[:limit])
    return text + (" ... (%d bytes)" % len(data) if len(data) > limit else "")


def llama_text(llama_bin, model, prompt, count, extra=()):
    """llama.cpp's generated text for one case, with the CLI's trailing LOG("\\n\\n") removed."""
    command = llama_command(llama_bin, model, prompt, count) + list(extra)
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if done.returncode != 0:
        raise RuntimeError("llama.cpp exited %d: %s" % (done.returncode, done.stderr.decode("utf-8", "replace")[-400:]))
    if not done.stdout.endswith(b"\n\n"):
        raise RuntimeError(
            "llama.cpp's output does not end with the LOG(\"\\n\\n\") this script strips; refusing to guess "
            "which bytes are generated text"
        )
    return done.stdout[:-2]


def write_golden(model, llama_bin):
    os.makedirs(GOLDEN_DIR, exist_ok=True)
    status = 0
    for name, prompt, count in CASES:
        try:
            text = llama_text(llama_bin, model, prompt, count)
        except FileNotFoundError as error:
            print("cannot run llama.cpp: %s" % error)
            return 77
        except RuntimeError as error:
            print("%s: %s" % (name, error))
            status = 1
            continue
        unstable = []
        for extra in STABILITY_VARIANTS:
            try:
                if llama_text(llama_bin, model, prompt, count, extra) != text:
                    unstable.append(" ".join(extra))
            except RuntimeError as error:
                print("%s: %s" % (name, error))
                status = 1
                break
        if unstable:
            print(
                "%s: refusing to write a golden file: llama.cpp's own greedy text changes with %s, so the case "
                "would test its numerics rather than this port's (which prefills one token at a time and keeps fp32 "
                "KV).  That is: %r" % (name, ", ".join(unstable), text)
            )
            status = 1
            continue
        path = os.path.join(GOLDEN_DIR, name + ".txt")
        with open(path, "wb") as out:
            out.write(text)
        print("%s: wrote %d bytes to %s" % (name, len(text), os.path.relpath(path, REPO_DIR)))
    return status


def check(model, runner):
    if not os.path.exists(runner):
        print("no runner at %s: configure and build with\n  cmake -S engine/vulkan -B build-vulkan "
              "-DCMAKE_BUILD_TYPE=Release\n  cmake --build build-vulkan -j" % runner)
        return 1
    status = 0
    for name, prompt, count in CASES:
        path = os.path.join(GOLDEN_DIR, name + ".txt")
        if not os.path.exists(path):
            print("%s: no golden file at %s (run with --write-golden)" % (name, path))
            status = 1
            continue
        with open(path, "rb") as golden_file:
            want = golden_file.read()
        got_path = os.path.join(tempfile.mkdtemp(prefix="strata-vk4-golden-"), name + ".got.txt")
        command = [
            runner,
            "--model",
            model,
            "--prompt",
            prompt,
            "-n",
            str(count),
            "--temp",
            "0",
            "--ignore-eos",
            "--dump-text",
            got_path,
        ]
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if done.returncode != 0:
            sys.stderr.write(done.stderr.decode("utf-8", "replace"))
            print("%s: the runner exited %d" % (name, done.returncode))
            status = 1
            continue
        with open(got_path, "rb") as got_file:
            got = got_file.read()
        at = first_difference(want, got)
        if at is None:
            print("%s: MATCH (%d bytes)" % (name, len(want)))
            os.remove(got_path)
            continue
        status = 1
        print("%s: MISMATCH at byte %d" % (name, at))
        print("  llama.cpp: %s" % show(want))
        print("  runner   : %s" % show(got))
        print("  kept the runner's text in %s" % got_path)
    return status


def main():
    parser = argparse.ArgumentParser(description="Diff the Gemma 4 runner's greedy text against llama.cpp's.")
    parser.add_argument("--model", default=os.environ.get("STRATA_VK_MODEL", ""))
    parser.add_argument("--llama-bin", default=os.environ.get("STRATA_VK_LLAMA_BIN", "/mnt/4TB/AI/llama.cpp/build/bin"))
    parser.add_argument("--runner", default=DEFAULT_RUNNER)
    parser.add_argument("--write-golden", action="store_true", help="regenerate tests/golden/*.txt from llama.cpp")
    args = parser.parse_args()

    if not args.model:
        print("no model: set STRATA_VK_MODEL or pass --model")
        return 77
    if not os.path.exists(args.model):
        print("no model file at %s" % args.model)
        return 77

    if args.write_golden:
        return write_golden(args.model, args.llama_bin)
    return check(args.model, args.runner)


if __name__ == "__main__":
    sys.exit(main())

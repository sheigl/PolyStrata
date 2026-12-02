#!/usr/bin/env python3
"""spec_stop_check.py - a stop picked inside a speculative window must not feed a post-stop row.

    python3 engine/vulkan/tools/spec_stop_check.py --runner PATH [--model MODEL.gguf] [--draft DRAFT.gguf] [--cpu-experts]

W4B2-2: the chat arm's last window is `[101, 10979, 236888, 106]`; the target picks 106 (<turn|>) after the third
row, and the draft's fourth guess is the same 106.  Before the fix the verify loop saw `window[3] == outv[2]` and
forwarded the 106 as a row at position 63, one row the plain path never feeds; now the stop ends the window at that
pick.  Both arms run the same chat prompt with --window-hashes, and the test requires:

  - the same ids and text as the plain decode;
  - the same (position, token) rows with the same logits/hidden/ring hashes (so no post-stop row and no missing row);
  - no forwarded row carrying the stop token;
  - the plain and speculative stop messages identical;
  - the last speculative window's accepted count below its T and the next draft equal to the stop (the case the
    fix exists for).

The models come from --model/--draft or STRATA_VK_MODEL/STRATA_VK_DRAFT.  Without both it exits 77 (the project's skip
code), and it also exits 77 when the runner reports no usable Vulkan device.  Python 3 standard library only.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
VULKAN_DIR = os.path.dirname(HERE)
DEFAULT_RUNNER = os.path.join(os.path.dirname(os.path.dirname(VULKAN_DIR)), "build-vulkan",
                              "strata_vulkan_gemma4_run")

STOP_RE = re.compile(r"the model ended the turn with token (-?\d+) after (\d+) tokens")
ROW_RE = re.compile(r"row-hash: pos (\d+) token (-?\d+) logits ([0-9a-f]{16}) hidden ([0-9a-f]{16}) "
                    r"ring-k ([0-9a-f]{16}) ring-v ([0-9a-f]{16})")
WINDOW_RE = re.compile(r"spec: p (\d+) window (.*); outv (.*); accepted (\d+) of (\d+)")


def run_arm(runner, model, draft, want_spec, workdir, cpu_experts):
    """One chat arm; returns (ids, text, stderr, exit code)."""
    ids_path = os.path.join(workdir, "spec.ids" if want_spec else "plain.ids")
    text_path = os.path.join(workdir, "spec.txt" if want_spec else "plain.txt")
    command = [
        runner, "--model", model, "--chat", "--prompt", "Say hi.", "-n", "64", "--temp", "0",
        "--expert-vram-mib", "4000", "--window-hashes",
        "--dump-ids", ids_path, "--dump-text", text_path,
    ]
    if cpu_experts:
        command.append("--cpu-experts")
    if want_spec:
        command += ["--spec", "3", "--draft-model", draft, "--draft-vocab", "0", "--spec-follow"]
    done = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    ids = open(ids_path, "rb").read() if os.path.exists(ids_path) else b""
    text = open(text_path, "rb").read() if os.path.exists(text_path) else b""
    return ids, text, done.stderr.decode("utf-8", "replace"), done.returncode


def rows(stderr):
    found = {}
    for line in stderr.splitlines():
        m = ROW_RE.search(line)
        if m:
            found[(int(m.group(1)), int(m.group(2)))] = m.groups()[2:]
    return found


def windows(stderr):
    found = []
    for line in stderr.splitlines():
        m = WINDOW_RE.search(line)
        if m:
            tokens = [int(t) for t in m.group(2).split()]
            found.append((int(m.group(1)), tokens, int(m.group(4)), int(m.group(5))))
    return found


def stop_line(stderr):
    found = STOP_RE.search(stderr)
    return (int(found.group(1)), int(found.group(2))) if found else None


def main():
    parser = argparse.ArgumentParser(description="The speculative stop-ordering check (W4B2-2).")
    parser.add_argument("--runner", default=DEFAULT_RUNNER)
    parser.add_argument("--model", default=os.environ.get("STRATA_VK_MODEL", ""))
    parser.add_argument("--draft", default=os.environ.get("STRATA_VK_DRAFT", ""))
    parser.add_argument("--cpu-experts", action="store_true",
                        help="run both arms with the CPU-miss expert tier")
    args = parser.parse_args()
    if not args.model or not args.draft:
        print("STRATA_VK_MODEL/STRATA_VK_DRAFT are not set: skipping the speculative stop check")
        return 77

    with tempfile.TemporaryDirectory(prefix="strata_spec_stop_") as workdir:
        plain_ids, plain_text, plain_err, plain_rc = run_arm(args.runner, args.model, args.draft, False, workdir, args.cpu_experts)
        if plain_rc == 77:
            print("the runner has no usable Vulkan device: skipping the speculative stop check")
            return 77
        spec_ids, spec_text, spec_err, spec_rc = run_arm(args.runner, args.model, args.draft, True, workdir, args.cpu_experts)

    if plain_rc != 0 or spec_rc != 0:
        print("FAILED: the arms exited %d (plain) and %d (spec)" % (plain_rc, spec_rc))
        print(spec_err[-2000:])
        return 1

    ok = True
    if plain_ids != spec_ids:
        print("FAILED: the ids differ (%d vs %d bytes)" % (len(plain_ids), len(spec_ids)))
        ok = False
    if plain_text != spec_text:
        print("FAILED: the text differs")
        ok = False

    plain_stop = stop_line(plain_err)
    spec_stop = stop_line(spec_err)
    if plain_stop is None or spec_stop is None:
        print("FAILED: an arm did not report a turn-end stop")
        ok = False
        stop_id = -1
    else:
        if plain_stop != spec_stop:
            print("FAILED: the stop messages differ: %r vs %r" % (plain_stop, spec_stop))
            ok = False
        stop_id = plain_stop[0]

    plain_rows = rows(plain_err)
    spec_rows = rows(spec_err)
    extra = [key for key in spec_rows if key not in plain_rows]
    missing = [key for key in plain_rows if key not in spec_rows]
    differ = [key for key in spec_rows if key in plain_rows and spec_rows[key] != plain_rows[key]]
    if extra or missing or differ:
        print("FAILED: the forwarded rows differ: %d extra, %d missing, %d hash differences"
              % (len(extra), len(missing), len(differ)))
        if extra:
            print("  first extra:", extra[0])
        ok = False
    if stop_id >= 0 and any(key[1] == stop_id for key in spec_rows):
        print("FAILED: the stop token %d was forwarded as a row" % stop_id)
        ok = False

    spec_windows = windows(spec_err)
    if not spec_windows:
        print("FAILED: the speculative arm printed no window")
        ok = False
    else:
        pos, tokens, accepted, total = spec_windows[-1]
        if not (accepted < total and len(tokens) > accepted and tokens[accepted] == stop_id):
            print("FAILED: the last window does not show an early stop (accepted %d of %d, window %r, stop %d)"
                  % (accepted, total, tokens, stop_id))
            ok = False
        else:
            print("last window p %d: window %r, accepted %d of %d, the next draft is the stop %d (not forwarded)"
                  % (pos, tokens, accepted, total, stop_id))

    print("%d plain rows, %d speculative rows, stop %r, ids %d bytes; %s"
          % (len(plain_rows), len(spec_rows), spec_stop, len(spec_ids), "PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

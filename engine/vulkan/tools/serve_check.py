#!/usr/bin/env python3
"""serve_check.py - W9 step 1: the resident --serve protocol and the per-request reset.

    python3 engine/vulkan/tools/serve_check.py --runner PATH [--model MODEL.gguf]

The engine is started once with `--serve`; the test reads the INFO/READY handshake, runs a greedy `GEN`, checks the
`T <id>` stream and the six-field `DONE`, sends `STOP` during a long request and checks `DONE ... cancel`, then sends
a second request with the same ids and compares it (and the first) with a fresh one-shot process's ids.  The model
comes from --model or STRATA_VK_MODEL; without it the script checks --version, prints a skip line and exits 77 (the
project's skip code).  Python 3 standard library only.
"""

import argparse
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VULKAN_DIR = os.path.dirname(HERE)
REPO_DIR = os.path.dirname(os.path.dirname(VULKAN_DIR))
DEFAULT_RUNNER = os.path.join(REPO_DIR, "build-vulkan", "strata_vulkan_gemma4_run")

# The 8-token prompt the W4a/W4b tests use (BOS, then ordinary ids); it is in the vocabulary of the target file.
PROMPT = "2,818,5279,529,7001,563,236761,107"
PROMPT_TOKENS = 8
CTX = 256
SERVE_ARGS = ["--ctx", str(CTX), "--expert-vram-mib", "4000", "--prompt-batch", "32"]


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    return ok


class Serve:
    """One `runner --serve` process with a line-reader thread (text-mode readline + select would hide a buffered line)."""

    def __init__(self, runner, model, log_path):
        self.log_path = log_path
        self.log = open(log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [runner, "--serve", "--model", model, *SERVE_ARGS],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1,
        )
        self.lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line.rstrip("\n"))
        self.lines.put(None)

    def line(self, timeout):
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError("the engine was quiet for %.0f s" % timeout)
        if line is None:
            raise RuntimeError("the engine closed stdout (exit %r); see %s" % (self.proc.poll(), self.log_path))
        return line

    def send(self, text):
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()

    def ready(self, timeout=180):
        """The INFO lines and the READY fields, or a TimeoutError."""
        info = {}
        line = self.line(timeout)
        while line.startswith("INFO "):
            for item in line.split()[1:]:
                key, _, value = item.partition("=")
                info[key] = int(value) if value.lstrip("-").isdigit() else value
            line = self.line(timeout)
        if not line.startswith("READY"):
            raise RuntimeError("expected READY, got %r" % line)
        fields = line.split()
        return info, fields

    def generation(self, ids, max_new, timeout=300, stop_after=None):
        """Send GEN and return (tokens, done_fields); `stop_after` sends STOP once that many T lines arrived."""
        self.send("GEN %d %s" % (max_new, ids))
        tokens = []
        while True:
            line = self.line(timeout)
            if line.startswith("T "):
                tokens.append(int(line[2:]))
                if stop_after is not None and len(tokens) >= stop_after:
                    self.send("STOP")
            elif line.startswith("DONE"):
                return tokens, line.split()
            elif line.startswith("ERR"):
                raise RuntimeError("engine error: %s" % line)

    def quit(self, timeout=60):
        self.send("QUIT")
        try:
            code = self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            raise
        finally:
            self.log.close()
        return code


def one_shot_ids(runner, model, ids, max_new, log_path):
    """A fresh one-shot process's generated ids (the same flags as the serve engine's defaults)."""
    with tempfile.NamedTemporaryFile(prefix="strata_serve_one_", suffix=".ids", delete=False) as tmp:
        path = tmp.name
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            done = subprocess.run(
                [runner, "--model", model, "--tokens", ids, "-n", str(max_new), "--temp", "0", *SERVE_ARGS,
                 "--dump-ids", path],
                stdout=subprocess.DEVNULL, stderr=log, timeout=600,
            )
        if done.returncode != 0:
            raise RuntimeError("the one-shot arm exited %d" % done.returncode)
        text = open(path, encoding="utf-8").read().strip()
        return [int(t) for t in text.split(",") if t != ""]
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description="The W9 --serve protocol check.")
    parser.add_argument("--runner", default=DEFAULT_RUNNER)
    parser.add_argument("--model", default=os.environ.get("STRATA_VK_MODEL", ""))
    args = parser.parse_args()

    ok = True
    version = subprocess.run([args.runner, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ok = check(version.returncode == 0 and re.match(r"\d+\.\d+", version.stdout.strip()) is not None,
               "--version exits 0 with a numeric-ish version (%r)" % version.stdout.strip()) and ok
    if not args.model:
        print("STRATA_VK_MODEL/--model is not set: skipping the resident protocol checks")
        return 77 if ok else 1   # the project's skip code: ctest must report Skipped, not Passed

    with tempfile.TemporaryDirectory(prefix="strata_serve_") as workdir:
        serve_log = os.path.join(workdir, "serve.log")
        fresh_log = os.path.join(workdir, "fresh.log")
        engine = Serve(args.runner, args.model, serve_log)
        try:
            info, ready = engine.ready()
            ok = check(info.get("backend") == "vulkan" and info.get("ctx") == CTX,
                       "INFO backend=vulkan ctx=%d" % CTX) and ok
            ok = check(len(ready) >= 3 and ready[1] == str(CTX) and "stop" in ready[2:],
                       "READY %s stop" % CTX) and ok

            first, done = engine.generation(PROMPT, PROMPT_TOKENS)
            ok = check(1 <= len(first) <= PROMPT_TOKENS and done[1] == str(len(first)) and done[2] == str(PROMPT_TOKENS),
                       "GEN streams %d T lines and DONE reports generated/prompt_tokens" % len(first)) and ok
            ok = check(float(done[3]) > 0.0 and float(done[4]) >= 0.0 and done[5] in ("stop", "length", "cancel"),
                       "DONE prompt_ms/decode_ms/finish are %s/%s/%s" % (done[3], done[4], done[5])) and ok
            ok = check(all(0 <= t < info.get("vocab", 0) for t in first), "every T id is inside the vocabulary") and ok

            stopped, cancel_done = engine.generation(PROMPT, 64, stop_after=1)
            ok = check(len(stopped) < 64 and cancel_done[5] == "cancel" and cancel_done[1] == str(len(stopped)),
                       "STOP cancels: %d T lines, DONE finish=cancel" % len(stopped)) and ok

            second, done2 = engine.generation(PROMPT, PROMPT_TOKENS)
            ok = check(second == first and done2[5] == done[5],
                       "a second request after the cancel gives the first request's ids (%d)" % len(second)) and ok
            ok = check(engine.quit() == 0, "QUIT exits 0") and ok

            fresh = one_shot_ids(args.runner, args.model, PROMPT, PROMPT_TOKENS, fresh_log)
            ok = check(first == fresh,
                       "the serve ids equal a fresh one-shot's (%d ids: %s)" % (len(fresh), ",".join(map(str, fresh)))) and ok

            if not ok:
                print("--- serve log tail ---")
                print(open(serve_log, encoding="utf-8").read()[-3000:])
                print("--- one-shot log tail ---")
                print(open(fresh_log, encoding="utf-8").read()[-1500:])
        except Exception as exc:
            print("FAIL %s" % exc)
            try:
                print(open(serve_log, encoding="utf-8").read()[-3000:])
            except OSError:
                pass
            engine.proc.kill()
            ok = False
    print("\n%s" % ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

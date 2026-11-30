"""W9 step 1: the server's StrataEngine over the Vulkan runner, plus the stub death-before-READY/restart path.

The real-engine arm is skipped unless STRATA_VK_MODEL is set and build-vulkan/strata_vulkan_gemma4_run exists.  The
stub arms need no model: a small executable speaks READY/GEN/T/DONE, and a second exits before READY so the server's
restart path is exercised.  The module is skipped when the Terminal's serve dependencies are not installed (the same
deps the Terminal's own tests need).
"""

import os
import stat
import sys
import tempfile
import threading
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[2]
REPO = TERMINAL.parent
sys.path.insert(0, str(TERMINAL))

try:
    from serve.server import EngineDied, StrataEngine
    _SERVE_IMPORT_ERROR = None
except Exception as exc:   # the terminal venv's deps (jinja2 and the serve package's) are not installed
    EngineDied = Exception
    StrataEngine = None
    _SERVE_IMPORT_ERROR = exc

GOOD_STUB = """#!/usr/bin/env python3
import sys
print('READY 4096 stop', flush=True)
for line in sys.stdin:
    if line.strip() == 'QUIT':
        break
    if line.startswith('GEN '):
        print('T 97', flush=True)
        print('DONE 1 1 1.0 1.0 length 0 0 0', flush=True)
"""
BAD_STUB = """#!/usr/bin/env python3
import sys
sys.exit(3)   # starts, then dies before READY
"""
PROMPT_IDS = [2, 818, 5279, 529, 7001, 563, 236761, 107]


@unittest.skipIf(StrataEngine is None, "serve.server needs the Terminal's serve dependencies (%s)" % _SERVE_IMPORT_ERROR)
class VulkanEngineServeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = os.environ.copy()
        self.env.setdefault("STRATA_VK_VALIDATE", "")
        self.runner = REPO / "build-vulkan" / "strata_vulkan_gemma4_run"

    def stub(self, name, source):
        path = self.root / name
        path.write_text(source, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return str(path)

    def test_ready_gen_done_and_stop(self):
        """READY/GEN/T/DONE through the real StrataEngine supervisor, then STOP and QUIT."""
        engine = StrataEngine(exe=self.stub("good_engine.py", GOOD_STUB), args=[], env=self.env,
                              cwd=str(self.root))
        try:
            self.assertTrue(engine.alive())
            self.assertEqual(engine.max_context, 4096)
            self.assertTrue(engine.can_stop)
            tokens = list(engine.generate([1, 2, 3], 4, {}, threading.Event()))
            self.assertEqual(tokens, [97])
            self.assertEqual(engine.last["finish"], "length")
        finally:
            engine.close()
        self.assertFalse(engine.alive())

    def test_death_before_ready_then_restart(self):
        """A stub that exits before READY ends the start with EngineDied; a fresh start works."""
        with self.assertRaises(EngineDied):
            StrataEngine(exe=self.stub("bad_engine.py", BAD_STUB), args=[], env=self.env, cwd=str(self.root))
        engine = StrataEngine(exe=self.stub("good_after_bad.py", GOOD_STUB), args=[], env=self.env,
                              cwd=str(self.root))
        try:
            self.assertTrue(engine.alive())
            tokens = list(engine.generate([1], 1, {}, threading.Event()))
            self.assertEqual(tokens, [97])
        finally:
            engine.close()

    def test_real_engine_protocol_stop_and_reset(self):
        """The real runner: READY, GEN, the reset between requests, STOP cancel, and a request after it."""
        model = os.environ.get("STRATA_VK_MODEL")
        if not model or not self.runner.exists():
            self.skipTest("STRATA_VK_MODEL or build-vulkan/strata_vulkan_gemma4_run is not available")
        engine = StrataEngine(
            exe=str(self.runner),
            args=["--model", model, "--ctx", "256", "--expert-vram-mib", "4000", "--prompt-batch", "32"],
            env=self.env, cwd=str(REPO), log=str(self.root / "engine.log"),
        )
        try:
            self.assertEqual(engine.max_context, 256)
            self.assertTrue(engine.can_stop)
            first = list(engine.generate(PROMPT_IDS, 8, {}, threading.Event()))
            second = list(engine.generate(PROMPT_IDS, 8, {}, threading.Event()))
            self.assertEqual(first, second, "the second request repeats the first after the reset")
            self.assertEqual(engine.last["finish"], "length")

            cancel = threading.Event()
            stream = engine.generate(PROMPT_IDS, 64, {}, cancel)
            self.assertTrue(next(stream) is not None)
            cancel.set()
            list(stream)
            self.assertEqual(engine.last["finish"], "cancel", "STOP ends the request with cancel")

            third = list(engine.generate(PROMPT_IDS, 8, {}, threading.Event()))
            self.assertEqual(third, first, "a request after the cancel still starts at position 0")
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()

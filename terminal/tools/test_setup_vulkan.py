"""Tests for setup.py --backend vulkan, the explicit-opt-in Vulkan setup path (engine/vulkan/setup_vulkan.py).

    python -m unittest tools.test_setup_vulkan

No GPU, no network, no build: the engine's --probe output, the CMake build call, the GGUF header and the run config are
exercised with fixtures.  The tests pin the opt-in only rule, the Linux x86_64-only refusal, the card selection (a CPU device is
never chosen), the model/architecture and tokenizer refusals, the Vulkan build target and definitions, and the config
fields the server reads (--device and --ctx, never CUDA_VISIBLE_DEVICES or the HIP flags).
"""
from __future__ import annotations

import contextlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]           # terminal/
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO / "engine" / "vulkan"))
import setup  # noqa: E402
import setup_vulkan as V  # noqa: E402

PROBE = """DEVICE 0 name=AMD Radeon Graphics (RADV POLARIS10) memory_mib=8192 subgroup=64 arithmetic=1 type=discrete
DEVICE 1 name=llvmpipe (LLVM 20.1.2, 256 bits) memory_mib=64024 subgroup=8 arithmetic=1 type=cpu
"""


def run_setup(argv, win):
    out = io.StringIO()
    with mock.patch.object(setup, "WIN", win), \
            mock.patch.object(setup.subprocess, "call", return_value=0) as call, \
            contextlib.redirect_stdout(out):
        try:
            rc = setup.vulkan_setup(argv)
        except SystemExit as e:
            rc = ("exit", e.code)
    return rc, out.getvalue(), call


def write_gguf(path: Path, arch: str = "gemma4") -> None:
    key = b"general.architecture"
    data = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, 1)
    data += struct.pack("<Q", len(key)) + key + struct.pack("<I", 8)
    data += struct.pack("<Q", len(arch)) + arch.encode()
    path.write_bytes(data)


class VulkanDispatch(unittest.TestCase):
    def test_windows_is_refused_with_the_docs_pointer(self):
        rc, out, call = run_setup(["--backend", "vulkan"], win=True)
        self.assertEqual(rc, ("exit", 1))
        self.assertIn("Linux x86_64 only", out)
        self.assertIn("docs/VULKAN.md", out)
        call.assert_not_called()

    def test_linux_hands_over_to_setup_vulkan_without_the_backend_flag(self):
        rc, out, call = run_setup(["--model", "/models/gemma.gguf", "--backend", "vulkan", "--ctx", "2048"], win=False)
        self.assertEqual(rc, 0)
        self.assertIn("explicit opt-in", out)
        cmd = call.call_args[0][0]
        self.assertTrue(cmd[1].endswith(str(Path("vulkan") / "setup_vulkan.py")), cmd)
        self.assertEqual(cmd[2:], ["--model", "/models/gemma.gguf", "--ctx", "2048"])

    def test_backend_equals_form_is_dropped_too(self):
        _, _, call = run_setup(["--backend=vulkan", "--check"], win=False)
        self.assertEqual(call.call_args[0][0][2:], ["--check"])

    def test_the_parser_accepts_vulkan_and_the_dispatch_precedes_the_family_checks(self):
        src = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertRegex(src, r'"--backend", choices=\["cuda", "hip", "sycl", "vulkan"\]')
        self.assertIn('if _peek("--backend") == "vulkan" and not CONTROL:', src)
        self.assertIn("return vulkan_setup(sys.argv[1:])", src)

    def test_setup_vulkan_exists_and_the_old_layout_move_leaves_it_in_place(self):
        self.assertTrue((REPO / "engine" / "vulkan" / "setup_vulkan.py").is_file())
        self.assertIn("vulkan", setup.ENGINE_SOURCE_ENTRIES)


class VulkanHost(unittest.TestCase):
    def test_linux_x86_64_is_accepted_and_other_platforms_are_refused(self):
        """The setup path and BACKEND_MATRIX agree: Vulkan is Linux x86_64 only, so ARM Linux is refused here too."""
        self.assertIsNone(V.host_problem("linux-x86_64"))
        for target in ("linux-aarch64", "windows-x86_64", "macos-arm64"):
            why = V.host_problem(target)
            self.assertIn("Linux x86_64 only", why, target)


class VulkanDevices(unittest.TestCase):
    def test_probe_parsing_keeps_the_name_and_the_type(self):
        devices, error = V.parse_probe(PROBE)
        self.assertIsNone(error)
        self.assertEqual([d["index"] for d in devices], [0, 1])
        self.assertEqual(devices[0]["name"], "AMD Radeon Graphics (RADV POLARIS10)")
        self.assertEqual(devices[0]["memory_mib"], 8192)
        self.assertTrue(devices[0]["arithmetic"])
        self.assertEqual(devices[1]["type"], "cpu")

    def test_probe_error_and_malformed_lines(self):
        _, error = V.parse_probe("PROBE_ERROR no Vulkan device: the loader found none\n")
        self.assertIn("no Vulkan device", error)
        _, error = V.parse_probe("DEVICE nope\n")
        self.assertIsNotNone(error)

    def test_the_default_device_is_the_discrete_card_never_the_cpu(self):
        devices, _ = V.parse_probe(PROBE)
        chosen, error = V.choose_device(devices)
        self.assertIsNone(error)
        self.assertEqual((chosen["index"], chosen["type"]), (0, "discrete"))
        chosen, error = V.choose_device(devices, 1)      # an explicit --device 1 is honoured ...
        self.assertEqual(chosen["index"], 1)
        _, error = V.choose_device(devices, 7)           # ... but an index that is not listed is refused
        self.assertIn("--device 7", error)

    def test_a_cpu_or_arithmetic_less_or_small_device_is_a_problem(self):
        devices, _ = V.parse_probe(PROBE)
        self.assertIn("hardware GPU", V.device_problem(devices[1]))
        no_arith = dict(devices[0], arithmetic=False)
        self.assertIn("subgroup arithmetic", V.device_problem(no_arith))
        small = dict(devices[0], memory_mib=2048)
        self.assertIn("at least", V.device_problem(small))
        self.assertIsNone(V.device_problem(devices[0]))

    def test_the_default_expert_budget_leaves_the_dense_and_the_reserve(self):
        self.assertEqual(V.default_expert_vram_mib({"memory_mib": 8192}), 4096)
        self.assertEqual(V.default_expert_vram_mib({"memory_mib": 4096}), 1024)


class VulkanModel(unittest.TestCase):
    def test_a_gemma4_gguf_is_accepted_and_another_architecture_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "model.gguf"
            write_gguf(good)
            self.assertIsNone(V.model_problem(good), "general.architecture gemma4")
            other = Path(tmp) / "other.gguf"
            write_gguf(other, "llama")
            self.assertIn("gemma4", V.model_problem(other))
            self.assertIn("does not exist", V.model_problem(Path(tmp) / "missing.gguf"))
            text = Path(tmp) / "not.gguf"
            text.write_text("not a gguf")
            self.assertIn("not a readable GGUF", V.model_problem(text))

    def test_the_tokenizer_is_found_beside_the_model_or_in_the_given_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.gguf"
            write_gguf(model)
            self.assertIsNone(V.find_tokenizer(model))
            (Path(tmp) / "tokenizer.json").write_text("{}")
            self.assertEqual(V.find_tokenizer(model), Path(tmp))
            other = Path(tmp) / "tok"
            other.mkdir()
            (other / "vocab.json").write_text("{}")
            self.assertEqual(V.find_tokenizer(model, other), other)


class VulkanBuild(unittest.TestCase):
    def test_the_source_stamp_covers_the_vulkan_sources_and_changes_with_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "vulkan"
            (root / "src").mkdir(parents=True)
            (root / "CMakeLists.txt").write_text("cmake")
            (root / "src" / "a.cpp").write_text("one")
            first = V.source_stamp(root)
            (root / "src" / "a.cpp").write_text("two")
            self.assertNotEqual(first, V.source_stamp(root))

    def test_build_runner_calls_cmake_for_the_vulkan_target_and_writes_build_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "vulkan"
            (root / "src").mkdir(parents=True)
            (root / "CMakeLists.txt").write_text("cmake")
            (root / "src" / "a.cpp").write_text("one")
            build = Path(tmp) / "build"
            runner = build / "strata_vulkan_gemma4_run"
            done = subprocess.CompletedProcess([], 0, "0.1.66\n", "")
            with mock.patch.object(V, "VULKAN", root), mock.patch.object(V, "BUILD", build), \
                    mock.patch.object(V, "RUNNER", runner), \
                    mock.patch.object(V.S, "cmake_build") as cmake, \
                    mock.patch.object(V.subprocess, "run", return_value=done):
                meta = V.build_runner(force=True)
            args = cmake.call_args[0]
            self.assertEqual(args[0], root)
            self.assertEqual(args[1], build)
            self.assertEqual(args[2], "strata_vulkan_gemma4_run")
            self.assertIn("-DSTRATA_VULKAN_BUILD_TESTS=OFF", args[3])
            self.assertEqual(meta["backend"], "vulkan")
            self.assertEqual(meta["version"], "0.1.66")
            self.assertEqual(meta["archs"], ["vulkan-compute"])
            self.assertEqual(json.loads((build / "BUILD.json").read_text())["source_hash"], meta["source_hash"])

    def test_build_runner_reuses_a_current_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "vulkan"
            (root / "src").mkdir(parents=True)
            (root / "CMakeLists.txt").write_text("cmake")
            build = Path(tmp) / "build"
            build.mkdir()
            runner = build / "strata_vulkan_gemma4_run"
            runner.write_text("x")
            stamp = V.source_stamp(root)
            (build / "BUILD.json").write_text(json.dumps({"backend": "vulkan", "source_hash": stamp,
                                                          "version": "0.1.66", "archs": ["vulkan-compute"]}))
            with mock.patch.object(V, "VULKAN", root), mock.patch.object(V, "BUILD", build), \
                    mock.patch.object(V, "RUNNER", runner), \
                    mock.patch.object(V.S, "cmake_build") as cmake:
                meta = V.build_runner()
            cmake.assert_not_called()
            self.assertEqual(meta["version"], "0.1.66")


class VulkanInstall(unittest.TestCase):
    def test_install_refuses_a_model_without_the_tokenizer_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.gguf"
            write_gguf(model)
            out = io.StringIO()
            with mock.patch.object(V, "host_problem", return_value=None), contextlib.redirect_stdout(out):
                with self.assertRaises(SystemExit) as raised:
                    V.install(["--model", str(model)])
            self.assertEqual(raised.exception.code, 1)
            self.assertIn("detokenizer", out.getvalue())


class VulkanConfig(unittest.TestCase):
    def test_the_config_is_vulkan_native_and_the_server_fields_are_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.gguf"
            write_gguf(model)
            tok = Path(tmp) / "tok"
            tok.mkdir()
            (tok / "tokenizer.json").write_text("{}")
            config = Path(tmp) / "strata-gemma4-vulkan.json"
            V.write_config(config, model, tok, device=0, ctx=2048, expert_vram_mib=4096, port=8085,
                           log_path=Path(tmp) / "run.log")
            cfg = json.loads(config.read_text())
            self.assertEqual(cfg["backend"], "vulkan")
            self.assertEqual(cfg["port"], 8085)
            self.assertEqual(cfg["tokenizer"], str(tok.resolve()))
            self.assertEqual(cfg["env"], {})
            self.assertNotIn("gpu", cfg)
            self.assertEqual(cfg["model_name"], "gemma4-26b-a4b-vulkan")
            self.assertTrue(cfg["cwd"])
            self.assertTrue(cfg["exe"].endswith("build-vulkan/strata_vulkan_gemma4_run")
                            or cfg["exe"].endswith("strata_vulkan_gemma4_run"))
            args = cfg["args"]
            for flag in ("--model", "--ctx", "--device", "--expert-ram", "--expert-vram-mib"):
                self.assertIn(flag, args)
            for bad in ("--max-context", "--hip", "--ngl", "--gpu", "--main-gpu"):
                self.assertNotIn(bad, args)
            self.assertEqual(cfg["args"][cfg["args"].index("--ctx") + 1], "2048")
            self.assertEqual(cfg["args"][cfg["args"].index("--device") + 1], "0")
            self.assertEqual(cfg["args"][cfg["args"].index("--expert-ram") + 1], "on")
            self.assertEqual(cfg["args"][cfg["args"].index("--expert-vram-mib") + 1], "4096")
            self.assertNotIn("CUDA_VISIBLE_DEVICES", cfg["env"])


if __name__ == "__main__":
    unittest.main()

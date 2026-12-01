"""The Vulkan engine package (W9 step 5): explicit selection only, Linux x86_64, a descriptive arch tag, and a package
that verifies end to end.

There is no established Vulkan arch name. The engine compiles portable SPIR-V for Vulkan 1.1, not code for one card, so
the package carries the generic `vulkan-compute` tag from engine/vulkan/setup_vulkan.py (`ARCH_TAG`); the setup's
engine and the release package must agree on it. `libvulkan.so.1` is the PC's loader and the driver is the PC's driver:
the recipe bundles neither, and the packager's dependency closure must say the package needs nothing else.

These tests make a package from a small entrypoint that speaks the resident protocol (READY / GEN / T / DONE / QUIT),
not the real model: the runner needs a Gemma 4 GGUF and a GPU, while the package's contents, hashes, feed entry and
start can be checked anywhere. The real binary was packaged with the recipe on this box (see docs/VULKAN.md, "W9 step
5") and the recipe is checked for the steps a clean Linux box needs.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]           # terminal/
REPO = TERMINAL.parent
sys.path.insert(0, str(TERMINAL))
sys.path.insert(0, str(REPO / "engine" / "vulkan"))
sys.path.insert(0, str(REPO / "tools" / "packaging"))

from strata_control import engine_component as ec, feed as feedmod, updater  # noqa: E402
import binary_deps  # noqa: E402
import feed_tool  # noqa: E402
import package_engine  # noqa: E402
import setup_vulkan  # noqa: E402

try:                                                     # the server's supervisor needs the Terminal's serve deps
    from serve.server import StrataEngine
    _SERVE_ERROR = None
except Exception as exc:                                 # noqa: BLE001 - jinja2 is absent on some development boxes
    StrataEngine = None
    _SERVE_ERROR = exc

LINUX, WIN, MAC = "linux-x86_64", "windows-x86_64", "macos-arm64"
ARCH = setup_vulkan.ARCH_TAG
VULKAN_RUNNER = "strata_vulkan_gemma4_run"
VERSION = "0.1.66"          # test data; the real recipe reads the runner's --version
BUILD_ID = "test-vulkan"
NOTES = "test package: a protocol stub, no model and no GPU"

STUB = """#!/usr/bin/env python3
import sys
if "--serve" not in sys.argv:
    print("stub: this package entrypoint speaks --serve only", file=sys.stderr)
    raise SystemExit(2)
print("INFO backend=vulkan ctx=4096 kv=fp16 layers=30 experts=128 vocab=262144 draft=0", flush=True)
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        break
    if line == "STOP":
        continue
    if not line.startswith("GEN "):
        print("ERR expected GEN or QUIT", flush=True)
        continue
    ids = line.split()[-1]
    count = len(ids.split(",")) if ids else 0
    print("T 100", flush=True)
    print("T 101", flush=True)
    print(f"DONE 2 {count} 1 1 stop", flush=True)
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def package_entry(platform: str, backend: str, variant: str = "", archs: tuple[str, ...] = ()) -> dict:
    """A feed entry for one engine package; the same shape the release feed carries."""
    return {"version": VERSION, "platform": platform, "backend": backend, "variant": variant, "archs": list(archs),
            "min_driver": {}, "min_runtime": None, "build_id": BUILD_ID, "format": "tar.gz",
            "url": f"engine/strata-engine-{VERSION}-{platform}-{backend}{'-' + variant if variant else ''}.tar.gz",
            "size": 1000, "sha256": "a" * 64, "manifest_sha256": "b" * 64, "installed_bytes": 2000, "notes": ""}


FEED = [feedmod._engine_package(item) for item in (
    package_entry(LINUX, "cuda", "cuda13", ("sm_86",)),
    package_entry(LINUX, "hip", "rx7900", ("gfx1100",)),
    package_entry(LINUX, "sycl", "", ("intel-arc",)),
    package_entry(LINUX, "vulkan", "", (ARCH,)),
)]


def pc(platform: str, backend: str) -> dict:
    return {"platform": platform, "backend": backend, "runtime": None, "nvidia_driver": None,
            "cuda_archs": [], "gfx": [], "gpu_names": [], "makes": []}


def protocol_lines(proc: subprocess.Popen) -> queue.Queue:
    """The engine's stdout lines, read by a thread: select() on the pipe would miss a line the TextIOWrapper buffered."""
    lines: queue.Queue = queue.Queue()

    def pump():
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    return lines


def read_line(lines: queue.Queue, proc: subprocess.Popen, timeout: float = 15.0) -> str:
    try:
        line = lines.get(timeout=timeout)
    except queue.Empty:
        raise AssertionError(f"the packaged engine wrote nothing to stdout within {timeout:.0f} s "
                             f"(exit code {proc.poll()})") from None
    if line is None:
        raise AssertionError(f"the packaged engine closed stdout (exit code {proc.poll()})")
    return line.strip()


class VulkanPolicy(unittest.TestCase):
    def test_the_arch_tag_is_descriptive_and_only_linux_x86_64_is_committed(self):
        self.assertEqual(ARCH, "vulkan-compute")
        self.assertRegex(ARCH, r"^[a-z0-9][a-z0-9-]*$")
        self.assertFalse(ARCH.startswith(("sm_", "compute_", "gfx")), "a Vulkan tag must not look like CUDA/HIP code")
        self.assertEqual(ec.BACKEND_MATRIX["vulkan"], (LINUX,))
        self.assertIsNone(setup_vulkan.host_problem(LINUX))
        for target in (WIN, "linux-aarch64", MAC):
            self.assertIsNotNone(setup_vulkan.host_problem(target), target)

    def test_only_an_explicit_vulkan_request_picks_the_vulkan_package(self):
        with mock.patch.object(updater, "host_platform", return_value=LINUX), \
                mock.patch.object(ec, "gpu_makes_present", return_value=set()):
            hardware = updater.detect_hardware({ec.ENV_BACKEND: "vulkan"})
        self.assertEqual((hardware["platform"], hardware["backend"], hardware["backend_source"]),
                         (LINUX, "vulkan", "environment"))
        best, _ = feedmod.select_engine(FEED, hardware)
        self.assertIsNotNone(best)
        self.assertEqual((best.backend, best.platform, best.archs), ("vulkan", LINUX, (ARCH,)))

    def test_automatic_detection_never_returns_vulkan(self):
        with mock.patch.object(ec, "saved_backend", return_value=None), \
                mock.patch.object(ec.shutil, "which", return_value=None), \
                mock.patch.object(ec, "_drm_vendor_backend", return_value=None), \
                mock.patch.object(ec, "windows_display_adapters", return_value=[]), \
                mock.patch.object(ec, "gpu_makes_present", return_value=set()), \
                mock.patch.object(updater, "host_platform", return_value=LINUX):
            hardware = updater.detect_hardware({})
        self.assertNotEqual(hardware["backend"], "vulkan", hardware)

    def test_other_makes_and_a_mac_never_get_it(self):
        for backend in ("cuda", "hip", "sycl"):
            best, _ = feedmod.select_engine(FEED, pc(LINUX, backend))
            self.assertIsNotNone(best)
            self.assertEqual(best.backend, backend)
        best, why = feedmod.select_engine(FEED, pc(MAC, "metal"))
        self.assertIsNone(best)
        self.assertTrue(any("vulkan" in reason and MAC in reason for reason in why), why)

    def test_vulkan_is_accepted_on_linux_x86_64_and_refused_elsewhere(self):
        self.assertEqual(ec.backend_supported("vulkan", LINUX), (True, ""))
        for target in (WIN, "linux-aarch64", MAC):
            ok, why = ec.backend_supported("vulkan", target)
            self.assertFalse(ok, target)
            self.assertIn(target, why)
        best, why = feedmod.select_engine(FEED, pc(WIN, "vulkan"))
        self.assertIsNone(best)
        self.assertTrue(any(f"for {LINUX}" in reason and WIN in reason for reason in why), why)


class VulkanPackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="strata-vulkan-package-"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        src = cls.tmp / "src"
        src.mkdir()
        (src / VULKAN_RUNNER).write_text(STUB, encoding="utf-8")
        (src / VULKAN_RUNNER).chmod(0o755)
        (src / "BUILD.json").write_text(json.dumps(
            {"version": VERSION, "source": "tools/packaging/build_vulkan_linux.sh", "backend": "vulkan",
             "archs": [ARCH], "platform": LINUX, "build_id": BUILD_ID}, indent=1) + "\n", encoding="utf-8")
        shutil.copy2(REPO / "LICENSE", src / "LICENSE")
        cls.folder = package_engine.build(src, "vulkan", VERSION, LINUX, cls.tmp / "out", entry=VULKAN_RUNNER,
                                          archs=(ARCH,), build_id=BUILD_ID, notes=NOTES)
        cls.component = ec.read_manifest(cls.folder)
        cls.entry = feed_tool.pack_engine(cls.folder, cls.tmp / "release")
        cls.archive = cls.tmp / "release" / Path(cls.entry["url"]).name
        cls.unpacked = cls.tmp / "unpacked"
        cls.unpacked.mkdir()
        with tarfile.open(cls.archive) as archive:
            cls.names = archive.getnames()
            cls.entry_mode = archive.getmember(VULKAN_RUNNER).mode
            try:
                archive.extractall(cls.unpacked, filter="data")
            except TypeError:                            # Python < 3.12 has no extraction filters
                archive.extractall(cls.unpacked)

    def test_the_package_holds_the_runner_its_build_record_and_the_licence(self):
        self.assertEqual(self.folder.name, f"{VERSION}-{LINUX}-vulkan")
        self.assertEqual({rel for rel, _, _ in self.component.files}, {VULKAN_RUNNER, "BUILD.json", "LICENSE"})
        self.assertEqual(self.component.entrypoint, VULKAN_RUNNER)
        self.assertFalse([name for name in self.names
                          if name.endswith((".comp", ".spv")) or "shaders/" in name],
                         "the shaders are compiled into the binary; no shader file may ship")
        self.assertEqual(set(self.names), {"engine-component.json", VULKAN_RUNNER, "BUILD.json", "LICENSE"})
        self.assertTrue(self.entry_mode & 0o111, "the entrypoint in the tar must be executable")

    def test_the_manifest_names_the_backend_platform_and_arch_tag(self):
        self.assertEqual(self.component.backend, "vulkan")
        self.assertEqual(self.component.platform, LINUX)
        self.assertEqual(self.component.archs, (ARCH,))
        self.assertEqual(self.component.min_driver, {})
        self.assertIsNone(self.component.min_runtime)
        self.assertEqual(self.component.build_id, BUILD_ID)
        self.assertEqual(self.component.notes, NOTES)
        record = json.loads((self.folder / "BUILD.json").read_text(encoding="utf-8"))
        self.assertEqual((record["backend"], record["platform"], record["archs"]), ("vulkan", LINUX, [ARCH]))
        self.assertEqual(record["source"], "tools/packaging/build_vulkan_linux.sh")
        ec.verify(self.component, full=True)              # every file's SHA-256 and size
        self.assertEqual(binary_deps.uncovered(self.folder), [],
                         "a clean Linux PC must need nothing beyond the OS and its GPU driver")

    def test_the_feed_archive_round_trip_verifies(self):
        entry = self.entry
        self.assertEqual((entry["version"], entry["platform"], entry["backend"], entry["variant"]),
                         (VERSION, LINUX, "vulkan", ""))
        self.assertEqual(entry["archs"], [ARCH])
        self.assertEqual(entry["min_driver"], {})
        self.assertIsNone(entry["min_runtime"])
        self.assertEqual(entry["build_id"], BUILD_ID)
        self.assertEqual(entry["format"], "tar.gz")
        self.assertEqual(Path(entry["url"]).name, f"strata-engine-{VERSION}-{LINUX}-vulkan.tar.gz")
        self.assertEqual(entry["size"], self.archive.stat().st_size)
        self.assertEqual(entry["sha256"], sha256(self.archive))
        self.assertEqual(entry["manifest_sha256"], sha256(self.folder / "engine-component.json"))
        installed = sum(path.stat().st_size for path in self.folder.rglob("*") if path.is_file())
        self.assertEqual(entry["installed_bytes"], installed)
        package = feedmod._engine_package(entry)
        self.assertIsNotNone(package)
        best, _ = feedmod.select_engine([package], pc(LINUX, "vulkan"))
        self.assertIs(best, package)
        self.assertEqual(json.loads((self.unpacked / "engine-component.json").read_text(encoding="utf-8")),
                         json.loads((self.folder / "engine-component.json").read_text(encoding="utf-8")))
        for rel, digest, size in self.component.files:
            path = self.unpacked / rel
            self.assertTrue(path.is_file(), rel)
            self.assertEqual(path.stat().st_size, size, rel)
            self.assertEqual(sha256(path), digest, rel)
        self.assertEqual(sha256(self.unpacked / "LICENSE"), sha256(REPO / "LICENSE"))

    @unittest.skipUnless(os.name == "posix", "the Vulkan package is linux-x86_64; its entrypoint is a POSIX executable")
    def test_the_packaged_entrypoint_starts_and_speaks_the_protocol(self):
        exe = self.unpacked / self.component.entrypoint
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8", "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen([str(exe), "--serve"], cwd=str(self.unpacked), env=env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                errors="replace", bufsize=1)
        self.addCleanup(self._end, proc)
        lines = protocol_lines(proc)
        seen = []
        while True:
            line = read_line(lines, proc)
            seen.append(line)
            if line.startswith("READY "):
                break
            self.assertLess(len(seen), 4, seen)
        self.assertIn("READY 4096 stop", seen)
        self.assertTrue(any(line.startswith("INFO backend=vulkan ") for line in seen), seen)
        proc.stdin.write("GEN 8 1,2,3\n")
        proc.stdin.flush()
        self.assertEqual(read_line(lines, proc), "T 100")
        self.assertEqual(read_line(lines, proc), "T 101")
        done = read_line(lines, proc).split()
        self.assertEqual(done[:3], ["DONE", "2", "3"])
        self.assertEqual(done[5], "stop")
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        self.assertEqual(proc.wait(timeout=10), 0)

    @unittest.skipIf(StrataEngine is None, f"serve.server needs the Terminal's serve dependencies ({_SERVE_ERROR})")
    @unittest.skipUnless(os.name == "posix", "the Vulkan package is linux-x86_64")
    def test_the_servers_supervisor_starts_the_packaged_entrypoint(self):
        engine = StrataEngine(exe=str(self.unpacked / self.component.entrypoint), args=[], cwd=str(self.unpacked),
                              env=dict(os.environ))
        self.addCleanup(engine.close)
        self.assertEqual(engine.max_context, 4096)
        self.assertTrue(engine.can_stop)
        tokens = list(engine.generate([1, 2, 3], 4, {}, threading.Event()))
        self.assertEqual(tokens, [100, 101])
        self.assertEqual(engine.last["finish"], "stop")

    @staticmethod
    def _end(proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass


class VulkanRecipe(unittest.TestCase):
    SCRIPT = REPO / "tools" / "packaging" / "build_vulkan_linux.sh"

    def test_the_recipe_exists_and_is_valid_shell(self):
        self.assertTrue(self.SCRIPT.is_file())
        sh = shutil.which("sh")
        if sh:
            self.assertEqual(subprocess.run([sh, "-n", str(self.SCRIPT)], capture_output=True).returncode, 0)

    def test_the_recipe_builds_and_packages_the_setup_arch_tag(self):
        text = self.SCRIPT.read_text(encoding="utf-8")
        for needed in ("engine/vulkan", "strata_vulkan_gemma4_run", "-DSTRATA_VULKAN_BUILD_TESTS=OFF",
                       "arch=vulkan-compute", '--backend vulkan', '--arch "$arch"', "--platform linux-x86_64",
                       "--entrypoint strata_vulkan_gemma4_run", "package_engine.py --verify", "binary_deps.py",
                       "env -i", "--version", "BUILD.json", "LICENSE"):
            self.assertIn(needed, text)
        match = re.search(r"^arch=(\S+)", text, re.MULTILINE)
        self.assertEqual(match.group(1), ARCH, "the recipe and engine/vulkan/setup_vulkan.py must use one arch tag")
        self.assertNotIn("collect_libs.py", text, "libvulkan.so.1 and the driver are the PC's, not bundled")
        self.assertNotIn("\r", text, "a shell script with CRLF endings does not run on Linux")

    def test_a_vulkan_package_needs_an_arch_tag_and_only_linux(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(SystemExit):
                package_engine.build(Path(t), "vulkan", VERSION, LINUX, Path(t) / "out")
        self.assertEqual(ec.BACKEND_MATRIX["vulkan"], (LINUX,))
        self.assertNotIn(WIN, ec.BACKEND_MATRIX["vulkan"])


if __name__ == "__main__":
    unittest.main()

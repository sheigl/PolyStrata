"""setup_vulkan.py - the isolated, explicit-opt-in setup path for the Vulkan engine.

    ./setup.sh --backend vulkan --model PATH [--tokenizer DIR] [--ctx N] [--device N] [--port N]

Only `--backend vulkan` reaches this file.  It builds the Vulkan runner from source (engine/vulkan ->
engine/build-vulkan, target strata_vulkan_gemma4_run), lists the Vulkan devices with the engine's own `--probe`
(index, name, device-local memory, subgroup width and arithmetic, card type), selects one explicitly, and writes the
server's run config (`strata-gemma4-vulkan.json`).  It never selects Vulkan by itself, never falls back to another
backend, and touches none of the CUDA / HIP / SYCL setup steps.

The model: no pinned Hugging Face entry exists for the HauhauCS Gemma 4 file, so this path requires a local Gemma 4
GGUF (`--model`).  The server's detokenizer needs the Hugging Face tokenizer files (tokenizer.json or vocab.json) in
the model's folder or in `--tokenizer DIR`; this path does not download them.  The draft model is not added: the
server protocol is the step-1 raw-completion protocol and speculation is not wired into --serve yet.

The card: Linux x86_64 only for now (the macOS Metal path, the untested Windows Vulkan build and ARM Linux are
elsewhere); a hardware
GPU (not the llvmpipe/lavapipe CPU device) with a compute queue, the subgroup arithmetic the attention kernel needs,
and at least 3.5 GiB device-local for the dense weights, the KV cache and the reserve.  The experts live in host RAM;
a warning (not a refusal) says so when the PC has less than 18 GB.  A card or model that does not fit stops with the
reason; there is no silent fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]           # engine/vulkan -> engine -> repo
ENGINE = REPO / "engine"
VULKAN = ENGINE / "vulkan"
BUILD = ENGINE / "build-vulkan"
RUNNER = BUILD / "strata_vulkan_gemma4_run"
CONFIG = REPO / "strata-gemma4-vulkan.json"
LOG = REPO / "logs" / "strata-gemma4-26b-a4b-vulkan.log"

sys.path.insert(0, str(REPO / "terminal"))
import setup as S  # noqa: E402
from strata_control import drafting, targets  # noqa: E402

BACKEND = "vulkan"
ARCH_TAG = "vulkan-compute"
MIN_VRAM_MIB = 3500          # the dense weights, the KV cache and the 768 MiB reserve on an 8 GiB card
MIN_RAM_GB = 18.0            # the 26B-A4B's 14.1 GB of routed experts preloaded into host RAM
DEFAULT_CTX = 2048
DEFAULT_PORT = 8080


def host_platform() -> str:
    return targets.host_platform()


def host_problem(platform: str | None = None) -> str | None:
    """Linux x86_64 only, the matrix's committed platform: the macOS engine is Metal, the Vulkan path's Windows build is
    not tested, and ARM Linux is refused here rather than given a config the launch and update paths would refuse."""
    name = platform or host_platform()
    if name == "linux-x86_64":
        return None
    return (f"the Vulkan setup path is Linux x86_64 only for now ({name}); the Metal engine is the Mac path and the "
            "Vulkan path's Windows build is not tested (docs/VULKAN.md)")


DEVICE_RE = re.compile(r"DEVICE (\d+) name=(.*) memory_mib=(\d+) subgroup=(\d+) arithmetic=([01]) type=(\w+)$")


def parse_probe(text: str) -> tuple[list[dict] | None, str | None]:
    """`--probe` output: `DEVICE <i> name=... memory_mib=... subgroup=... arithmetic=0|1 type=...` lines (the name may
    contain spaces, so the line is matched as a whole)."""
    devices = []
    for line in text.splitlines():
        if line.startswith("PROBE_ERROR "):
            return None, line[len("PROBE_ERROR "):].strip()
        if not line.startswith("DEVICE "):
            continue
        match = DEVICE_RE.match(line)
        if match is None:
            return None, "malformed --probe line: " + line
        devices.append({"index": int(match.group(1)), "name": match.group(2),
                        "memory_mib": int(match.group(3)), "subgroup": int(match.group(4)),
                        "arithmetic": match.group(5) == "1", "type": match.group(6)})
    if not devices:
        return None, "no Vulkan device was listed"
    return devices, None


def probe_runner(runner: str | Path | None = None) -> tuple[list[dict] | None, str | None]:
    exe = Path(runner or RUNNER)
    if not exe.exists():
        return None, f"the engine is not built yet ({exe})"
    try:
        done = subprocess.run([str(exe), "--probe"], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"could not run {exe} --probe: {exc}"
    devices, error = parse_probe(done.stdout)
    if error:
        return None, error
    if not any(d["arithmetic"] for d in devices):
        return None, "no Vulkan device with the subgroup arithmetic the attention kernel needs"
    return devices, None


def choose_device(devices: list[dict], requested: int | None = None) -> tuple[dict | None, str | None]:
    if requested is not None:
        for device in devices:
            if device["index"] == requested:
                return device, None
        return None, f"--device {requested} is not one of the listed Vulkan devices (indexes {[d['index'] for d in devices]})"
    hardware = [d for d in devices if d["type"] in ("discrete", "integrated") and d["arithmetic"]]
    if not hardware:
        return None, "no hardware Vulkan GPU with subgroup arithmetic (the CPU/llvmpipe device is never chosen)"
    hardware.sort(key=lambda d: (d["type"] == "discrete", d["memory_mib"]), reverse=True)
    return hardware[0], None


def device_problem(device: dict) -> str | None:
    if device["type"] not in ("discrete", "integrated"):
        return (f"device {device['index']} ({device['name']}) is a {device['type']} device; the Gemma 4 engine needs "
                "a hardware GPU")
    if not device["arithmetic"]:
        return (f"device {device['index']} ({device['name']}) has no subgroup arithmetic; the attention kernel "
                "needs VK_SUBGROUP_FEATURE_ARITHMETIC_BIT")
    if device["memory_mib"] < MIN_VRAM_MIB:
        return (f"device {device['index']} ({device['name']}) has {device['memory_mib']} MiB device-local; the Gemma 4 "
                f"engine needs at least {MIN_VRAM_MIB} MiB for the dense weights, the KV cache and the reserve")
    return None


def model_problem(path: str | Path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return f"the model file {p} does not exist"
    if p.suffix.lower() != ".gguf":
        return f"{p} is not a .gguf file"
    facts = drafting.gguf_facts(p)
    if facts is None:
        return f"{p} is not a readable GGUF file"
    if facts.get("arch") != "gemma4":
        return (f"{p} is a {facts.get('arch') or 'unknown'} model; the Vulkan runner implements Gemma 4 "
                "(general.architecture gemma4)")
    return None


def find_tokenizer(model: str | Path, given: str | Path | None = None) -> Path | None:
    """The server's detokenizer files: tokenizer.json or vocab.json in the model's folder, or --tokenizer DIR."""
    folder = Path(given) if given else Path(model).parent
    if not folder.is_dir():
        return None
    for name in ("tokenizer.json", "vocab.json"):
        if (folder / name).is_file():
            return folder
    return None


def default_expert_vram_mib(device: dict) -> int:
    """Leave the dense weights, the KV cache and the 768 MiB reserve on the card; the rest may hold experts."""
    return max(1024, device["memory_mib"] - 4096)


def source_stamp(vulkan: str | Path | None = None) -> str:
    """The Vulkan build's own source fingerprint: ENGINE_SOURCES in setup.py does not include engine/vulkan."""
    root = Path(vulkan or VULKAN)
    h = hashlib.sha256()
    for part in ("CMakeLists.txt", "cmake", "src", "include", "tools", "tests"):
        base = root / part
        if not base.exists():
            continue
        files = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file())
        for f in files:
            h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def build_runner(force: bool = False, runner: str | Path | None = None, build: str | Path | None = None,
                 vulkan: str | Path | None = None) -> dict:
    exe = Path(runner or RUNNER)
    bdir = Path(build or BUILD)
    stamp = source_stamp(vulkan)
    meta_path = bdir / "BUILD.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    if not force and exe.exists() and meta.get("source_hash") == stamp and meta.get("backend") == BACKEND:
        S.say(f"  the Vulkan engine is current ({exe})")
        return meta
    S.say(f"  building the Vulkan engine: {Path(vulkan or VULKAN)} -> {bdir}, target strata_vulkan_gemma4_run")
    S.cmake_build(Path(vulkan or VULKAN), bdir, "strata_vulkan_gemma4_run", ["-DSTRATA_VULKAN_BUILD_TESTS=OFF"], None, "")
    version = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=120).stdout.strip()
    if not version:
        S.fail(f"the Vulkan engine build did not answer --version ({exe})", "delete the build folder and run again")
    meta = {"backend": BACKEND, "source": "local-vulkan", "version": version, "archs": [ARCH_TAG],
            "source_hash": stamp, "platform": host_platform(), "build_id": stamp}
    bdir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    S.ok(f"Vulkan engine built: {exe}")
    return meta


def write_config(path: str | Path, model: str | Path, tokenizer: str | Path, device: int, ctx: int,
                 expert_vram_mib: int, port: int, log_path: str | Path, cwd: str | Path | None = None,
                 exe: str | Path | None = None) -> dict:
    """The server's run config: Vulkan-native args only, --device instead of CUDA_VISIBLE_DEVICES, --ctx (models.describe
    reads it), no HIP flags and no "gpu" key."""
    base = Path(cwd or REPO)
    runner = Path(exe or RUNNER)
    try:
        exe_text = runner.relative_to(base).as_posix()
    except ValueError:
        exe_text = str(runner)
    cfg = {
        "backend": BACKEND,
        "exe": exe_text,
        "args": ["--model", str(Path(model).resolve()), "--ctx", str(int(ctx)), "--device", str(int(device)),
                 "--expert-ram", "on", "--expert-vram-mib", str(int(expert_vram_mib))],
        "cwd": str(base),
        "tokenizer": str(Path(tokenizer).resolve()),
        "model_name": "gemma4-26b-a4b-vulkan",
        "log": str(Path(log_path).resolve()),
        "port": int(port),
        "env": {},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    return cfg


def install(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="setup.py --backend vulkan",
        description="The explicit, Linux x86_64-only Vulkan setup path: build the runner, list the Vulkan devices, write the "
                    "run config for a local Gemma 4 GGUF. Nothing here is automatic and nothing falls back.")
    ap.add_argument("--model", help="the local Gemma 4 GGUF (required)")
    ap.add_argument("--tokenizer", help="the Hugging Face tokenizer directory (tokenizer.json or vocab.json); default: "
                                        "the model's folder")
    ap.add_argument("--ctx", "--context", dest="ctx", type=int, default=DEFAULT_CTX,
                    help=f"the context (default {DEFAULT_CTX}; the config passes --ctx)")
    ap.add_argument("--device", type=int, help="the --probe index; default: the discrete GPU with the most memory")
    ap.add_argument("--expert-vram-mib", type=int,
                    help="the expert cache budget (default: the card's device-local memory less 4096 MiB)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--check", action="store_true",
                    help="print the plan and stop; build and write nothing. Without a built engine the selected card "
                         "is not shown (the probe needs the runner): build first, then --check, or run the engine's "
                         "--probe directly")
    ap.add_argument("--no-build", action="store_true", help="use the existing engine, do not build")
    ap.add_argument("--force-build", action="store_true", help="build even when the source stamp is current")
    ap.add_argument("--yes", action="store_true", help="accepted for setup's other paths; this path asks nothing")
    ap.add_argument("--no-start", action="store_true", help="accepted; this path never starts the server")
    args = ap.parse_args(argv)

    platform_error = host_problem()
    if platform_error:
        S.fail(platform_error, "docs/VULKAN.md")
    if not args.model:
        S.fail("--backend vulkan needs --model PATH: a local Gemma 4 GGUF (no Hugging Face entry is pinned for it)",
               "example: ./setup.sh --backend vulkan --model /models/Gemma4-26B-A4B-Q4_K_M.gguf")
    model_error = model_problem(args.model)
    if model_error:
        S.fail(model_error, "the Vulkan runner implements Gemma 4 (docs/VULKAN.md)")
    tokenizer = find_tokenizer(args.model, args.tokenizer)
    if tokenizer is None:
        S.fail(f"the server's detokenizer needs tokenizer.json or vocab.json beside {Path(args.model).parent}",
               "pass --tokenizer DIR with the Hugging Face files, or put them beside the GGUF")
    if not 256 <= args.ctx <= 8192:
        S.fail(f"--ctx {args.ctx} is outside the setup path's 256..8192 range", "the engine accepts other values; "
               "this path keeps to the server's measured band (docs/VULKAN.md)")
    if not 1 <= args.port <= 65535:
        S.fail(f"--port {args.port} is not a TCP port")

    devices, error = (None, None)
    if args.check and not RUNNER.exists():
        devices = None
    else:
        devices, error = probe_runner()
        if error:
            S.fail(f"the Vulkan device probe failed: {error}",
                   "check the Vulkan loader and the GPU driver (vulkaninfo is not needed; the engine lists the devices)")
    device = None
    if devices is not None:
        device, error = choose_device(devices, args.device)
        if error:
            S.fail(error, "run the engine's --probe to see the indexes")
        problem = device_problem(device)
        if problem:
            S.fail(problem, "docs/VULKAN.md")
    if args.check:
        S.say(f"  model:     {Path(args.model).resolve()} (Gemma 4)")
        S.say(f"  tokenizer: {tokenizer}")
        S.say(f"  engine:    {RUNNER} ({'built' if RUNNER.exists() else 'not built yet'})")
        if device:
            S.say(f"  device:    {device['index']} {device['name']} ({device['memory_mib']} MiB, {device['type']})")
        else:
            S.say("  device:    not listed (the engine is not built; build it, then --check, or run --probe)")
        S.say(f"  config:    {args.config} (would be written)")
        S.say("  --check: nothing was built or written")
        return 0

    if args.no_build:
        if not RUNNER.exists():
            S.fail(f"--no-build but the Vulkan engine is not built ({RUNNER})", "drop --no-build")
        try:
            meta = json.loads((BUILD / "BUILD.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        if meta.get("backend") != BACKEND:
            S.warn(f"{RUNNER} has no Vulkan BUILD.json; using it anyway because --no-build was given")
    else:
        meta = build_runner(force=args.force_build)

    ram = S.ram_gb()
    if ram < MIN_RAM_GB:
        S.warn(f"this PC has {ram:.0f} GB of RAM; the Gemma 4 26B-A4B's 14.1 GB of routed experts are preloaded into "
               f"host RAM (docs/VULKAN.md). --expert-ram off streams them from the file and is slower.")
    expert = args.expert_vram_mib if args.expert_vram_mib is not None else default_expert_vram_mib(device)
    if expert < 512:
        S.fail(f"--expert-vram-mib {expert} is too small for a useful expert cache", "use 1024 or more")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    cfg = write_config(args.config, args.model, tokenizer, device["index"], args.ctx, expert, args.port, LOG)
    S.ok(f"wrote {args.config}")
    S.say(f"  backend:   {cfg['backend']}; device {device['index']} {device['name']}; context {args.ctx}; "
           f"expert cache {expert} MiB")
    S.say(f"  engine:    {RUNNER} (version {meta.get('version', '?')})")
    S.say(f"  start:     python -m serve.server --engine strata --config {args.config} --port {args.port}")
    S.say("  The server adds --serve; speculation is not wired into --serve yet (the one-shot --spec is unchanged).")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(install(sys.argv[1:]))
    except KeyboardInterrupt:
        S.say("\nstopped.")
        sys.exit(1)

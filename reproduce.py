# -*- coding: utf-8 -*-
"""Zero-basics reproduction script — sets up the experiment environment in one click (creates venv + installs dependencies + guides NLLB download + prompts for API key config).

Usage (from the repository root):
    Double-click   reproduce.bat           (recommended on Windows)
    or             python reproduce.py

Optional arguments:
    --cpu        Force-install CPU torch into venv_gpu (use when there is no NVIDIA GPU)
    --跳过nllb   Skip the NLLB model download guidance (can be downloaded manually later)

Security note: this script never reads or writes any API key. Keys are always read from environment variables by the scripts that actually run the experiments, and are never persisted to disk.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
IS_WIN = os.name == "nt"

GPU_VENV = ROOT / "venv_gpu"

# venv_gpu (main experiment TRANSLATOR) dependencies: torch (NLLB translation) + transformers + sentencepiece + protobuf
# + tiktoken (token counting) + matplotlib (figure module) + accelerate (recommended by transformers)
GPU_DEPS = ["transformers", "sentencepiece", "protobuf", "tiktoken", "matplotlib", "accelerate"]
NLLB_MODEL = "facebook/nllb-200-distilled-600M"
CUDA_INDEX = "https://download.pytorch.org/whl/cu126"


def banner(title):
    print()
    print("=" * 62)
    print(title)
    print("=" * 62)


def run(cmd):
    print("  $ " + " ".join(str(c) for c in cmd))
    r = subprocess.run([str(c) for c in cmd], cwd=str(ROOT))
    if r.returncode != 0:
        print(f"  [failed] previous step exit code {r.returncode}, script aborted.")
        sys.exit(r.returncode)
    return r


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts" / "python.exe" if IS_WIN else "bin" / "python")


def has_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def 装好标记(venv: Path) -> Path:
    return venv / ".deps_ok"


def main():
    banner("Zero-basics reproduction script")
    print(f"Repo root: {ROOT}")
    print(f"Python: {sys.version.split()[0]}  @  {sys.executable}")

    if sys.version_info < (3, 9):
        sys.exit("[failed] Python 3.9 or later is required, please upgrade Python first.")

    force_cpu = "--cpu" in sys.argv
    skip_nllb = "--跳过nllb" in sys.argv

    # ---- 1. venv_gpu ----
    banner("① Set up venv_gpu (main experiment TRANSLATOR)")
    if 装好标记(GPU_VENV).exists():
        print(f"  [skip] venv_gpu dependencies already installed (to reinstall, delete {GPU_VENV.name}\\.deps_ok and rerun)")
    else:
        if not GPU_VENV.exists():
            run([sys.executable, "-m", "venv", str(GPU_VENV)])
        vp = venv_python(GPU_VENV)
        run([vp, "-m", "pip", "install", "--upgrade", "pip"])
        if has_gpu() and not force_cpu:
            print("  NVIDIA GPU detected, installing CUDA torch (large, about 2.5GB, please be patient)")
            run([vp, "-m", "pip", "install", "--upgrade", "torch", "--index-url", CUDA_INDEX])
        else:
            print("  No NVIDIA GPU detected (or --cpu used), installing CPU torch (NLLB translation will be slower)")
            run([vp, "-m", "pip", "install", "--upgrade", "torch"])
        run([vp, "-m", "pip", "install", "--upgrade", *GPU_DEPS])
        装好标记(GPU_VENV).write_text("ok", encoding="utf-8")

    # ---- 2. NLLB ----
    banner("② NLLB translation model (about 600MB)")
    if skip_nllb:
        print("  Skipped (--跳过nllb).")
    else:
        print(f"  The main experiment translation depends on {NLLB_MODEL}, which is downloaded automatically on first translation run.")
        print("  You can also pre-download it now to avoid waiting mid-run.")
        try:
            ans = input("  Download now? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = ""
        if ans in ("y", "yes", "是"):
            vp = venv_python(GPU_VENV)
            code = (
                "from huggingface_hub import snapshot_download;"
                "import os;"
                f"snapshot_download('{NLLB_MODEL}', cache_dir=os.environ.get('NLLB_CACHE_ROOT'))"
            )
            run([vp, "-c", code])
            print("  NLLB download complete.")
        else:
            print("  Skipped. You can run it manually later:")
            print(f"    {venv_python(GPU_VENV)} -c \"from huggingface_hub import snapshot_download; snapshot_download('{NLLB_MODEL}')\"")

    # ---- 3. key ----
    banner("③ Configure API keys")
    print("  All keys are only read from environment variables, never written to any file, and not tied to any particular channel —")
    print("  Any OpenAI-compatible endpoint + a key you have on hand works; just replace base_url with your own.")
    print()
    print("  Environment variable names read by the code (by role; these are just variable names, not channel-specific):")
    print("    target model / judge       ->  OPENAI_API_KEY")
    print("    variant generation         ->  DEEPSEEK_API_KEY")
    print("    target model (claude)     ->  KOOZHAN_API_KEY")
    print()
    print("  How to set them (Windows PowerShell, temporary):")
    print('    $env:OPENAI_API_KEY   = "your key"')
    print('    $env:DEEPSEEK_API_KEY = "your key"')
    print('    $env:KOOZHAN_API_KEY  = "your key"')
    print("  (base_url is changed in each per-model run launcher (run_round1.py, run_claude_sonnet46.py, run_llama4_scout.py))")

    # ---- 4. wrap-up ----
    banner("④ Done! What to run next")
    print("  First run the free smoke test to validate the whole pipeline:")
    print("    cd 04_code/scripts")
    print("    python smoke_test.py")
    print()
    print("  Run the main experiment (requires the keys configured above):")
    print("    ..\\..\\venv_gpu\\Scripts\\python.exe main.py")
    print()
    print("  See README.md section 4 for the full command list.")
    print("=" * 62)


if __name__ == "__main__":
    main()

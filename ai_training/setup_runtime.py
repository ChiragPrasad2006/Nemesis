"""Portable setup & runtime bootstrapper for Nemesis.

Uses Python standard library only so it runs before any pip packages are
installed (and inside a PyInstaller single-file ``.exe``).
"""
from __future__ import annotations

import ctypes
import glob
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .paths import (
    BUNDLE_ROOT,
    DEFAULT_BASE_MODEL_REPO,
    DEFAULT_GITHUB_REPO,
    DEFAULT_HF_REPO,
    DEFAULT_LLAMA_TAG,
    REPO_ROOT,
    gguf_dir,
    gguf_search_dirs,
    models_root,
    resolve_adapter_dir,
    resolve_base_model_path,
    runtime_dir,
    user_data_root,
)

USER_AGENT = "Nemesis-Setup/1.0"

GGUF_FILES: Dict[str, str] = {
    "q4_k_m": "gguf/nemesis_gemma3_1b_q4_k_m.gguf",
    "q8_0": "gguf/nemesis_gemma3_1b_q8_0.gguf",
}

ADAPTER_FILES: Tuple[str, ...] = (
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
    "adapter/phase2_meta.json",
)

LLAMA_RELEASE_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{DEFAULT_LLAMA_TAG}"
LLAMA_SOURCE_ZIP = f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{DEFAULT_LLAMA_TAG}.zip"
UV_WINDOWS_ZIP = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"

LLAMA_ASSETS: Dict[str, Tuple[str, ...]] = {
    "cuda-13.5": (
        f"llama-{DEFAULT_LLAMA_TAG}-bin-win-cuda-13.5-x64.zip",
        f"cudart-llama-bin-win-cuda-13.5-x64.zip",
    ),
    "cuda-12.4": (
        f"llama-{DEFAULT_LLAMA_TAG}-bin-win-cuda-12.4-x64.zip",
        f"cudart-llama-bin-win-cuda-12.4-x64.zip",
    ),
    "vulkan": (f"llama-{DEFAULT_LLAMA_TAG}-bin-win-vulkan-x64.zip",),
    "cpu": (f"llama-{DEFAULT_LLAMA_TAG}-bin-win-cpu-x64.zip",),
}

ProgressFn = Callable[[str], None]


def _default_log(msg: str) -> None:
    print(msg, flush=True)


@dataclass
class HardwareProfile:
    """Detected GPU/CUDA/Vulkan/CPU profile of the current machine."""

    cpu_count: int
    ram_gb: float
    gpu_name: str
    cuda_driver_version: int  # e.g. 13050 for 13.5, 12040 for 12.4, 0 if absent
    has_vulkan: bool
    llama_variant: str  # cuda-13.5 | cuda-12.4 | vulkan | cpu
    torch_index_url: str


def _system_ram_gb() -> float:
    if os.name != "nt":
        return 16.0
    try:
        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("sullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        mem = _MemStatus()
        mem.dwLength = ctypes.sizeof(_MemStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return round(mem.ullTotalPhys / (1024 ** 3), 1)
    except Exception:
        pass
    return 16.0


def _probe_cuda_driver() -> int:
    """Return CUDA driver version integer via ``nvcuda.dll`` (0 if no NVIDIA driver)."""
    if os.name != "nt":
        return 0
    try:
        nvcuda = ctypes.WinDLL("nvcuda.dll")
        ver = ctypes.c_int(0)
        rc = nvcuda.cuDriverGetVersion(ctypes.byref(ver))
        if rc == 0:
            return int(ver.value)
    except Exception:
        pass
    return 0


def _probe_nvidia_gpu_name() -> str:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return ""


def _probe_vulkan() -> bool:
    if os.name != "nt":
        return False
    sys32 = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32" / "vulkan-1.dll"
    return sys32.exists()


def detect_hardware() -> HardwareProfile:
    """Inspect CPU, RAM, NVIDIA CUDA driver, and Vulkan availability."""
    cpu_count = os.cpu_count() or 4
    ram_gb = _system_ram_gb()
    cuda_ver = _probe_cuda_driver()
    gpu_name = _probe_nvidia_gpu_name() if cuda_ver > 0 else ""
    has_vulkan = _probe_vulkan()

    is_blackwell = "RTX 50" in gpu_name.upper()
    if cuda_ver >= 13000 or (cuda_ver >= 12080 and is_blackwell):
        llama_variant = "cuda-13.5"
        torch_index = "https://download.pytorch.org/whl/cu128"
    elif cuda_ver >= 12040:
        llama_variant = "cuda-12.4"
        torch_index = "https://download.pytorch.org/whl/cu126"
    elif has_vulkan:
        llama_variant = "vulkan"
        torch_index = "https://download.pytorch.org/whl/cpu"
    else:
        llama_variant = "cpu"
        torch_index = "https://download.pytorch.org/whl/cpu"

    override_variant = os.environ.get("NEMESIS_LLAMA_VARIANT", "").strip().lower()
    if override_variant in LLAMA_ASSETS:
        llama_variant = override_variant

    return HardwareProfile(
        cpu_count=cpu_count,
        ram_gb=ram_gb,
        gpu_name=gpu_name or ("Vulkan GPU" if has_vulkan else "CPU"),
        cuda_driver_version=cuda_ver,
        has_vulkan=has_vulkan,
        llama_variant=llama_variant,
        torch_index_url=torch_index,
    )


# ------------------------------------------------------------------ downloads
def download_file(
    url: str,
    dest: Path,
    label: Optional[str] = None,
    log: ProgressFn = _default_log,
    timeout: int = 60,
) -> Path:
    """Download ``url`` to ``dest`` atomically with resume + console progress."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0

    headers = {"User-Agent": USER_AGENT}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    display = label or dest.name
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing > 0:
            part.unlink(missing_ok=True)
            existing = 0
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            resp = urllib.request.urlopen(req, timeout=timeout)
        else:
            raise

    with resp:
        status = getattr(resp, "status", 200)
        if status == 200 and existing > 0:
            # Server ignored Range and sent full body; restart .part cleanly.
            existing = 0
            mode = "wb"
        elif status == 206 and existing > 0:
            mode = "ab"
        else:
            existing = 0
            mode = "wb"

        content_len = resp.headers.get("Content-Length")
        total = (int(content_len) + existing) if content_len and content_len.isdigit() else 0
        downloaded = existing
        last_pct = -1
        last_print = 0.0
        chunk_size = 1024 * 512

        log(f"[setup] downloading {display}...")
        with part.open(mode) as out:
            while True:
                buf = resp.read(chunk_size)
                if not buf:
                    break
                out.write(buf)
                downloaded += len(buf)
                now = time.time()
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct != last_pct and (pct % 5 == 0 or now - last_print >= 1.5 or pct == 100):
                        mb_done = downloaded / (1024 * 1024)
                        mb_tot = total / (1024 * 1024)
                        print(
                            f"\r  {display}: {pct:3d}% ({mb_done:.1f}/{mb_tot:.1f} MB)",
                            end="",
                            flush=True,
                        )
                        last_pct = pct
                        last_print = now
                elif now - last_print >= 1.5:
                    print(
                        f"\r  {display}: {downloaded / (1024 * 1024):.1f} MB",
                        end="",
                        flush=True,
                    )
                    last_print = now
        print("", flush=True)

    if dest.exists():
        dest.unlink()
    part.replace(dest)
    return dest


def hf_resolve_url(repo_id: str, remote_path: str) -> str:
    return f"https://huggingface.co/{repo_id}/resolve/main/{remote_path.lstrip('/')}"


def _find_existing_gguf(filename: str) -> Optional[Path]:
    for directory in gguf_search_dirs():
        candidate = Path(directory) / filename
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


def ensure_hf_models(
    repo_id: str = DEFAULT_HF_REPO,
    quant: str = "q4_k_m",
    out_gguf_dir: Optional[Path] = None,
    include_adapter: bool = True,
    out_adapter_dir: Optional[Path] = None,
    log: ProgressFn = _default_log,
) -> Dict[str, Path]:
    """Ensure the Nemesis Gemma 3 1B GGUF, vocab map, and QLoRA adapter are present."""
    target_gguf_dir = Path(out_gguf_dir) if out_gguf_dir else gguf_dir()
    target_gguf_dir.mkdir(parents=True, exist_ok=True)
    quants = list(GGUF_FILES) if quant == "all" else [quant]
    downloaded: Dict[str, Path] = {}

    for q in quants:
        remote = GGUF_FILES[q]
        fname = Path(remote).name
        existing = _find_existing_gguf(fname)
        target = target_gguf_dir / fname
        if existing is not None:
            downloaded[q] = existing
            log(f"[setup] model ready: {existing}")
            continue
        url = hf_resolve_url(repo_id, remote)
        download_file(url, target, label=f"{repo_id}/{remote}", log=log)
        downloaded[q] = target

    vocab_target = target_gguf_dir / "vocab_map.json"
    if not vocab_target.exists():
        download_file(
            hf_resolve_url(repo_id, "vocab_map.json"),
            vocab_target,
            label=f"{repo_id}/vocab_map.json",
            log=log,
        )
    downloaded["vocab_map"] = vocab_target

    if include_adapter:
        existing_adapter = resolve_adapter_dir()
        if (existing_adapter / "adapter_config.json").exists() and (
            existing_adapter / "adapter_model.safetensors"
        ).exists():
            downloaded["adapter"] = existing_adapter
            log(f"[setup] adapter ready: {existing_adapter}")
        else:
            dest_adapter = (
                Path(out_adapter_dir)
                if out_adapter_dir
                else (models_root() / "adapter")
            )
            dest_adapter.mkdir(parents=True, exist_ok=True)
            for remote in ADAPTER_FILES:
                dest_file = dest_adapter / Path(remote).name
                download_file(
                    hf_resolve_url(repo_id, remote),
                    dest_file,
                    label=f"{repo_id}/{remote}",
                    log=log,
                )
            downloaded["adapter"] = dest_adapter

    return downloaded


# ----------------------------------------------------------- llama.cpp runtime
def _find_usable_llama_dir() -> Optional[Path]:
    from .inference.llama_ctypes import DEFAULT_SEARCH_DIRS

    candidates: List[Path] = []
    env = os.environ.get("NEMESIS_LLAMA_DIR")
    if env:
        candidates.append(Path(env))
    candidates.extend([
        runtime_dir() / "llama.cpp",
        REPO_ROOT / "runtime" / "llama.cpp",
        REPO_ROOT / "llama.cpp",
        user_data_root() / "runtime" / "llama.cpp",
    ])
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend([exe_dir / "runtime" / "llama.cpp", exe_dir / "llama.cpp"])
    candidates.extend(Path(p) for p in DEFAULT_SEARCH_DIRS)
    for c in candidates:
        if (c / "llama.dll").exists() and (c / "ggml.dll").exists():
            return c
    return None


def _extract_flat_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if not name:
                continue
            target = dest_dir / name
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def _verify_llama_loads(lib_dir: Path) -> bool:
    """Verify ``llama.dll`` loads cleanly inside a subprocess to avoid DLL pollution."""
    code = (
        "import sys;"
        "from ai_training.inference.llama_ctypes import LlamaLibrary;"
        "lib = LlamaLibrary(sys.argv[1]);"
        "info = lib.check_defaults();"
        "print(info['devices'])"
    )
    env = dict(os.environ)
    pp = [str(REPO_ROOT), str(BUNDLE_ROOT)]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp)
    if getattr(sys, "frozen", False):
        # Running inside frozen exe: validate in-process safely only on fallback or rely on files.
        try:
            from .inference.llama_ctypes import LlamaLibrary

            lib = LlamaLibrary(lib_dir)
            lib.check_defaults()
            return True
        except Exception:
            return False
    try:
        res = subprocess.run(
            [sys.executable, "-c", code, str(lib_dir)],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
        return res.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def ensure_llama_runtime(
    hw: Optional[HardwareProfile] = None,
    target_dir: Optional[Path] = None,
    include_converter: bool = True,
    log: ProgressFn = _default_log,
) -> Path:
    """Ensure ``llama.cpp`` ``b13075`` DLLs (and converter scripts) exist."""
    existing = _find_usable_llama_dir()
    if existing is not None:
        log(f"[setup] llama.cpp ready: {existing}")
        llama_dir = existing
    else:
        hw = hw or detect_hardware()
        llama_dir = Path(target_dir) if target_dir else (runtime_dir() / "llama.cpp")
        cache_zips = runtime_dir() / "_downloads"
        cache_zips.mkdir(parents=True, exist_ok=True)

        fallback_order = [hw.llama_variant]
        for fb in ("vulkan", "cpu"):
            if fb not in fallback_order:
                fallback_order.append(fb)

        installed = False
        for variant in fallback_order:
            assets = LLAMA_ASSETS[variant]
            try:
                log(f"[setup] installing llama.cpp {DEFAULT_LLAMA_TAG} ({variant}) for {hw.gpu_name}...")
                if llama_dir.exists():
                    shutil.rmtree(llama_dir, ignore_errors=True)
                for asset in assets:
                    zip_path = download_file(
                        f"{LLAMA_RELEASE_BASE}/{asset}",
                        cache_zips / asset,
                        label=asset,
                        log=log,
                    )
                    _extract_flat_zip(zip_path, llama_dir)
                    zip_path.unlink(missing_ok=True)
                if _verify_llama_loads(llama_dir):
                    installed = True
                    break
                log(f"[setup] llama.cpp ({variant}) failed load check; trying fallback...")
            except Exception as exc:
                log(f"[setup] llama.cpp ({variant}) setup warning: {exc}")

        if not installed:
            raise RuntimeError("Could not install a working llama.cpp b13075 runtime.")

    os.environ["NEMESIS_LLAMA_DIR"] = str(llama_dir)

    if include_converter:
        ensure_llama_converter(log=log)

    return llama_dir


def ensure_llama_converter(log: ProgressFn = _default_log) -> Path:
    """Ensure patched ``convert_hf_to_gguf.py`` + ``gguf-py`` exist for Adapt AI export."""
    from .export.quantize_gguf import CONVERT_DIRS
    from .export.patch_converter import patch_file

    for d in CONVERT_DIRS:
        script = Path(d) / "convert_hf_to_gguf.py"
        if script.exists():
            try:
                patch_file(script)
            except Exception:
                pass
            return Path(d)

    target = runtime_dir() / "llama_cpp_convert"
    target.mkdir(parents=True, exist_ok=True)
    zip_path = runtime_dir() / "_downloads" / f"llama-{DEFAULT_LLAMA_TAG}-src.zip"
    download_file(LLAMA_SOURCE_ZIP, zip_path, label=f"llama.cpp {DEFAULT_LLAMA_TAG} converter", log=log)

    prefix = f"llama.cpp-{DEFAULT_LLAMA_TAG}/"
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename[len(prefix) :] if info.filename.startswith(prefix) else info.filename
            if rel == "convert_hf_to_gguf.py" or rel.startswith("gguf-py/"):
                out_path = target / rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, out_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    zip_path.unlink(missing_ok=True)
    patch_file(target / "convert_hf_to_gguf.py")
    os.environ["NEMESIS_CONVERT_DIR"] = str(target)
    log(f"[setup] converter ready: {target}")
    return target


# ----------------------------------------------------------- Python / Adapt AI
def _is_real_python(exe: Path) -> bool:
    if not exe.exists():
        return False
    # Filter Microsoft Store WindowsApps shim.
    if "WindowsApps" in str(exe):
        return False
    try:
        res = subprocess.run(
            [str(exe), "-c", "import sys; print(sys.version_info[:2])"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def _find_system_python() -> Optional[Path]:
    candidates: List[Path] = []
    if os.name == "nt":
        for ver in ("3.10", "3.11", "3.12"):
            try:
                res = subprocess.run(
                    ["py", f"-{ver}", "-c", "import sys; print(sys.executable)"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    candidates.append(Path(res.stdout.strip()))
            except Exception:
                pass
    for name in ("python3", "python"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for c in candidates:
        if _is_real_python(c):
            return c
    return None


def _ensure_uv(log: ProgressFn = _default_log) -> Path:
    which_uv = shutil.which("uv")
    if which_uv:
        return Path(which_uv)
    uv_dir = runtime_dir() / "uv"
    uv_exe = uv_dir / "uv.exe"
    if uv_exe.exists():
        return uv_exe
    zip_path = runtime_dir() / "_downloads" / "uv.zip"
    download_file(UV_WINDOWS_ZIP, zip_path, label="uv Python package manager", log=log)
    _extract_flat_zip(zip_path, uv_dir)
    zip_path.unlink(missing_ok=True)
    if not uv_exe.exists():
        raise RuntimeError("uv.exe missing after download")
    return uv_exe


def _venv_has_adapt_packages(py_exe: Path) -> bool:
    if not py_exe.exists():
        return False
    # Check module availability via importlib.util.find_spec instead of eagerly
    # importing torch/transformers/CUDA DLLs on every launch (which can exceed 30s
    # under cold Windows disk cache or antivirus scanning).
    probe = (
        "import importlib.util as u; "
        "mods = ('torch', 'transformers', 'peft', 'accelerate', 'safetensors', 'gguf', 'huggingface_hub', 'numpy'); "
        "missing = [m for m in mods if u.find_spec(m) is None]; "
        "print('OK' if not missing else 'MISSING:' + ','.join(missing))"
    )
    try:
        res = subprocess.run(
            [str(py_exe), "-c", probe],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return res.returncode == 0 and "OK" in res.stdout
    except (subprocess.TimeoutExpired, OSError):
        return False


def find_existing_venv_python() -> Optional[Path]:
    """Return a ready Python interpreter for server + Adapt AI if already present."""
    candidates: List[Path] = []
    env_py = os.environ.get("NEMESIS_PYTHON")
    if env_py:
        candidates.append(Path(env_py))
    candidates.extend([
        REPO_ROOT / ".venv" / "Scripts" / "python.exe",
        user_data_root() / ".venv" / "Scripts" / "python.exe",
        Path(r"D:\MLops\.venv\Scripts\python.exe"),
    ])
    for c in candidates:
        if c.exists() and _venv_has_adapt_packages(c):
            return c
    return None


def ensure_python_env(
    hw: Optional[HardwareProfile] = None,
    install_adapt_deps: bool = True,
    log: ProgressFn = _default_log,
) -> Optional[Path]:
    """Create ``.venv`` and install PyTorch + QLoRA + HF deps so Adapt AI works."""
    ready = find_existing_venv_python()
    if ready is not None:
        log(f"[setup] Python environment ready: {ready}")
        return ready
    if not install_adapt_deps:
        return None

    hw = hw or detect_hardware()
    venv_dir = REPO_ROOT / ".venv" if os.access(REPO_ROOT, os.W_OK) else (user_data_root() / ".venv")
    venv_py = venv_dir / "Scripts" / "python.exe"

    uv_exe: Optional[Path] = None
    try:
        uv_exe = _ensure_uv(log=log)
    except Exception as exc:
        log(f"[setup] uv bootstrap warning: {exc}")

    if not venv_py.exists():
        if uv_exe is not None:
            log(f"[setup] creating Python 3.11 environment at {venv_dir}...")
            subprocess.run(
                [str(uv_exe), "venv", "--python", "3.11", str(venv_dir)],
                check=True,
            )
        else:
            sys_py = _find_system_python()
            if sys_py is None:
                raise RuntimeError("No Python 3.10+ found and uv download failed.")
            log(f"[setup] creating venv with {sys_py}...")
            subprocess.run([str(sys_py), "-m", "venv", str(venv_dir)], check=True)

    req_file = REPO_ROOT / "requirements.txt"
    if not req_file.exists():
        req_file = BUNDLE_ROOT / "requirements.txt"

    log(f"[setup] installing PyTorch ({hw.torch_index_url.rsplit('/', 1)[-1]}) + Adapt AI packages (~3-4 GB first time)...")
    if uv_exe is not None:
        subprocess.run(
            [
                str(uv_exe), "pip", "install", "--python", str(venv_py),
                "torch>=2.4", "--index-url", hw.torch_index_url,
            ],
            check=True,
        )
        other_pkgs = _filtered_requirements(req_file, exclude_torch=True, include_bnb=hw.cuda_driver_version > 0)
        if other_pkgs:
            subprocess.run(
                [str(uv_exe), "pip", "install", "--python", str(venv_py), *other_pkgs],
                check=True,
            )
    else:
        subprocess.run(
            [str(venv_py), "-m", "pip", "install", "--upgrade", "pip"],
            check=True,
        )
        subprocess.run(
            [str(venv_py), "-m", "pip", "install", "torch>=2.4", "--index-url", hw.torch_index_url],
            check=True,
        )
        other_pkgs = _filtered_requirements(req_file, exclude_torch=True, include_bnb=hw.cuda_driver_version > 0)
        if other_pkgs:
            subprocess.run(
                [str(venv_py), "-m", "pip", "install", *other_pkgs],
                check=True,
            )

    if not _venv_has_adapt_packages(venv_py):
        raise RuntimeError("Python environment setup finished but required packages failed verification.")
    log(f"[setup] Python environment ready: {venv_py}")
    return venv_py


def _filtered_requirements(req_file: Path, exclude_torch: bool, include_bnb: bool) -> List[str]:
    if not req_file.exists():
        pkgs = [
            "numpy>=1.26,<3", "huggingface_hub>=0.24", "safetensors>=0.4", "gguf>=0.14",
            "transformers>=4.51", "peft>=0.14", "accelerate>=1.0", "sentencepiece>=0.2",
            "protobuf>=4.25", "pytest>=7.4,<9",
        ]
        if include_bnb:
            pkgs.append("bitsandbytes>=0.45")
        return pkgs
    out: List[str] = []
    for raw in req_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pkg = line.split(">=")[0].split("==")[0].split("<")[0].strip().lower()
        if exclude_torch and pkg == "torch":
            continue
        if not include_bnb and pkg == "bitsandbytes":
            continue
        out.append(line)
    return out


def ensure_base_model_for_adapt(
    venv_py: Optional[Path],
    non_interactive: bool = False,
    log: ProgressFn = _default_log,
) -> Optional[str]:
    """Ensure ``google/gemma-3-1b-pt`` is cached locally for Phase 5 Adapt AI.

    If the gated HF repo fails with 401/403 and no token is set, offers a
    one-time prompt (or skips cleanly without blocking gameplay).
    """
    resolved = resolve_base_model_path()
    if resolved != DEFAULT_BASE_MODEL_REPO:
        log(f"[setup] base model ready: {resolved}")
        return resolved

    if venv_py is None or not venv_py.exists():
        return None

    target_dir = models_root() / "gemma-3-1b-pt"
    if (target_dir / "config.json").exists() and any(target_dir.glob("*.safetensors")):
        os.environ["NEMESIS_BASE_MODEL"] = str(target_dir)
        return str(target_dir)

    script = (
        "import sys; from huggingface_hub import snapshot_download; "
        "snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])"
    )
    log("[setup] checking google/gemma-3-1b-pt base model cache (for Adapt AI)...")
    res = subprocess.run(
        [str(venv_py), "-c", script, DEFAULT_BASE_MODEL_REPO, str(target_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and (target_dir / "config.json").exists():
        os.environ["NEMESIS_BASE_MODEL"] = str(target_dir)
        log(f"[setup] base model ready: {target_dir}")
        return str(target_dir)

    err = (res.stderr or res.stdout or "").strip()
    if non_interactive:
        log("[setup] note: google/gemma-3-1b-pt requires HF access for Adapt AI; skipping in non-interactive mode (gameplay works normally).")
        return None

    if "401" in err or "403" in err or "gated" in err.lower() or "token" in err.lower():
        log(
            "\n[setup] Note: 'google/gemma-3-1b-pt' (used only by post-battle Adapt AI) "
            "is a gated Hugging Face model.\n"
            "  1) Accept license at: https://huggingface.co/google/gemma-3-1b-pt\n"
            "  2) Paste your HF token below to download it now, or press Enter to skip "
            "(the game will play normally right away)."
        )
        try:
            token = input("HF_TOKEN (optional, Enter to skip): ").strip()
        except EOFError:
            token = ""
        if token:
            env = dict(os.environ)
            env["HF_TOKEN"] = token
            res2 = subprocess.run(
                [str(venv_py), "-c", script, DEFAULT_BASE_MODEL_REPO, str(target_dir)],
                env=env,
                check=False,
            )
            if res2.returncode == 0 and (target_dir / "config.json").exists():
                os.environ["NEMESIS_BASE_MODEL"] = str(target_dir)
                log(f"[setup] base model ready: {target_dir}")
                return str(target_dir)
    else:
        log(f"[setup] base model download skipped ({err.splitlines()[-1] if err else 'unknown error'}); gameplay is unaffected.")
    return None


# --------------------------------------------------------------- Unity player
def _find_installed_unity_editor() -> Optional[Path]:
    hub_root = Path(r"C:\Program Files\Unity\Hub\Editor")
    if not hub_root.exists():
        return None
    preferred = hub_root / "6000.6.10f1" / "Editor" / "Unity.exe"
    if preferred.exists():
        return preferred
    for editor in sorted(hub_root.glob("6000.*/Editor/Unity.exe"), reverse=True):
        return editor
    for editor in sorted(hub_root.glob("*/Editor/Unity.exe"), reverse=True):
        return editor
    return None


def _extract_player_zip(zip_path: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        strip_prefix = ""
        for n in names:
            if n.lower().endswith("/nemesis.exe"):
                strip_prefix = n[: -len("Nemesis.exe")]
                break
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename
            if strip_prefix and rel.startswith(strip_prefix):
                rel = rel[len(strip_prefix) :]
            if not rel:
                continue
            target = dest_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    exe = dest_dir / "Nemesis.exe"
    if not exe.exists():
        raise FileNotFoundError(f"Nemesis.exe not found inside {zip_path}")
    return exe


def ensure_workspace_sources(log: ProgressFn = _default_log) -> Path:
    """When running as a standalone frozen .exe outside a repo clone, unpack
    the bundled ``ai_training``, ``boxing_sim``, and ``requirements.txt`` into
    ``REPO_ROOT`` (``%LOCALAPPDATA%\\Nemesis``) so ``.venv`` and Adapt AI work.
    """
    if (REPO_ROOT / "ai_training" / "inference" / "server.py").exists():
        return REPO_ROOT
    if BUNDLE_ROOT == REPO_ROOT or not (BUNDLE_ROOT / "ai_training").exists():
        return REPO_ROOT
    log(f"[setup] initializing Nemesis workspace at {REPO_ROOT}...")
    REPO_ROOT.mkdir(parents=True, exist_ok=True)
    for folder in ("ai_training", "boxing_sim"):
        src = BUNDLE_ROOT / folder
        if src.exists():
            shutil.copytree(src, REPO_ROOT / folder, dirs_exist_ok=True)
    req_src = BUNDLE_ROOT / "requirements.txt"
    if req_src.exists():
        shutil.copy2(req_src, REPO_ROOT / "requirements.txt")
    return REPO_ROOT


def ensure_unity_player(log: ProgressFn = _default_log) -> Path:
    """Locate, unpack, download, or build ``Nemesis.exe``."""
    exe_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else REPO_ROOT
    direct_candidates = [
        REPO_ROOT / "Builds" / "Nemesis" / "Nemesis.exe",
        exe_dir / "Builds" / "Nemesis" / "Nemesis.exe",
        exe_dir / "player" / "Nemesis.exe",
        user_data_root() / "player" / "Nemesis.exe",
    ]
    for candidate in direct_candidates:
        if candidate.exists() and (candidate.parent / "UnityPlayer.dll").exists():
            log(f"[setup] Unity player ready: {candidate}")
            return candidate

    # Full-setup executable bundles the Unity player folder/zip under _MEIPASS/player_bundle.
    bundled_dir = BUNDLE_ROOT / "player_bundle"
    if (bundled_dir / "Nemesis.exe").exists():
        dest = (REPO_ROOT / "Builds" / "Nemesis") if os.access(REPO_ROOT, os.W_OK) else (user_data_root() / "player")
        log(f"[setup] unpacking bundled Unity player -> {dest}...")
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(bundled_dir, dest, dirs_exist_ok=True)
        return dest / "Nemesis.exe"
    bundled_zip = BUNDLE_ROOT / "player_bundle" / "NemesisPlayer-win64.zip"
    if bundled_zip.exists():
        dest = (REPO_ROOT / "Builds" / "Nemesis") if os.access(REPO_ROOT, os.W_OK) else (user_data_root() / "player")
        log(f"[setup] extracting bundled Unity player -> {dest}...")
        return _extract_player_zip(bundled_zip, dest)

    # Try downloading prebuilt player zip if hosted via custom URL, HF, or GitHub Releases.
    dest_dir = (REPO_ROOT / "Builds" / "Nemesis") if os.access(REPO_ROOT, os.W_OK) else (user_data_root() / "player")
    urls: List[str] = []
    if os.environ.get("NEMESIS_PLAYER_URL"):
        urls.append(os.environ["NEMESIS_PLAYER_URL"])
    urls.extend([
        hf_resolve_url(DEFAULT_HF_REPO, "player/NemesisPlayer-win64.zip"),
        f"https://github.com/{DEFAULT_GITHUB_REPO}/releases/latest/download/NemesisPlayer-win64.zip",
    ])
    tmp_zip = runtime_dir() / "_downloads" / "NemesisPlayer-win64.zip"
    for url in urls:
        try:
            download_file(url, tmp_zip, label="Nemesis Unity Player (win64)", log=log, timeout=30)
            exe = _extract_player_zip(tmp_zip, dest_dir)
            tmp_zip.unlink(missing_ok=True)
            log(f"[setup] Unity player downloaded: {exe}")
            return exe
        except Exception:
            tmp_zip.with_suffix(".zip.part").unlink(missing_ok=True)

    # Finally, if Unity Editor is installed and Assets/ exists, build it locally.
    unity = _find_installed_unity_editor()
    if unity is not None and (REPO_ROOT / "Assets").exists():
        log(f"[setup] building Unity player with {unity.parent.parent.name}...")
        log_file = REPO_ROOT / "Logs" / "unity_setup_build.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                str(unity),
                "-batchmode",
                "-quit",
                "-nographics",
                "-projectPath",
                str(REPO_ROOT),
                "-buildTarget",
                "Win64",
                "-executeMethod",
                "Nemesis.Editor.NemesisStandaloneBuild.BuildWindows",
                "-logFile",
                str(log_file),
            ],
            check=False,
        )
        built = REPO_ROOT / "Builds" / "Nemesis" / "Nemesis.exe"
        if proc.returncode == 0 and built.exists():
            return built

    raise FileNotFoundError(
        "Nemesis.exe Unity player not found.\n"
        "Either:\n"
        "  - Download Nemesis-Full-Setup.exe / NemesisPlayer-win64.zip from GitHub Releases and extract into Builds\\Nemesis\\, OR\n"
        "  - Open the repo in Unity 6000.6.10f1 and choose Nemesis -> Build Standalone Windows."
    )

#!/usr/bin/env python3
"""One-command build pipeline for HakuEngine (LUT packing + sm_86 CUDA cubin + OpenMP/XLA-FFI C++ .so)."""
from __future__ import annotations

import importlib.resources as res
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import jax.ffi
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CSRC = ROOT / "csrc"
BUILD = ROOT / "build"


def pack_luts(out_path: Path) -> None:
    if out_path.exists() and out_path.stat().st_size == 8 + (2031250 + 61036 + 1953125 * 3) * 4:
        print(f"[build] Reusing existing packed LUTs: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
        return

    t0 = time.perf_counter()
    print("[build] Packing Mahjax shanten (73.1 MB -> 8.1 MB 18-bit), hand, and yaku LUTs...")
    with res.as_file(res.files("mahjax._src.cache").joinpath("shanten_cache.npz")) as p:
        sh = np.asarray(np.load(p)["data"], dtype=np.uint32)
    assert sh.shape == (2031250, 9), sh.shape
    assert int(sh.max()) <= 3, f"Expected all shanten marginal entries <= 3, got {sh.max()}"

    packed_sh = np.zeros((2031250,), dtype=np.uint32)
    for col in range(9):
        packed_sh |= (sh[:, col] & np.uint32(3)) << np.uint32(2 * col)

    with res.as_file(res.files("mahjax._src.cache").joinpath("hand_cache.npz")) as p:
        hc = np.ascontiguousarray(np.asarray(np.load(p)["data"], dtype=np.uint32).reshape(-1))
    assert hc.shape == (61036,), hc.shape

    with res.as_file(res.files("mahjax._src.cache").joinpath("yaku_cache.npz")) as p:
        yc = np.ascontiguousarray(np.asarray(np.load(p)["data"], dtype=np.uint32).reshape(-1))
    assert yc.shape == (1953125 * 3,), yc.shape

    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<II", 0x554B4148, 1))  # "HAKU" v1
        f.write(packed_sh.tobytes())
        f.write(hc.tobytes())
        f.write(yc.tobytes())
    tmp.replace(out_path)
    print(f"[build] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t0:.2f}s")


def prepare_cuda_sdk_shim(shim_dir: Path) -> Path:
    """Assemble a clean local CUDA SDK layout from Python's nvidia-* packages for clang++ + ptxas."""
    import nvidia
    nv_root = Path(list(nvidia.__path__)[0])
    cuda_rt_inc = nv_root / "cuda_runtime" / "include"
    cuda_nvcc_dir = nv_root / "cuda_nvcc"
    if not cuda_rt_inc.exists():
        cuda_rt_inc = nv_root / "cu13" / "include"

    inc = shim_dir / "include"
    inc.mkdir(parents=True, exist_ok=True)
    for src_dir in (cuda_rt_inc, cuda_nvcc_dir / "include", nv_root / "cuda_cccl" / "include", nv_root / "cu13" / "include"):
        if src_dir.exists():
            for item in src_dir.iterdir():
                dst = inc / item.name
                if not dst.exists():
                    os.symlink(item, dst)

    for stub in ("curand_mtgp32_kernel.h", "texture_fetch_functions.h", "surface_functions.h"):
        sp = inc / stub
        if not sp.exists():
            sp.write_text("// stub for clang cuda wrapper\n")

    for sub in ("bin", "nvvm"):
        dst = shim_dir / sub
        if not dst.exists():
            os.symlink(cuda_nvcc_dir / sub, dst)

    return shim_dir


def detect_gpu_arch() -> str:
    env_arch = os.environ.get("HAKU_CUDA_ARCH")
    if env_arch:
        return env_arch
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0].strip()
        major, minor = out.split(".")
        return f"sm_{major}{minor}"
    except Exception:
        return "sm_86"


def build_all() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    pack_luts(BUILD / "haku_luts.bin")

    arch = detect_gpu_arch()
    shim = prepare_cuda_sdk_shim(BUILD / "_cuda_sdk")
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    gcc_dir = f"/usr/lib/gcc/x86_64-linux-gnu/{gcc_major}"

    ptx_path = BUILD / "haku_kernels.ptx"
    cubin_path = BUILD / "haku_kernels.cubin"
    so_path = BUILD / "libhaku_engine.so"

    t0 = time.perf_counter()
    cu_headers = list(CSRC.glob("*.h")) + [CSRC / "haku_kernels.cu"]
    latest_cu_mtime = max(p.stat().st_mtime for p in cu_headers)
    if cubin_path.exists() and cubin_path.stat().st_mtime >= latest_cu_mtime:
        print(f"[build] Reusing up-to-date {cubin_path.name} ({cubin_path.stat().st_size / 1024:.1f} KB)")
    else:
        print(f"[build] Compiling CUDA device kernels -> {arch} PTX & SASS cubin...")
        clang_cmd = [
            "clang++", "-std=c++17", "-O3", "-S", "-x", "cuda", "--cuda-device-only",
            str(CSRC / "haku_kernels.cu"),
            f"-I{CSRC}",
            f"--gcc-install-dir={gcc_dir}",
            f"--cuda-path={shim}",
            f"--cuda-gpu-arch={arch}",
            "-Wno-unknown-cuda-version",
            "-o", str(ptx_path),
        ]
        subprocess.run(clang_cmd, check=True)

        ptxas_bin = shim / "bin" / "ptxas"
        if not ptxas_bin.exists():
            ptxas_bin = Path(shutil.which("ptxas") or "ptxas")
        subprocess.run([str(ptxas_bin), "-O3", f"-arch={arch}", "-v", str(ptx_path), "-o", str(cubin_path)], check=True)
        print(f"[build] Built {cubin_path.name} ({cubin_path.stat().st_size / 1024:.1f} KB) in {time.perf_counter() - t0:.2f}s")

    t1 = time.perf_counter()
    print("[build] Compiling host C++17 OpenMP + CUDA Driver + JAX XLA FFI shared library...")
    gxx_cmd = [
        "g++", "-std=c++17", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
        str(CSRC / "haku_host.cpp"),
        f"-I{CSRC}",
        f"-I{jax.ffi.include_dir()}",
        "-ldl", "-lpthread",
        "-o", str(so_path),
    ]
    subprocess.run(gxx_cmd, check=True)
    print(f"[build] Built {so_path.name} ({so_path.stat().st_size / 1024:.1f} KB) in {time.perf_counter() - t1:.2f}s")


if __name__ == "__main__":
    build_all()

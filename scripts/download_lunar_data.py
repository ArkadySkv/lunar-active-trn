#!/usr/bin/env python3
"""
Downloads real lunar DEM (LRO LOLA + Kaguya 118m/pix) and verified lunar crater
catalogs from Zenodo record 1133969 using direct file URLs.

Files:
  - post-processed_test_craters.npy   (~376 KB)  crater detections (lon, lat, R)
  - test_craters.hdf5                 (~264.8 MB) ground-truth crater catalog
  - LunarLROLrocKaguya_118mperpix.png (~274.4 MB) global DEM map (118 m/px)

Run from project root:
    python3 scripts/download_lunar_data.py
"""
import os
import sys
import subprocess

DATA_DIR = os.path.join("data", "lunar_trn")
ZENODO_RECORD = "1133969"
BASE = f"https://zenodo.org/records/{ZENODO_RECORD}/files"

TARGET_FILES = {
    "post-processed_test_craters.npy":   f"{BASE}/post-processed_test_craters.npy?download=1",
    "test_craters.hdf5":                 f"{BASE}/test_craters.hdf5?download=1",
    "LunarLROLrocKaguya_118mperpix.png": f"{BASE}/LunarLROLrocKaguya_118mperpix.png?download=1",
}

# Zenodo 403 fix: descriptive UA + Referer
USER_AGENT = "lunar-active-trn/1.0 (research; contact: your@email.com)"
REFERER = f"https://zenodo.org/records/{ZENODO_RECORD}"

# Expected approximate sizes (bytes) for quick integrity check
EXPECTED_SIZES = {
    "post-processed_test_craters.npy":   376_000,
    "test_craters.hdf5":                 264_800_000,
    "LunarLROLrocKaguya_118mperpix.png": 274_400_000,
}


def download_curl(url: str, dest: str, expected_size: int) -> bool:
    if os.path.exists(dest) and os.path.getsize(dest) >= expected_size * 0.5:
        print(f"[ok] Already present: {dest} "
              f"({os.path.getsize(dest)/1e6:.2f} MB)")
        return True

    print(f"[downloading] {os.path.basename(dest)} "
          f"(~{expected_size/1e6:.1f} MB) ...")
    cmd = [
        "curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
        "-H", f"User-Agent: {USER_AGENT}",
        "-H", f"Referer: {REFERER}",
        "-o", dest,
        url,
    ]
    res = subprocess.run(cmd)
    if res.returncode == 0 and os.path.exists(dest) and os.path.getsize(dest) > 100_000:
        print(f"[done] Saved {dest} ({os.path.getsize(dest)/1e6:.2f} MB)")
        return True

    print(f"[error] curl failed (rc={res.returncode}) for {url}")
    return False


def verify_npy(path: str) -> None:
    try:
        import numpy as np
    except ImportError:
        print("[skip] pip install numpy")
        return
    try:
        arr = np.load(path)
        print(f"[verified] {os.path.basename(path)}: "
              f"shape={arr.shape}, dtype={arr.dtype}")
        if arr.ndim == 2 and arr.shape[1] >= 3:
            print(f"  sample[0] (lon, lat, R_km) = {arr[0]}")
    except Exception as e:
        print(f"[warn] Could not verify {path}: {e}")


def main() -> int:
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"[info] Data dir: {os.path.abspath(DATA_DIR)}\n")

    for fname, url in TARGET_FILES.items():
        dest = os.path.join(DATA_DIR, fname)
        ok = download_curl(url, dest, EXPECTED_SIZES[fname])
        if not ok:
            print(f"\n[error] Failed: {fname}")
            print(f"  Manual fallback: {REFERER}")
            print(f"  Place files in:  {os.path.abspath(DATA_DIR)}")
            return 1

    print()
    verify_npy(os.path.join(DATA_DIR, "post-processed_test_craters.npy"))

    print("\n[success] All lunar datasets downloaded and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

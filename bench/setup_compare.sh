#!/usr/bin/env bash
# Installs what bench/compare.py needs into ~/cmp: uv, Python 3.12, vLLM, SGLang and the CUDA build components.
# No sudo, nothing outside $CMP_HOME except the Fugue build. Downloads about 9 GB, takes 18 GB of disk.
# Steps that are already done are skipped, so it can be run again. Tested on WSL2 Ubuntu 26.04, driver 591.86 (CUDA 13.1).
set -euo pipefail
R="${CMP_HOME:-$HOME/cmp}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UV=0.14.0 VLLM=0.35.0 SGLANG=1.0.1
CUDA=13.1.2 # not newer than the "CUDA Version" that nvidia-smi prints
mkdir -p "$R/dl" "$R/bin" "$R/cuda"
cd "$R"
export UV_CACHE_DIR="$R/uv-cache" UV_PYTHON_INSTALL_DIR="$R/python" UV_NO_CONFIG=1 UV_HTTP_TIMEOUT=300

cat >dl/fetch.py <<'P'
# fetch.py uv VERSION | fetch.py cuda VERSION: downloads into dl/ and checks the published SHA-256
import hashlib, json, os, sys, urllib.request as u
def open_(url): return u.urlopen(u.Request(url, headers={"User-Agent": "python-client"}), timeout=120)
def get(url, out, sha):
    for _ in range(4):
        try:
            h = hashlib.sha256()
            with open_(url) as r, open(out, "wb") as f:
                while b := r.read(1 << 20):
                    f.write(b); h.update(b)
            if h.hexdigest() == sha:
                return print("ok", os.path.basename(out), flush=True)
            print("wrong checksum:", out, flush=True)
        except OSError as e:
            print("retry:", out, e, flush=True)
    sys.exit("failed: " + out)
what, version = sys.argv[1:]
if what == "uv":
    files = json.load(open_(f"https://pypi.org/pypi/uv/{version}/json"))["urls"]
    f = next(f for f in files if f["filename"].endswith("manylinux_2_17_x86_64.whl"))
    get(f["url"], "dl/uv.whl", f["digests"]["sha256"])
else:
    base = "https://developer.download.nvidia.com/compute/cuda/redist/"
    d = json.load(open_(f"{base}redistrib_{version}.json"))
    for k in "cuda_nvcc cuda_crt libnvvm libnvptxcompiler cuda_cudart cuda_culibos cuda_cccl cuda_profiler_api cuda_nvml_dev libcublas".split():
        a = d[k].get("linux-x86_64") or d[k]["linux-all"]
        get(base + a["relative_path"], f"dl/{k}.tar.xz", a["sha256"])
P

if [ ! -x bin/uv ]; then
  python3 -I dl/fetch.py uv "$UV"
  python3 -I -m zipfile -e dl/uv.whl dl/uvx
  install -m 755 "$(find dl/uvx -name uv -type f)" bin/uv
fi
for pkg in "vllm==$VLLM" "sglang==$SGLANG"; do
  venv="venv-${pkg%%=*}"
  if ! "$venv/bin/python" -c "import importlib.metadata as m; assert m.version('${pkg%%=*}') == '${pkg##*=}'" 2>/dev/null; then
    bin/uv python install 3.12 --no-bin
    [ -d "$venv" ] || bin/uv venv --python 3.12 "$venv"
    bin/uv pip install --python "$venv/bin/python" "$pkg"
  fi
  echo "ok $pkg"
done
if [ ! -x cuda/bin/nvcc ]; then
  python3 -I dl/fetch.py cuda "$CUDA"
  for f in dl/*.tar.xz; do
    skip=(); [[ $f == *libcublas* ]] && skip=(--exclude='*.a') # 1 GB of static libraries
    tar -xJf "$f" -C cuda --strip-components=1 "${skip[@]}"
  done
fi

# Three fixes, all inside $R/cuda:
# nvcc looks in lib64, the archives have lib
[ -e cuda/lib64 ] || ln -s lib cuda/lib64
# glibc 2.43 declares rsqrt and rsqrtf with noexcept, CUDA 13.1 without
H=cuda/include/crt/math_functions.h
if grep -qE 'rsqrtf?\((double|float) x\);$' $H; then # rewriting it needlessly would rebuild all CUDA code
  sed -i -E 's/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (double|float) +rsqrtf?\((double|float) x\));$/\1 noexcept(true);/' $H
fi
# FlashInfer compiles its kernels with this nvcc and needs the cuRAND headers; vLLM's venv has them.
# vLLM's default flash-attn kernels do not load on this driver ("unsupported toolchain").
ln -sf "$R"/venv-vllm/lib/python3.12/site-packages/nvidia/cu13/include/curand*.h cuda/include/
echo "ok cuda $(cuda/bin/nvcc --version | grep -oE 'V[0-9.]+')"

cd "$ROOT"
export CUDACXX="$R/cuda/bin/nvcc" CUDAToolkit_ROOT="$R/cuda"
cmake --preset cuda >/dev/null
cmake --build --preset cuda -j "${JOBS:-6}" | tail -1
echo "ok fugue: $HOME/build/fugue/cuda/fugue"

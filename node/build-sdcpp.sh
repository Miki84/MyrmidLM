#!/usr/bin/env bash
# Builds stable-diffusion.cpp's sd-server for a host's image model.
# MyrmidLM runs this itself (dashboard: host card, "Bilder"); by hand:
#
#   bash build-sdcpp.sh --dest ~/.cache/myrmid/sdcpp
#
# Backend: CUDA if nvcc and an NVIDIA GPU are there, else Vulkan if its headers
# and glslc are there, else CPU. Without the web UI (no Node needed): the API is enough.
set -euo pipefail
# a step that fails without output (test, cp ...) would leave the log ending
# in the last good line: say which one it was
trap 'echo "FEHLER: Zeile $LINENO, Befehl: $BASH_COMMAND (Code $?)"' ERR

DEST=""
REPO="${SD_CPP_REPO:-https://github.com/leejet/stable-diffusion.cpp.git}"
REF="${SD_CPP_REF:-master}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dest) DEST="$2"; shift 2 ;;
        -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$DEST" ]] || { echo "--dest fehlt" >&2; exit 2; }
SRC="$DEST/src"
BUILD="$DEST/build"
mkdir -p "$DEST"
# "backend" is written last: until then MyrmidLM counts the engine as not built (a build cut off
# while linking leaves a binary that exists but does not run)
rm -f "$DEST/backend"
# such a binary looks up to date to cmake and would not be linked again
if [[ -e "$BUILD/bin/sd-server" && ! -x "$BUILD/bin/sd-server" ]]; then
    echo "==> sd-server von einem abgebrochenen Bau entfernt"
    rm -f "$BUILD/bin/sd-server"
fi
have() { command -v "$1" >/dev/null 2>&1; }

if ! have nvcc && [[ -x /usr/local/cuda/bin/nvcc ]]; then export PATH="/usr/local/cuda/bin:$PATH"; fi
backend=cpu
if have nvcc && have nvidia-smi && nvidia-smi -L >/dev/null 2>&1; then
    backend=cuda
elif have glslc && [[ -f /usr/include/vulkan/vulkan.h ]]; then
    backend=vulkan
fi
echo "==> Backend: $backend"

for t in git cmake g++; do
    have "$t" || { echo "$t fehlt (wird auch für llama.cpp gebraucht): bitte installieren" >&2; exit 1; }
done

if [[ ! -d "$SRC/.git" ]]; then
    echo "==> Hole stable-diffusion.cpp ($REF)"
    git clone -q --depth 1 --branch "$REF" --recursive --shallow-submodules "$REPO" "$SRC"
else
    echo "==> Aktualisiere stable-diffusion.cpp ($REF)"
    git -C "$SRC" fetch -q --depth 1 origin "$REF"
    git -C "$SRC" reset -q --hard FETCH_HEAD
    git -C "$SRC" submodule update -q --init --recursive --depth 1
fi

flags=(-DCMAKE_BUILD_TYPE=Release -DSD_SERVER_BUILD_FRONTEND=OFF -DGGML_NATIVE=ON)
case "$backend" in
    cuda)
        archs="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d '. ' \
            | grep -E '^[0-9]+$' | sort -un | paste -sd';' || true)"
        nvcc_major="$(nvcc --version 2>/dev/null | grep -oE 'release [0-9]+' | grep -oE '[0-9]+$' || true)"
        if [[ -n "$archs" && -n "$nvcc_major" ]] && (( nvcc_major >= 13 )); then
            keep=""
            for a in ${archs//;/ }; do (( a >= 75 )) && keep+="${keep:+;}$a"; done
            archs="$keep"
        fi
        echo "==> CUDA-Architekturen: ${archs:-75;80;86;89}"
        flags+=(-DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${archs:-75;80;86;89}") ;;
    vulkan) flags+=(-DSD_VULKAN=ON) ;;
esac

echo "==> Konfiguriere"
cmake -S "$SRC" -B "$BUILD" "${flags[@]}"
echo "==> Baue sd-server (CUDA dauert 10 bis 30 Minuten)"
cmake --build "$BUILD" -j "$(nproc)" --target sd-server
if [[ -e "$BUILD/bin/sd-server" && ! -x "$BUILD/bin/sd-server" ]]; then
    chmod +x "$BUILD/bin/sd-server" 2>/dev/null || true
    if [[ ! -x "$BUILD/bin/sd-server" ]]; then
        echo "FEHLER: $BUILD/bin/sd-server ist da, darf aber nicht ausgeführt werden:"
        echo "    $(stat -c '%A %U' "$BUILD/bin/sd-server" 2>/dev/null)  Mount: $(findmnt -no OPTIONS -T "$BUILD/bin" 2>/dev/null)"
        echo "    Steht dort noexec: MyrmidLM aktualisieren (ab 2.22.7 darf der Dienst dort Programme starten)"
        echo "    oder sudo systemctl restart myrmid-host."
        exit 1
    fi
fi
if [[ ! -x "$BUILD/bin/sd-server" ]]; then
    echo "FEHLER: $BUILD/bin/sd-server fehlt nach dem Bau. Vorhanden:"
    find "$BUILD" -maxdepth 3 -name 'sd-server*' -printf '    %p\n' 2>/dev/null || true
    df -h "$DEST" | tail -1
    exit 1
fi
echo "$backend" > "$DEST/backend"
git -C "$SRC" rev-parse --short HEAD > "$DEST/commit"
echo "==> Fertig: $BUILD/bin/sd-server ($backend)"

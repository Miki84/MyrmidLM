#!/usr/bin/env bash
# Builds whisper.cpp's whisper-server for a host's speech recognition.
# MyrmidLM runs this itself (dashboard: host card, "Spracherkennung"); by hand:
#
#   bash build-whispercpp.sh --dest ~/.cache/myrmid/whispercpp
#
# Backend: CUDA if nvcc and an NVIDIA GPU are there, else Vulkan if its headers
# and glslc are there, else CPU.
set -euo pipefail
# a step that fails without output (test, cp ...) would leave the log ending
# in the last good line: say which one it was
trap 'echo "FEHLER: Zeile $LINENO, Befehl: $BASH_COMMAND (Code $?)"' ERR

DEST=""
REPO="${WHISPER_CPP_REPO:-https://github.com/ggml-org/whisper.cpp.git}"
REF="${WHISPER_CPP_REF:-master}"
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
if [[ -e "$BUILD/bin/whisper-server" && ! -x "$BUILD/bin/whisper-server" ]]; then
    echo "==> whisper-server von einem abgebrochenen Bau entfernt"
    rm -f "$BUILD/bin/whisper-server"
fi
have() { command -v "$1" >/dev/null 2>&1; }

# nvcc: in PATH, /usr/local/cuda, else a versioned toolkit (/usr/local/cuda-12.9 is what MyrmidLM sets up for
# Strata on Pascal/Volta). A card older than Turing (V100, P40 ...) needs CUDA 12: CUDA 13 dropped them.
cc_min="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d '. ' | grep -E '^[0-9]+$' | sort -n | head -1 || true)"
nvcc_ver() { "$1" --version 2>/dev/null | grep -oE 'release [0-9]+' | grep -oE '[0-9]+$' || true; }
pick=""
for c in "$(command -v nvcc || true)" /usr/local/cuda/bin/nvcc $(ls -d /usr/local/cuda-*/bin/nvcc 2>/dev/null | sort -rV); do
    [[ -n "$c" && -x "$c" ]] || continue
    v="$(nvcc_ver "$c")"
    if [[ -n "$cc_min" && -n "$v" ]] && (( cc_min < 75 && v >= 13 )); then
        [[ -n "$pick" ]] || pick="$c"   # only if nothing better turns up
        continue
    fi
    pick="$c"; break
done
if [[ -n "$pick" ]]; then
    export PATH="$(dirname "$pick"):$PATH"
    export CUDACXX="$pick"
fi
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
    echo "==> Hole whisper.cpp ($REF)"
    git clone -q --depth 1 --branch "$REF" --recursive --shallow-submodules "$REPO" "$SRC"
else
    echo "==> Aktualisiere whisper.cpp ($REF)"
    git -C "$SRC" fetch -q --depth 1 origin "$REF"
    git -C "$SRC" reset -q --hard FETCH_HEAD
    git -C "$SRC" submodule update -q --init --recursive --depth 1
fi

flags=(-DCMAKE_BUILD_TYPE=Release -DWHISPER_BUILD_SERVER=ON -DWHISPER_BUILD_TESTS=OFF -DWHISPER_SDL2=OFF -DGGML_NATIVE=ON)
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
        echo "==> CUDA: $(command -v nvcc) (Version $nvcc_major)"
        if (( nvcc_major == 12 )); then
            # CUDA 12 takes GCC up to 14 (newer distributions have 15)
            gcc_major="$(gcc -dumpversion 2>/dev/null | cut -d. -f1 || echo 0)"
            if (( gcc_major > 14 )); then
                for v in 14 13 12; do
                    if [[ -x "/usr/bin/g++-$v" ]]; then
                        echo "==> Host-Compiler für CUDA 12: g++-$v"
                        export CUDAHOSTCXX="/usr/bin/g++-$v"
                        flags+=(-DCMAKE_CUDA_HOST_COMPILER="/usr/bin/g++-$v")
                        break
                    fi
                done
                [[ -n "${CUDAHOSTCXX:-}" ]] || { echo "FEHLER: GCC $gcc_major ist für CUDA 12 zu neu und g++-14 fehlt: sudo apt install g++-14"; exit 1; }
            fi
            # glibc 2.41+ declares sinpi/cospi/rsqrt noexcept, CUDA 12's header not: MyrmidLM patches it when it
            # sets up Strata (root); without that the build fails with "exception specification is incompatible"
            mf="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")/targets/x86_64-linux/include/crt/math_functions.h"
            if grep -q 'cospi' /usr/include/x86_64-linux-gnu/bits/mathcalls.h 2>/dev/null && [[ -f "$mf" ]] \
                && grep -qE '\bcospi\(double x\);' "$mf"; then
                echo "FEHLER: CUDA 12 passt noch nicht zur glibc dieses Systems ($mf)."
                echo "    Einmal als root: sudo myrmid strata setup (passt den Header an), dann die Spracherkennung neu einschalten."
                exit 1
            fi
        fi
        flags+=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${archs:-75;80;86;89}") ;;
    vulkan) flags+=(-DGGML_VULKAN=ON) ;;
esac

echo "==> Konfiguriere"
cmake -S "$SRC" -B "$BUILD" "${flags[@]}"
echo "==> Baue whisper-server (CUDA dauert 5 bis 15 Minuten)"
cmake --build "$BUILD" -j "$(nproc)" --target whisper-server
if [[ -e "$BUILD/bin/whisper-server" && ! -x "$BUILD/bin/whisper-server" ]]; then
    chmod +x "$BUILD/bin/whisper-server" 2>/dev/null || true
    if [[ ! -x "$BUILD/bin/whisper-server" ]]; then
        echo "FEHLER: $BUILD/bin/whisper-server ist da, darf aber nicht ausgeführt werden:"
        echo "    $(stat -c '%A %U' "$BUILD/bin/whisper-server" 2>/dev/null)  Mount: $(findmnt -no OPTIONS -T "$BUILD/bin" 2>/dev/null)"
        echo "    Steht dort noexec: MyrmidLM aktualisieren (ab 2.22.7 darf der Dienst dort Programme starten)"
        echo "    oder sudo systemctl restart myrmid-host."
        exit 1
    fi
fi
if [[ ! -x "$BUILD/bin/whisper-server" ]]; then
    echo "FEHLER: $BUILD/bin/whisper-server fehlt nach dem Bau. Vorhanden:"
    find "$BUILD" -maxdepth 3 -name 'whisper-server*' -printf '    %p\n' 2>/dev/null || true
    df -h "$DEST" | tail -1
    exit 1
fi
echo "$backend" > "$DEST/backend"
git -C "$SRC" rev-parse --short HEAD > "$DEST/commit"
echo "==> Fertig: $BUILD/bin/whisper-server ($backend)"

#!/usr/bin/env bash
# Linux / macOS сборка simd-vector-engine (аналог build_cpp.bat для Windows).
#
#   ./build.sh          — собрать Rust + C++
#   ./build.sh cpp      — только C++
#   ./build.sh rust     — только Rust
#   ./build.sh run      — собрать и сразу прогнать оба бенчмарка

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MODE="${1:-all}"
JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"

have() { command -v "$1" >/dev/null 2>&1; }

build_cpp() {
  if ! have cmake; then
    echo "cmake не найден."
    echo "  Debian/Ubuntu : sudo apt-get install -y cmake ninja-build g++"
    echo "  Fedora/RHEL   : sudo dnf install -y cmake ninja-build gcc-c++"
    echo "  Arch          : sudo pacman -S --needed cmake ninja gcc"
    echo "  macOS         : brew install cmake ninja"
    return 1
  fi

  # Ninja быстрее, но не обязателен — падаем на Unix Makefiles.
  GEN_ARGS=()
  if have ninja; then GEN_ARGS=(-G Ninja); fi

  echo "==> cmake configure"
  cmake -S cpp -B cpp/build "${GEN_ARGS[@]}" -DCMAKE_BUILD_TYPE=Release

  echo "==> cmake build (-j $JOBS)"
  cmake --build cpp/build --config Release -j "$JOBS"

  echo "==> готово: cpp/build/bench"
}

build_rust() {
  if ! have cargo; then
    echo "cargo не найден. Установите: https://rustup.rs"
    return 1
  fi
  echo "==> cargo build --release"
  cargo build --release
  echo "==> cargo test --release"
  cargo test --release
  echo "==> готово: target/release/bench"
}

case "$MODE" in
  cpp)  build_cpp ;;
  rust) build_rust ;;
  run)
    build_rust
    build_cpp
    echo; echo "########## RUST ##########"; ./target/release/bench
    echo; echo "########## C++  ##########"; ./cpp/build/bench
    ;;
  all)
    build_rust
    build_cpp
    ;;
  *)
    echo "неизвестный режим: $MODE (all|cpp|rust|run)"; exit 2 ;;
esac

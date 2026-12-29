#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export BLOOD_TOOLCHAIN=local
compiler=${BLOOD:-blood}
out=${OUT:-build}
mkdir -p "$out"
case $(uname -s) in
  Darwin) ext=dylib ;;
  Linux) ext=so ;;
  *) echo 'Native builds currently support macOS and Linux.' >&2; exit 1 ;;
esac
"$compiler" --version | tee "$out/version.txt"
"$compiler" check
"$compiler" lint
"$compiler" test --release
"$compiler" build bridge --release --emit cdylib --emit-header "$out/stats.h" -o "$out/stats.$ext"
"$compiler" build bridge --release --emit cdylib --target wasm32-unknown-unknown -o "$out/stats.wasm"

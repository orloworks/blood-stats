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
stage=$(mktemp -d "$out/bindings.XXXXXX")
trap 'rm -rf "$stage"' EXIT
"$compiler" build bridge --release --emit cdylib --emit-header "$stage/stats.h" -o "$stage/stats.$ext"
"$compiler" build bridge --release --emit cdylib --target wasm32-unknown-unknown --emit-header "$stage/stats.wasm.h" -o "$stage/stats.wasm"
# The pinned generator is source-only and works without a network connection.
bridge=${BLOOD_BRIDGE_SRC:-}
if [[ -z "$bridge" ]]; then
  shasum -a 256 -c vendor/blood-bridge.sha256
  bridge="$stage/bridge"
  mkdir -p "$bridge"
  tar -xzf vendor/blood-bridge.tar.gz -C "$bridge"
fi
BLOOD="$compiler" python3 "$bridge/scripts/embed.py" Stats bindings/_blood_bridge --also Learning \
  --discover . --package bridge --header "$stage/stats.h" --wasm-header "$stage/stats.wasm.h" --compile
mv "$stage"/{stats.h,stats."$ext",stats.wasm} "$out/"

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
stage=$(mktemp -d "$out/bindings.XXXXXX")
trap 'rm -rf "$stage"' EXIT
# Reuse a verified archive between builds. A source checkout works offline.
rev=f80f3f7dc7fe0a953e502faee6e9f314567ab8c9
digest=8815aa4f90483ceb1f70c3749e03ef4463f65d6b2e8d562d0693a40154344eaa
bridge=${BLOOD_BRIDGE_SRC:-}
if [[ -z "$bridge" ]]; then
  archive="$out"/bridge-$rev.tar.gz
  if [[ ! -f "$archive" ]]; then
    curl -fsSL --retry 3 "https://codeload.github.com/orloworks/blood-bridge/tar.gz/$rev" -o "$archive.part"
    mv "$archive.part" "$archive"
  fi
  echo "$digest  $archive" | shasum -a 256 -c -
  bridge="$stage/bridge"
  mkdir -p "$bridge"
  tar -xzf "$archive" --strip-components=1 -C "$bridge"
fi
python3 "$bridge/scripts/embed.py" stats bindings/_blood_bridge --also learning

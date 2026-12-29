#!/usr/bin/env bash
# Print the verified compiler path. Never change the system default.
set -euo pipefail
case "$(uname -s)/$(uname -m)" in
  Linux/x86_64) platform=linux-x86_64 ;;
  Darwin/arm64) platform=macos-arm64 ;;
  *) echo 'Set explicit compiler paths on this platform.' >&2; exit 1 ;;
esac
version=${1:?expected 0.0.25 or 0.0.26}
case "$version/$platform" in
  0.0.25/macos-arm64) digest=d480f13c805a11a829297fd5dcc9cb0cef71fbcbbacae87725dd3edaabdbe566 ;;
  0.0.26/macos-arm64) digest=d057a989731a975d68da322a5cee546b72dff5a0553ae9a7df0bf3cdbe2bf028 ;;
  0.0.25/linux-x86_64) digest=0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84 ;;
  0.0.26/linux-x86_64) digest=48d8559540831112ae35d5699db990eec5176566eee8e3ac29505fd34e62c1e6 ;;
  *) echo 'No verified archive for that compiler.' >&2; exit 1 ;;
esac
root="${COMPILER_CACHE:-$(cd "$(dirname "$0")/.." && pwd)/.toolchains}"
dest="$root/$platform-$digest"
mkdir -p "$root"
if [[ ! -x "$dest/blood" ]]; then
  scratch=$(mktemp -d "$root/install.XXXXXX")
  trap 'rm -rf "$scratch"' EXIT
  curl -fsSL --retry 3 "https://github.com/anomalyco/blood/releases/download/v$version/blood-$version-$platform.tar.gz" -o "$scratch/archive"
  echo "$digest  $scratch/archive" | shasum -a 256 -c - >&2
  mkdir "$scratch/bin"
  tar -xzf "$scratch/archive" -C "$scratch/bin"
  mv "$scratch/bin" "$dest"
fi
echo "$dest/blood"

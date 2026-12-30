#!/usr/bin/env bash
# Test both installed distributions outside the checkout, then keep verified files.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
out=$(cd "${OUT:-build}" && pwd)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
py=$stage/python/blood_sklearn
js=$stage/js
adapter=bindings/_blood_bridge
mkdir -p "$py/_blood_bridge" "$js/_blood_bridge" "$stage/packages" "$stage/check"
case $(uname -s) in
  Darwin) ext=dylib ;;
  Linux) ext=so ;;
  *) echo 'Native packages currently support macOS and Linux.' >&2; exit 1 ;;
esac
cp packaging/{pyproject.toml,setup.py} "$stage/python/"
cp blood_sklearn/{*.py,api.json} "$out"/{stats.h,stats."$ext",version.txt} "$py/"
cp "$adapter"/{*.py,LICENSE} "$py/_blood_bridge/"
cp packaging/package.json bindings/stats.{mjs,d.mts} "$out"/{stats.wasm,version.txt} "$js/"
cp "$adapter"/{*.mjs,*.d.mts,LICENSE} "$js/_blood_bridge/"
for dest in "$stage/python" "$js"; do
  cp -R LICENSE NOTICE licenses "$dest/"
done
python3 -m pip wheel --disable-pip-version-check --no-deps -q -w "$stage/packages" "$stage/python"
(cd "$js" && npm pack --silent --pack-destination "$stage/packages")
cd "$stage/check"
unset BLOOD_STATS_LIBRARY
export PYTHONPATH="$stage/check/site"
python3 -m pip install --no-index --no-deps -q --target site "$stage"/packages/*.whl
npm install --prefix "$PWD" --ignore-scripts --no-audit --offline --no-fund "$stage"/packages/*.tgz
python3 "$root/tests/sklearn_api.py" --installed
cp "$root"/tests/connectors.{mjs,mts} .
tsc --strict --noEmit --target es2022 --module nodenext connectors.mts
python3 "$root/tests/connectors.py"
mkdir -p "$out/packages"
cp "$stage"/packages/* "$out/packages/"

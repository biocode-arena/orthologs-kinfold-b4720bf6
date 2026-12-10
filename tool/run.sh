#!/bin/sh
# usage: run.sh <proteomes.tar> <out.tsv> <threads>
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ "$#" -lt 3 ]; then
  echo "usage: run.sh <proteomes.tar> <out.tsv> <threads>" >&2
  exit 2
fi
if [ ! -x "$DIR/bin/kinfold_base" ]; then
  # build.sh was not run (or failed): build now
  sh "$DIR/build.sh" >&2
fi
BIN="$DIR/bin/kinfold_base"
if [ -x "$DIR/bin/kinfold_v3" ] && grep -q -w avx2 /proc/cpuinfo 2>/dev/null \
   && grep -q -w bmi2 /proc/cpuinfo 2>/dev/null && grep -q -w fma /proc/cpuinfo 2>/dev/null; then
  BIN="$DIR/bin/kinfold_v3"
fi
exec "$BIN" "$1" "$2" "$3"

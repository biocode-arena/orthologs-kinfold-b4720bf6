#!/bin/sh
# Builds the KinFold binaries inside this directory (bin/).
set -e
cd "$(dirname "$0")"
mkdir -p bin
CXX="${CXX:-g++}"
FLAGS="-std=c++17 -O3 -pthread -fno-math-errno -Wall -Wno-unused-result"
# portable baseline build (always)
$CXX $FLAGS -o bin/kinfold_base src/kinfold.cpp
# AVX2 build (selected at run time only when the CPU supports it)
if $CXX $FLAGS -march=x86-64-v3 -o bin/kinfold_v3 src/kinfold.cpp 2>/dev/null; then
  :
else
  rm -f bin/kinfold_v3
fi
echo "build ok"

#!/usr/bin/env bash
# Download Threads at a fixed commit, and build the program that test_vs_threads.py uses.
#
# This needs git, a C++17 compiler, and the Boost headers (e.g. libboost-dev).
#
# Threads is licensed under GPL-3.0, whereas lshmm is licensed under MIT. The download and
# the program are put in build/, which git ignores. Do not commit or distribute them
# as part of lshmm.
set -euo pipefail

REPO=https://github.com/PalamaraLab/threads
COMMIT=25c6c0d104069177d76ae7489c98a1c7721b05df

HERE=$(cd "$(dirname "$0")" && pwd)
BUILD="$HERE/../../build/threads"
mkdir -p "$BUILD"
BUILD=$(cd "$BUILD" && pwd)

if [ ! -d "$BUILD/source/.git" ]; then
    git init -q "$BUILD/source"
fi
git -C "$BUILD/source" fetch -q --depth 1 "$REPO" "$COMMIT"
git -C "$BUILD/source" checkout -q --detach "$COMMIT"

SRC="$BUILD/source/src"
"${CXX:-g++}" -std=c++17 -O2 -I "$SRC" -o "$BUILD/diploid_ls" "$HERE/diploid_ls.cpp" \
    "$SRC/ThreadsFastLS.cpp" "$SRC/Demography.cpp" "$SRC/HMM.cpp" \
    "$SRC/Node.cpp" "$SRC/State.cpp"
echo "Built $BUILD/diploid_ls"

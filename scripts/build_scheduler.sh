#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
python_bin=${PYTHON:-python}
ext="_C$("$python_bin" -m pybind11 --extension-suffix)"
flags=(-shared -fPIC)
if [[ $(uname -s) == Darwin ]]; then
    prefix=$(brew --prefix xxhash)
    flags=(-bundle -undefined dynamic_lookup -I"$prefix/include" -L"$prefix/lib")
fi
"${CXX:-c++}" -std=c++17 -O3 "${flags[@]}" $("$python_bin" -m pybind11 --includes) \
    csrc/pybind.cpp -lxxhash -o "$ext.tmp"
mv "$ext.tmp" "$ext"

#pragma once

// Minimal NumPy `.npy` reader for fixture loading in tests.
// Supports the subset OBELISK actually uses today: little-endian float64
// arrays of arbitrary rank, no pickled object arrays, no Fortran order.
//
// Why bother instead of bringing in cnpy/libnpy: zero external deps, the
// .npy format header is tiny, and tests should never depend on something
// chunkier than a fixture loader.

#include <cstddef>
#include <string>
#include <vector>

namespace obelisk::io {

// Generic float64 .npy loader. Returns flat data + shape. Throws
// std::runtime_error on any mismatch (not a .npy, wrong dtype, fortran order).
struct NpyArrayF64 {
    std::vector<double>        data;
    std::vector<std::size_t>   shape;
};
NpyArrayF64 load_npy_f64(const std::string& path);

// Convenience wrapper. Asserts the file is 1-D, returns the data vector.
std::vector<double> load_npy_f64_1d(const std::string& path);

// Convenience wrapper for 3-D. Returns flat data; shape exposed via out-params.
// Total length = d0 * d1 * d2.
std::vector<double> load_npy_f64_3d(const std::string& path,
                                    std::size_t& d0, std::size_t& d1, std::size_t& d2);

// Write a float64 array as a v1 .npy file. `data.size()` must equal the product
// of `shape`. Parent directories of `path` are created if needed. Overwrites
// any existing file at `path`.
void save_npy_f64(const std::string& path,
                  const std::vector<double>& data,
                  const std::vector<std::size_t>& shape);

}  // namespace obelisk::io

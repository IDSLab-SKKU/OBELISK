// client/test/test_npy.cu — npy writer/reader roundtrip.
//
// Self-contained: no fixture, no CKKS context, no GPU state. Verifies the
// minimal .npy implementation the whole fixture flow rests on:
//   1. save_npy_f64 → load_npy_f64 roundtrip is bit-exact (f64 values + shape)
//   2. load_npy_f64_1d / load_npy_f64_3d convenience wrappers agree
//   3. loading a missing file throws (never silently returns garbage)
//
// Exit 0 = PASS, 1 = FAIL.

#include "npy.cuh"

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

static int fail(const char* what) {
    std::fprintf(stderr, "[test_npy] FAIL — %s\n", what);
    return 1;
}

int main() {
    const fs::path dir = fs::temp_directory_path() / "obelisk_test_npy";
    fs::create_directories(dir);
    const std::string path3d = (dir / "arr3d.npy").string();
    const std::string path1d = (dir / "arr1d.npy").string();

    // --- 3-D roundtrip, bit-exact ------------------------------------------
    const std::vector<std::size_t> shape{3, 4, 5};
    std::vector<double> data(3 * 4 * 5);
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = (static_cast<double>(i) - 30.0) * 0.125;  // exact in binary
    }
    obelisk::io::save_npy_f64(path3d, data, shape);

    const auto arr = obelisk::io::load_npy_f64(path3d);
    if (arr.shape != shape)      return fail("3d shape mismatch");
    if (arr.data != data)        return fail("3d data not bit-exact");

    std::size_t d0 = 0, d1 = 0, d2 = 0;
    const auto flat = obelisk::io::load_npy_f64_3d(path3d, d0, d1, d2);
    if (d0 != 3 || d1 != 4 || d2 != 5) return fail("load_npy_f64_3d shape out-params");
    if (flat != data)                  return fail("load_npy_f64_3d data mismatch");

    // --- 1-D roundtrip -------------------------------------------------------
    const std::vector<double> vec{-1.5, 0.0, 0.25, 1e-9, 42.0};
    obelisk::io::save_npy_f64(path1d, vec, {vec.size()});
    if (obelisk::io::load_npy_f64_1d(path1d) != vec) return fail("1d roundtrip");

    // --- Missing file must throw --------------------------------------------
    bool threw = false;
    try {
        obelisk::io::load_npy_f64((dir / "does_not_exist.npy").string());
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) return fail("missing file did not throw");

    fs::remove_all(dir);
    std::printf("[test_npy] PASS\n");
    return 0;
}

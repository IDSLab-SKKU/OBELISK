#include "npy.cuh"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace obelisk::io {

namespace {

// .npy magic: "\x93NUMPY" + version (major, minor) + header_len (uint16 in v1, uint32 in v2+)
constexpr char kMagic[] = "\x93NUMPY";

// Find the value of a key in the python-dict-as-string header, returning the
// raw text between the first '(' or quote after the key and the matching close.
// Tiny ad-hoc parser — the .npy header dict is well-defined and small.
std::string extract_value(const std::string& header, const std::string& key) {
    auto pos = header.find("'" + key + "'");
    if (pos == std::string::npos) {
        throw std::runtime_error(".npy header missing key: " + key);
    }
    pos = header.find(':', pos);
    if (pos == std::string::npos) throw std::runtime_error(".npy header malformed at key: " + key);
    ++pos;
    while (pos < header.size() && (header[pos] == ' ' || header[pos] == '\t')) ++pos;

    if (pos >= header.size()) throw std::runtime_error(".npy header truncated at key: " + key);

    char open = header[pos];
    char close;
    if (open == '\'')      close = '\'';
    else if (open == '"')  close = '"';
    else if (open == '(')  close = ')';
    else                   { close = ','; }   // bare value (e.g., False)

    if (close == ',') {
        auto end = header.find(',', pos);
        if (end == std::string::npos) end = header.find('}', pos);
        return header.substr(pos, end - pos);
    } else {
        ++pos;
        auto end = header.find(close, pos);
        if (end == std::string::npos) throw std::runtime_error(".npy header unterminated value at key: " + key);
        return header.substr(pos, end - pos);
    }
}

// Parse a tuple shape string like "256, 128, 768" or "16384," into a vector.
std::vector<std::size_t> parse_shape(const std::string& shape) {
    std::vector<std::size_t> dims;
    std::size_t i = 0;
    while (i < shape.size()) {
        while (i < shape.size() && (shape[i] == ' ' || shape[i] == '\t' || shape[i] == ',')) ++i;
        if (i >= shape.size()) break;
        std::size_t j = i;
        while (j < shape.size() && shape[j] >= '0' && shape[j] <= '9') ++j;
        if (j == i) break;
        dims.push_back(std::stoull(shape.substr(i, j - i)));
        i = j;
    }
    if (dims.empty()) {
        throw std::runtime_error(".npy shape parse failed: '" + shape + "'");
    }
    return dims;
}

}  // namespace

NpyArrayF64 load_npy_f64(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open .npy file: " + path);

    char magic[6];
    f.read(magic, 6);
    if (std::memcmp(magic, kMagic, 6) != 0) {
        throw std::runtime_error("not a .npy file (bad magic): " + path);
    }

    std::uint8_t major, minor;
    f.read(reinterpret_cast<char*>(&major), 1);
    f.read(reinterpret_cast<char*>(&minor), 1);

    std::uint32_t header_len;
    if (major == 1) {
        std::uint16_t hl;
        f.read(reinterpret_cast<char*>(&hl), 2);
        header_len = hl;
    } else {
        std::uint32_t hl;
        f.read(reinterpret_cast<char*>(&hl), 4);
        header_len = hl;
    }

    std::string header(header_len, '\0');
    f.read(header.data(), header_len);

    auto descr    = extract_value(header, "descr");
    auto fortran  = extract_value(header, "fortran_order");
    auto shape    = extract_value(header, "shape");

    if (descr != "<f8") {
        throw std::runtime_error(".npy dtype must be little-endian float64 ('<f8'), got: " + descr + " in " + path);
    }
    if (fortran.find("True") != std::string::npos) {
        throw std::runtime_error(".npy fortran_order=True not supported: " + path);
    }

    NpyArrayF64 out;
    out.shape = parse_shape(shape);

    std::size_t n = 1;
    for (auto d : out.shape) n *= d;
    out.data.resize(n);

    f.read(reinterpret_cast<char*>(out.data.data()),
           static_cast<std::streamsize>(n * sizeof(double)));
    if (!f) throw std::runtime_error(".npy data short read: " + path);
    return out;
}

std::vector<double> load_npy_f64_1d(const std::string& path) {
    auto arr = load_npy_f64(path);
    if (arr.shape.size() != 1) {
        throw std::runtime_error(".npy not 1-D as expected: " + path);
    }
    return std::move(arr.data);
}

std::vector<double> load_npy_f64_3d(const std::string& path,
                                    std::size_t& d0, std::size_t& d1, std::size_t& d2) {
    auto arr = load_npy_f64(path);
    if (arr.shape.size() != 3) {
        throw std::runtime_error(".npy not 3-D as expected: " + path);
    }
    d0 = arr.shape[0];
    d1 = arr.shape[1];
    d2 = arr.shape[2];
    return std::move(arr.data);
}

void save_npy_f64(const std::string& path,
                  const std::vector<double>& data,
                  const std::vector<std::size_t>& shape) {
    // Sanity: shape product must match data length.
    std::size_t n = 1;
    for (auto d : shape) n *= d;
    if (n != data.size()) {
        std::ostringstream os;
        os << "save_npy_f64(" << path << "): shape product " << n
           << " != data.size() " << data.size();
        throw std::runtime_error(os.str());
    }

    // Ensure parent dir exists. fs::path("foo.npy").parent_path() == ""
    // (relative file in cwd) — skip create_directories in that case.
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }

    // Build header dict. Shape: "(d0, d1, ...)"  (trailing comma if rank-1
    // to match NumPy's emission for 1-tuples).
    std::ostringstream sh;
    sh << "(";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i) sh << ", ";
        sh << shape[i];
    }
    if (shape.size() == 1) sh << ",";
    sh << ")";

    std::ostringstream dict_os;
    dict_os << "{'descr': '<f8', 'fortran_order': False, 'shape': "
            << sh.str() << ", }";
    std::string dict = dict_os.str();

    // NumPy v1 .npy: 10-byte preamble (6 magic + 1 major + 1 minor + 2 hlen),
    // then header dict padded with spaces so (preamble + dict + '\n') is a
    // multiple of 64. Total header length (dict + '\n') goes in hlen (uint16).
    constexpr std::size_t kPreamble = 10;
    constexpr std::size_t kAlign    = 64;
    std::size_t hdr_len_unpadded = dict.size() + 1;  // +1 for trailing '\n'
    std::size_t total            = kPreamble + hdr_len_unpadded;
    std::size_t pad = (kAlign - (total % kAlign)) % kAlign;
    std::string padded_dict = dict + std::string(pad, ' ') + "\n";
    const std::uint16_t header_len =
        static_cast<std::uint16_t>(padded_dict.size());

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot open .npy for write: " + path);
    f.write("\x93NUMPY", 6);
    const std::uint8_t major = 1, minor = 0;
    f.write(reinterpret_cast<const char*>(&major), 1);
    f.write(reinterpret_cast<const char*>(&minor), 1);
    f.write(reinterpret_cast<const char*>(&header_len), 2);
    f.write(padded_dict.data(),
            static_cast<std::streamsize>(padded_dict.size()));
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(double)));
    if (!f) throw std::runtime_error(".npy write failed: " + path);
}

}  // namespace obelisk::io

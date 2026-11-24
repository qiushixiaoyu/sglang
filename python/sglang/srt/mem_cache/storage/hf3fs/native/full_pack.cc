// Wire format for the SGLang H20 four-component FULL page.
#include <array>
#include <hf3fs_batch.h>
#include <openssl/sha.h>

namespace py = pybind11;
using hf3fs::python_batch::Buffers;
using hf3fs::python_batch::require;

class PackBatch {
  hf3fs::python_batch::Batch ring;
  bool read_mode;

public:
  PackBatch(const std::string &path, size_t size, size_t page_size, int depth,
            bool read, size_t payload)
      : ring(path, size, page_size, depth, read, 0, true), read_mode(read) {
    require(page_size == 421888 && payload == 0, "invalid FULL pack geometry");
  }
  void close() { ring.close(); }
  std::vector<int64_t> io(const std::vector<size_t> &offsets, Buffers &buffers,
                          const std::vector<std::string> &keys, bool digest) {
    constexpr std::array<size_t, 4> sizes{149760, 224640, 17408, 26112};
    constexpr size_t header = 256, total = 421888, used = 417920 + header;
    require(offsets.size() * 4 == buffers.views.size() &&
                keys.size() == offsets.size(),
            "invalid FULL batch");
    for (size_t i = 0; i < offsets.size(); ++i) {
      require(keys[i].size() == 32 &&
                  (offsets[i] % 1048576 == 0 || offsets[i] % 1048576 == total),
              "invalid FULL offset/key");
      for (size_t j = 0; j < 4; ++j) {
        const auto &v = buffers.views[i * 4 + j];
        require(size_t(v.size) * v.itemsize == sizes[j] &&
                    (!read_mode || !v.readonly),
                "invalid component buffer");
      }
    }
    auto encode = [&](size_t i, uint8_t *p) {
      std::memset(p, 0, header);
      std::memcpy(p, "SGFULL02", 8);
      p[8] = digest;
      std::memcpy(p + 16, keys[i].data(), 32);
      size_t pos = header;
      for (size_t j = 0; j < 4; ++j) {
        std::memcpy(p + pos, buffers.views[i * 4 + j].ptr, sizes[j]);
        if (digest)
          SHA256(reinterpret_cast<unsigned char *>(p + pos), sizes[j],
                 reinterpret_cast<unsigned char *>(p + 48 + j * 32));
        pos += sizes[j];
      }
      std::memset(p + used, 0, total - used);
    };
    auto decode = [&](size_t i, const uint8_t *p) -> int64_t {
      if (std::memcmp(p, "SGFULL02", 8) || (p[8] != 0 && p[8] != 1) ||
          std::memcmp(p + 16, keys[i].data(), 32)) {
        return -EBADMSG;
      }

      size_t pos = header;
      for (size_t j = 0; j < 4; ++j) {
        if (p[8]) {
          unsigned char hash[SHA256_DIGEST_LENGTH];
          SHA256(reinterpret_cast<const unsigned char *>(p + pos), sizes[j],
                 hash);
          if (std::memcmp(p + 48 + j * 32, hash, 32))
            return -EBADMSG;
        }
        std::memcpy(buffers.views[i * 4 + j].ptr, p + pos, sizes[j]);
        pos += sizes[j];
      }
      return digest && !p[8] ? total + 1 : total;
    };
    return ring.transfer(offsets, std::vector<size_t>(offsets.size(), total),
                         encode, decode);
  }
};
PYBIND11_MODULE(hf3fs_full_pack, m) {
  py::class_<Buffers>(m, "Buffers", py::module_local())
      .def(py::init<const py::list &>());
  py::class_<PackBatch>(m, "Batch", py::module_local())
      .def(py::init<const std::string &, size_t, size_t, int, bool, size_t>())
      .def("io", &PackBatch::io)
      .def("close", &PackBatch::close);
}

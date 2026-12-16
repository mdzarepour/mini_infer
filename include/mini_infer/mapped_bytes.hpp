#ifndef MINI_INFER_MAPPED_BYTES_HPP_
#define MINI_INFER_MAPPED_BYTES_HPP_

#include <sys/mman.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace mini_infer {

struct Unmap {
  size_t size = 0;

  void operator()(uint8_t *address) const noexcept { munmap(address, size); }
};

using MappedBytes = std::unique_ptr<uint8_t, Unmap>;

} // namespace mini_infer

#endif // MINI_INFER_MAPPED_BYTES_HPP_

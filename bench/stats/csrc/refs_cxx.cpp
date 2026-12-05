// The C++ standard library's reference (libc++ on macOS, libstdc++ on Linux): std::nth_element.
#include <algorithm>
#include <cstddef>
#include <cstdint>

extern "C" void r_cxx_nth_element(std::uint64_t *a, std::size_t n, std::size_t k) {
  std::nth_element(a, a + k, a + n);
}

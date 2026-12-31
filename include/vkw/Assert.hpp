#pragma once

#include <cstdio>
#include <cstdlib>

namespace vkw::detail {

[[noreturn]]
inline void AssertFailed(const char *condition, const char *file, int line) {
  std::fprintf(stderr, "[vkw][assert] %s:%d: %s\n", file, line, condition);
  std::fflush(stderr);
  std::abort();
}

}  // namespace vkw::detail

// Custom assertion for programmer invariants and preconditions that should
// never fail in correct usage (uninitialized handles, impossible internal
// states, invalid API arguments). Active in Debug builds only; compiled out
// to a no-op when NDEBUG is defined (Release). On failure it prints the
// condition to stderr and calls std::abort().
#ifdef NDEBUG
#define VKW_ASSERT(condition) static_cast<void>(0)
#else
#define VKW_ASSERT(condition) \
  ((condition) ? static_cast<void>(0) : ::vkw::detail::AssertFailed(#condition, __FILE__, __LINE__))
#endif

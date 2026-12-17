#include <ATen/ATen.h>
#include <limits>

namespace at::musa {
Tensor DeterministicBincount(
    const Tensor& input,
    const Tensor& weights,
    int64_t minlength) {
  TORCH_CHECK(minlength >= 0, "minlength should be >= 0");
  TORCH_CHECK(
      input.dim() == 1 && c10::isIntegralType(input.scalar_type(), false),
      "bincount only supports 1-d non-negative integral inputs.");
  const auto options = input.options().dtype(kLong);
  if (!input.numel()) {
    return at::zeros({minlength}, options);
  }
  if (weights.defined()) {
    TORCH_CHECK(weights.device() == input.device(), "weights and input must be on the same device");
    TORCH_CHECK(weights.sizes() == input.sizes(), "weights should be 1-d and have the same length as input");
    TORCH_CHECK(weights.scalar_type() == kFloat, "MUSA weighted bincount requires float32 weights");
  }

  // Stable sorting retains the input order within each weighted bin.
  auto [ids, order] = at::sort(input.to(kLong), true, 0, false);
  TORCH_CHECK(ids[0].item<int64_t>() >= 0, "bincount only supports 1-d non-negative integral inputs.");
  const auto last = ids[-1].item<int64_t>();
  constexpr auto limit = std::numeric_limits<int64_t>::max();
  TORCH_CHECK(last < limit - 1 && minlength < limit, "bin offsets overflow int64");
  const auto count = std::max(minlength, last + 1);
  const auto offsets = at::searchsorted(ids, at::arange(count + 1, options));
  if (!weights.defined()) {
    return offsets.slice(0, 1) - offsets.slice(0, 0, count);
  }
  return at::segment_reduce(weights.index_select(0, order), "sum", {}, {}, offsets);
}
} // namespace at::musa

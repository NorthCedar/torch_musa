#include <ATen/ATen.h>
#include <algorithm>
#include <limits>

#include "torch_musa/csrc/aten/mudnn/Scatter.h"
#include "torch_musa/csrc/aten/utils/MudnnUtils.h"
#include "torch_musa/csrc/core/MUSAGuard.h"

namespace at::musa {
namespace {
Tensor CountWithScatter(const Tensor& input, int64_t minlength) {
  const c10::musa::MUSAGuard guard(input.device());
  const auto ids = input.scalar_type() == kInt ? input.contiguous()
                                              : input.to(kLong).contiguous();
  const auto [lo, hi] = at::aminmax(ids);
  const auto first = lo.item<int64_t>();
  TORCH_CHECK(
      first >= 0,
      "bincount only supports 1-d non-negative integral inputs.");
  const auto last = hi.item<int64_t>();
  constexpr auto limit = std::numeric_limits<int64_t>::max();
  TORCH_CHECK(last < limit - 1 && minlength < limit, "bin offsets overflow int64");
  const auto count = std::max(minlength, last + 1);
  // muDNN's ND descriptors use signed int dimensions.
  if (count > std::numeric_limits<int>::max()) {
    return Tensor();
  }

  if (first == last) {
    auto out = at::zeros({count}, input.options().dtype(kLong));
    out.select(0, first).fill_(input.numel());
    return out;
  }

  // Each update is exactly one. No bin can exceed input.numel(), so the
  // order of integer atomic additions cannot change the result.
  const auto bins = ids.options().dtype(kInt);
  // Interleave partial histograms so adjacent threads updating a hot bin
  // target different addresses. Limit partial storage to the input size.
  const auto n = ids.numel();
  const auto width = last + 1;
  const auto parts = n >= 32768
      ? std::clamp<int64_t>(n / std::max<int64_t>(width, 256), 1, 1024)
      : 1;
  const auto rows = (n + parts - 1) / parts;
  const auto pad = rows * parts - n;
  auto out = at::zeros({parts == 1 ? count : width, parts}, bins);
  auto ones = at::ones({rows, parts}, bins);
  auto indices = ids;
  if (pad) {
    indices = at::constant_pad_nd(ids, {0, pad}, 0);
    ones.view({-1}).narrow(0, n, pad).zero_();
  }
  indices = indices.view({rows, parts});
  auto dst = CreateMUTensor(out);
  auto index = CreateMUTensor(indices);
  auto src = CreateMUTensor(ones);
  ::musa::dnn::Scatter op;
  SetScatter(op, ::musa::dnn::Scatter::Mode::ADD);
  CHECK_MUDNN_STATUS(
      op.Run(at::GetMudnnHandle(), dst, index, src, 0, InternalMemAlloc),
      "bincount ScatterAdd");
  if (parts == 1) {
    return out.squeeze(1).to(kLong);
  }
  // minlength affects the final result only, never the number of partial bins.
  auto result = out.sum(1, false, kLong);
  return count == width ? result : at::constant_pad_nd(result, {0, count - width}, 0);
}
} // namespace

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
  if (!weights.defined() && input.numel() <= std::numeric_limits<int>::max()) {
    auto result = CountWithScatter(input, minlength);
    if (result.defined()) {
      return result;
    }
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

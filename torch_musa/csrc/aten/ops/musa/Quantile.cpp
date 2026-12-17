#include <ATen/ATen.h>
#include <ATen/ops/nanquantile_native.h>
#include <ATen/ops/quantile_native.h>
#include <torch/library.h>

#include "torch_musa/csrc/aten/utils/MudnnUtils.h"
#include "torch_musa/csrc/core/MUSAGuard.h"

namespace {
using at::Tensor;
using Dim = std::optional<int64_t>;
using Mode = c10::string_view;

mudnnQuantileMode_t RankMode(Mode mode) {
  if (mode == "linear") return MUDNN_QUANTILE_LINEAR;
  if (mode == "midpoint") return MUDNN_QUANTILE_MIDPOINT;
  if (mode == "lower") return MUDNN_QUANTILE_LOWER;
  if (mode == "higher") return MUDNN_QUANTILE_HIGHER;
  if (mode == "nearest") return MUDNN_QUANTILE_NEAREST;
  TORCH_CHECK(false, "quantile() invalid interpolation mode: ", mode);
}

Tensor QuantileDouble(const Tensor& x, const Tensor& q, double scalar,
                      Dim dim, bool keep, Mode interp, bool ignore_nan) {
  const c10::musa::MUSAGuard guard(x.device());
  TORCH_CHECK(x.numel(), "quantile() input tensor must be non-empty");
  const auto mode = RankMode(interp);
  const auto axis = dim ? at::maybe_wrap_dim(*dim, x.dim()) : 0;
  auto input = !dim || !x.dim() ? x.flatten() : x.movedim(axis, -1);
  const auto n = input.size(-1);
  TORCH_CHECK(n <= (1 << 24), "quantile() input tensor is too large");
  const auto rows = x.numel() / n;
  const auto count = q.defined() ? q.numel() : 1;
  const bool vector = q.defined() && q.dim() == 1;
  auto sorted = std::get<0>(at::sort(input, -1, false)).contiguous().view({rows, n});
  auto low = at::empty({rows, count}, x.options().dtype(at::kLong));
  const bool interpolate =
      mode == MUDNN_QUANTILE_LINEAR || mode == MUDNN_QUANTILE_MIDPOINT;
  Tensor high, weight;
  if (interpolate) {
    high = at::empty_like(low);
    weight = at::empty({rows, count}, x.options());
  }
  TORCH_CHECK(
      mudnnQuantileRankDouble(
          at::GetMudnnHandle(), sorted.const_data_ptr<double>(), rows, n,
          q.defined() ? q.const_data_ptr<double>() : nullptr, scalar, count,
          vector ? q.stride(0) : 0, mode, ignore_nan, low.mutable_data_ptr<int64_t>(),
          interpolate ? high.mutable_data_ptr<int64_t>() : nullptr,
          interpolate ? weight.mutable_data_ptr<double>() : nullptr) ==
          MUDNN_STATUS_SUCCESS,
      "muDNN FP64 quantile rank failed");

  // Keep selection and interpolation visible to autograd for input gradients.
  auto result = sorted.gather(1, low);
  if (interpolate) result = at::lerp(result, sorted.gather(1, high), weight);
  at::DimVector shape;
  if (vector) shape.push_back(count);
  for (int64_t i = 0; i < x.dim(); ++i) {
    if (dim && i != axis)
      shape.push_back(x.size(i));
    else if (keep)
      shape.push_back(1);
  }
  return result.transpose(0, 1).reshape(shape);
}

template <bool IgnoreNan>
Tensor QuantileTensor(const Tensor& x, const Tensor& q, Dim dim, bool keep,
                      Mode mode) {
  // A device-only rank kernel does not record the derivative with respect to q.
  if (x.scalar_type() != at::kDouble || q.scalar_type() != at::kDouble ||
      x.device().type() != c10::DeviceType::PrivateUse1 || q.device() != x.device() || q.dim() > 1 ||
      (at::GradMode::is_enabled() && q.requires_grad()) || q._fw_grad(0).defined()) {
    return IgnoreNan ? at::native::nanquantile(x, q, dim, keep, mode)
                     : at::native::quantile(x, q, dim, keep, mode);
  }
  return QuantileDouble(x, q, 0, dim, keep, mode, IgnoreNan);
}

template <bool IgnoreNan>
Tensor QuantileScalar(const Tensor& x, double q, Dim dim, bool keep, Mode mode) {
  if (x.scalar_type() != at::kDouble || !(q >= 0 && q <= 1)) {
    return IgnoreNan ? at::native::nanquantile(x, q, dim, keep, mode)
                     : at::native::quantile(x, q, dim, keep, mode);
  }
  return QuantileDouble(x, {}, q, dim, keep, mode, IgnoreNan);
}

void RegisterQuantiles(torch::Library& m) {
  m.impl("quantile", TORCH_FN(QuantileTensor<false>));
  m.impl("quantile.scalar", TORCH_FN(QuantileScalar<false>));
  m.impl("nanquantile", TORCH_FN(QuantileTensor<true>));
  m.impl("nanquantile.scalar", TORCH_FN(QuantileScalar<true>));
}
}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  RegisterQuantiles(m);
}
TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) {
  RegisterQuantiles(m);
}

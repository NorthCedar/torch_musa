"""Native MUSA checks. Run against the installed libraries without image overrides."""
from contextlib import contextmanager

import pytest
import torch
import torch_musa  # noqa: F401
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention
from torch.utils.checkpoint import checkpoint


@contextmanager
def deterministic():
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.set_deterministic_debug_mode(previous)


def test_double_selection_and_ordering():
    x = torch.tensor([0., -0., -0.5, 1., 1. + 2**-40, float("nan")], dtype=torch.double)
    mask = torch.tensor([True, False, True, True, False, True])
    y = x.musa()
    out = torch.where(mask.musa(), y, -y)
    ref = torch.where(mask, x, -x)
    assert torch.equal(out.cpu().view(torch.long), ref.view(torch.long))
    for descending in (False, True):
        expected = torch.sort(x, stable=True, descending=descending)
        actual = torch.sort(y, stable=True, descending=descending)
        assert torch.equal(actual.indices.cpu(), expected.indices)
        assert torch.equal(actual.values.cpu().view(torch.long), expected.values.view(torch.long))
    for op in (torch.round, torch.floor):
        assert torch.equal(op(y[:-1]).cpu().view(torch.long), op(x[:-1]).view(torch.long))
    assert torch.equal(y[:-1].clamp(-0.1, 1. + 2**-41).cpu(), x[:-1].clamp(-0.1, 1. + 2**-41))


@pytest.mark.parametrize("op", [torch.quantile, torch.nanquantile])
def test_double_quantile(op):
    def run(device):
        x = torch.tensor([1., 1. + 2**-40, 3., 2.], dtype=torch.double,
                         device=device, requires_grad=True)
        out = op(x, 0.25)
        return out.cpu(), torch.autograd.grad(out, x)[0].cpu()

    torch.testing.assert_close(run("musa"), run("cpu"), rtol=0, atol=0)


def test_math_mask_width_and_replay():
    with sdpa_kernel(SDPBackend.MATH):
        q = torch.randn(1, 2, 7, 64, device="musa", requires_grad=True)
        v = torch.randn(1, 2, 7, 32, device="musa", requires_grad=True)
        mask = torch.ones(7, 7, device="musa", dtype=torch.bool)
        mask[0] = False

        def run():
            out = scaled_dot_product_attention(q, q, v, attn_mask=mask, dropout_p=0.25)
            return out, *torch.autograd.grad(out.sum(), (q, v))

        start = torch.musa.get_rng_state().clone()
        first = run()
        assert not torch.equal(start, torch.musa.get_rng_state())
        assert not first[0][:, :, 0].count_nonzero()
        torch.musa.set_rng_state(start)
        for a, b in zip(first, run()):
            assert torch.isfinite(a).all() and torch.equal(a, b)


@pytest.mark.parametrize("warmup", [torch.no_grad, torch.inference_mode])
def test_checkpoint_after_autocast_warmup(warmup):
    layer = torch.nn.Linear(16, 16).musa()
    x = torch.randn(4, 16, device="musa", requires_grad=True)
    with torch.autocast("musa", dtype=torch.bfloat16):
        with warmup():
            layer(x)
        y = checkpoint(layer, x, use_reentrant=False)
    grads = torch.autograd.grad(y.sum(), (x, layer.weight, layer.bias))
    assert all(torch.isfinite(g).all() for g in grads)


def test_strict_deterministic_reductions():
    with deterministic():
        ids = torch.arange(137, device="musa") % 11
        weights = torch.randn(137, device="musa")
        ref = torch.bincount(ids.cpu())
        assert torch.equal(torch.bincount(ids).cpu(), ref)
        counts = torch.bincount(ids, weights)
        torch.testing.assert_close(counts.cpu(), torch.bincount(ids.cpu(), weights.cpu()))
        base = torch.zeros(11, device="musa")
        expected = base.index_add(0, ids, weights)
        torch.testing.assert_close(expected, counts)
        for _ in range(8):
            assert torch.equal(torch.bincount(ids, weights), counts)
            assert torch.equal(base.index_add(0, ids, weights), expected)


def test_fp64_scalar_clip():
    delta = 2.0**-40
    inf = float("inf")
    nan = float("nan")
    data = torch.tensor(
        [-inf, -1.0, -0.0, 0.0, 1.0, 1.0 + 2 * delta, inf, nan],
        dtype=torch.double,
    ).repeat(3, 1).t()

    def compare(got, ref):
        got = got.cpu()
        torch.testing.assert_close(got, ref, rtol=0, atol=0, equal_nan=True)
        valid = ~ref.isnan()
        assert torch.equal(got[valid].view(torch.long), ref[valid].view(torch.long))

    for lo, hi in [
        (-0.0, 1.0 + delta), (1.0 + delta, None), (None, -0.0),
        (2.0, -1.0), (nan, 1.0), (0.0, nan),
    ]:
        x = data.musa()
        ref = data.clamp(lo, hi)
        compare(x.clamp(lo, hi), ref)
        out = torch.empty_like(x)
        torch.clamp(x, lo, hi, out=out)
        compare(out, ref)
        compare(x.clamp_(lo, hi), ref)

    x = data.musa()
    compare(x.clamp_min(-0.0), data.clamp_min(-0.0))
    compare(x.clamp_max(1.0 + delta), data.clamp_max(1.0 + delta))
    shape = (1,) * 15 + data.shape
    compare(x.view(shape).clamp(-1., 1.), data.view(shape).clamp(-1., 1.))


@pytest.mark.parametrize("s", [31, 257, 512, 1024, 1025, 2048, 4096, 4097])
@pytest.mark.parametrize("dropout", [0., 0.25])
def test_dense_math_broadcast_gradient(s, dropout):
    # Include the last supported key length and the composite fallback.
    q, k, v, bias, grad = [
        torch.randn(shape)
        for shape in ((2, 2, 7, 33), (2, 2, s, 33), (2, 2, s, 19),
                      (1, 1, 7, s), (2, 2, 7, 19))
    ]
    bias[..., 0, :] = -torch.inf
    xs = [x.musa().requires_grad_() for x in (q, k, v, bias)]
    start = torch.musa.get_rng_state().clone()
    with sdpa_kernel(SDPBackend.MATH):
        y = scaled_dot_product_attention(*xs[:3], attn_mask=xs[3],
                                         dropout_p=dropout, scale=0.17)
        got = (y, *torch.autograd.grad(y, xs, grad.musa()))
    end = torch.musa.get_rng_state().clone()
    torch.musa.set_rng_state(start)
    keep = torch.nn.functional.dropout(
        torch.ones(4, 7, s, device="musa"), dropout, True
    ).cpu().view(2, 2, 7, s)
    assert torch.equal(end, torch.musa.get_rng_state())
    for x in (q, k, v, bias):
        x.requires_grad_()
    logits = (q @ k.transpose(-1, -2)) * 0.17 + bias
    empty = logits.isneginf().all(-1, keepdim=True)
    prob = logits.masked_fill(empty, 0).softmax(-1).masked_fill(empty, 0)
    ref = (prob * keep) @ v
    expected = (ref, *torch.autograd.grad(ref, (q, k, v, bias), grad))
    for actual, target in zip(got, expected):
        torch.testing.assert_close(actual.cpu(), target, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("p", [0.1, 0.25, 1.0])
def test_dense_dropout_replay_bytes(p):
    q = torch.randn(1, 3, 7, 64, device="musa", dtype=torch.bfloat16)
    k = torch.randn(1, 3, 37, 64, device="musa", dtype=torch.bfloat16)
    v = k[..., :32]
    state = torch.musa.get_rng_state().clone()
    _, _, replay = torch.ops.aten._scaled_dot_product_attention_math_musa(
        q, k, v, None, p, False
    )
    end = torch.musa.get_rng_state().clone()
    torch.musa.set_rng_state(state)
    ref = torch.nn.functional.dropout(torch.ones(3, 7, 37, device="musa"), p)
    assert torch.equal(end, torch.musa.get_rng_state())
    assert replay.dtype == torch.uint8 and replay.numel() == ref.numel() + 4
    assert torch.equal(replay[4:].cpu().bool(), ref.cpu().flatten().bool())
    scale = replay[:4].cpu().view(torch.float32).item()
    assert scale == pytest.approx(0. if p == 1 else 1. / (1 - p))


def test_dense_tiled_recompute_tail():
    # Four heads fit the tile. The fifth exercises partial tiles and mask offsets.
    q, k, v, grad = [
        torch.randn(1, 5, 2048, d, device="musa", dtype=torch.bfloat16)
        for d in (64, 64, 32, 32)
    ]
    mask = torch.randn(1, 5, 1, 2048, device="musa")
    xs = [x.requires_grad_() for x in (q, k, v, mask)]
    start = torch.musa.get_rng_state().clone()
    ref, _ = torch.ops.aten._scaled_dot_product_attention_math(*xs, 0.25, False)
    expected = (ref, *torch.autograd.grad(ref, xs, grad))
    end = torch.musa.get_rng_state().clone()
    torch.musa.set_rng_state(start)
    y, saved, _ = torch.ops.aten._scaled_dot_product_attention_math_musa(
        *xs, 0.25, False
    )
    assert saved.numel() == 0
    got = (y, *torch.autograd.grad(y, xs, grad))
    assert torch.equal(end, torch.musa.get_rng_state())
    for actual, target in zip(got, expected):
        torch.testing.assert_close(actual.float().cpu(), target.float().cpu(),
                                   atol=0.02, rtol=0.025)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64])
def test_strict_integer_bincount(dtype):
    with deterministic():
        for n, bins, minimum in [
            (0, 1, 5),
            (137, 11, 0),
            (32769, 7, 65536),
            (65536, 1, 8),
            (65536, 127, 256),
        ]:
            data = torch.randint(bins, (2 * n,), dtype=dtype)
            ids = data.musa()[::2]
            ref = torch.bincount(data[::2], minlength=minimum)
            for _ in range(3):
                out = torch.bincount(ids, minlength=minimum)
                assert out.dtype == torch.long and out.device == ids.device
                assert torch.equal(out.cpu(), ref)


def test_strict_integer_bincount_invalid():
    with deterministic():
        for ids, minimum in [([1, -1], 0), ([1], -1), ([2**63 - 1], 0)]:
            with pytest.raises(RuntimeError):
                torch.bincount(torch.tensor(ids, device="musa"), minlength=minimum)


@pytest.mark.parametrize("d,e", [(64, 32), (64, 80), (128, 256)])
@pytest.mark.parametrize("strided", [False, True])
def test_bf16_math_value_width(d, e, strided):
    def sample(length, width):
        x = torch.randn(2, 3, length, width, dtype=torch.bfloat16)
        return x.transpose(1, 2).contiguous().transpose(1, 2) if strided else x

    q, k, v, grad = sample(17, d), sample(35, d), sample(35, e), sample(17, e)
    xs = [x.musa().requires_grad_() for x in (q, k, v)]
    with sdpa_kernel(SDPBackend.MATH):
        y = scaled_dot_product_attention(*xs)
        got = (y, *torch.autograd.grad(y, xs, grad.musa()))
    a, b, c = [x.float().requires_grad_() for x in (q, k, v)]
    ref = ((a @ b.transpose(-1, -2)) * (d ** -0.5)).softmax(-1) @ c
    expected = (ref, *torch.autograd.grad(ref, (a, b, c), grad.float()))
    for actual, target in zip(got, expected):
        assert actual.dtype == torch.bfloat16
        torch.testing.assert_close(actual.float().cpu(), target, atol=0.02, rtol=0.025)
    with torch.no_grad():
        _, saved, _ = torch.ops.aten._scaled_dot_product_attention_math_musa(
            *xs, None, 0.0, False
        )
        assert saved.dtype == torch.bfloat16
        assert saved.shape == (2, 3, 17, 35)


@pytest.mark.parametrize("op", [torch.quantile, torch.nanquantile])
@pytest.mark.parametrize("mode", ["linear", "midpoint", "lower", "higher", "nearest"])
def test_double_quantile_ranks(op, mode):
    nan = float("nan")
    rows = torch.tensor(
        [[3., 1., 4., 2.], [nan, 1., 2., nan], [nan] * 4],
        dtype=torch.double,
    )

    def run(device):
        x = rows.to(device).T.requires_grad_()
        q = torch.tensor([0., 0., 0.5, 0., 1.], dtype=x.dtype, device=device)[::2]
        y = op(x, q, dim=0, keepdim=True, interpolation=mode)
        dy = torch.arange(y.numel(), dtype=x.dtype).reshape_as(y).to(device)
        return y.cpu(), torch.autograd.grad(y, x, dy)[0].cpu()

    torch.testing.assert_close(run("musa"), run("cpu"), equal_nan=True, rtol=0, atol=0)


@pytest.mark.parametrize("n", [1, 17, 256, 2048, 2049])
@pytest.mark.parametrize("descending", [True, False])
def test_double_quantile_sort_order(n, descending):
    # Ties must map gradients to the same input positions on both sort paths.
    x = (torch.arange(n * 2).reshape(n, 2) % 7).double()
    x[::9, 0] = float("nan")
    x[::11, 1] = -0.
    y, idx = torch.sort(x.musa(), dim=0, descending=descending)
    ref, order = torch.sort(x, stable=True, dim=0, descending=descending)
    assert torch.equal(idx.cpu(), order)
    assert torch.equal(y.cpu().view(torch.long), ref.view(torch.long))


@pytest.mark.parametrize("width", [1, 31, 32, 33, 64, 129])
def test_segmented_add_runs(width):
    torch.manual_seed(73)
    idx = torch.repeat_interleave(torch.arange(6), torch.tensor([1, 16, 17, 7, 257, 8]))
    idx = idx[torch.randperm(idx.numel())]
    idx[::2] -= 6
    x = torch.randn(idx.numel(), width)
    a = torch.randn(6, width)
    ref = a.double().index_add(0, idx % 6, x.double()).float()
    dst, keys, values = a.musa(), idx.musa(), x.musa()
    with deterministic():
        results = [dst.index_put((keys,), values, accumulate=True).cpu() for _ in range(5)]
    assert all(torch.equal(y, results[0]) for y in results)
    torch.testing.assert_close(results[0], ref, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("p", [0.125, 0.25, 0.6])
def test_dense_packed_dropout(p):
    torch.manual_seed(123)
    xs = [torch.randn(1, 2, n, 64, dtype=torch.bfloat16) for n in (128, 1024, 1024)]
    grad = torch.randn_like(xs[0])
    inputs = [x.musa().requires_grad_() for x in xs]
    start = torch.musa.get_rng_state().clone()
    with sdpa_kernel(SDPBackend.MATH):
        y = scaled_dot_product_attention(*inputs, dropout_p=p)
        got = (y, *torch.autograd.grad(y, inputs, grad.musa()))
    end = torch.musa.get_rng_state().clone()
    torch.musa.set_rng_state(start)
    keep = torch.nn.functional.dropout(torch.ones(2, 128, 1024, device="musa"), p)
    assert torch.equal(end, torch.musa.get_rng_state())
    q, k, v = [x.float().requires_grad_() for x in xs]
    ref = (((q @ k.transpose(-1, -2)) / 8).softmax(-1) * keep.cpu()) @ v
    expected = (ref, *torch.autograd.grad(ref, (q, k, v), grad.float()))
    for actual, target in zip(got, expected):
        torch.testing.assert_close(actual.float().cpu(), target, atol=.002, rtol=.025)

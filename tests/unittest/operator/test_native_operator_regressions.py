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

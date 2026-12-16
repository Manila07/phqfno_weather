"""Phase 6 tests: hybrid FNO shapes, gradient flow into the Qiskit circuit, checkpoints. Limits: docs/phase6_pass_limits.md"""
import pytest
import torch

pytest.importorskip("qiskit_aer")
from swe import hybrid, train

CFG = {"width": 8, "modes": 6, "layers": 2, "head_width": 16}
SCALE = (0.05, 0.05, 0.05)


def state(b=3, n=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.tensor([1.0, 0, 0]).view(1, 3, 1, 1) + 0.05 * torch.randn(b, 3, n, n, generator=g)


def model(kind, seed=0, double=False):
    torch.manual_seed(seed)
    m = hybrid.make_model(kind, CFG, SCALE)
    if double:
        m = m.double()
        for p in m.parameters():
            if p.is_complex():  # Module.double() leaves complex64 weights alone
                p.data = p.data.to(torch.complex128)
    return m


@pytest.mark.parametrize("kind", hybrid.KINDS)
@pytest.mark.parametrize("n", [32, 64])
def test_shapes(kind, n):
    m = model(kind)
    assert m(state(2, n)).shape == (2, 3, n, n)
    assert m.rollout(state(2, n), 2).shape == (2, 2, 3, n, n)


@pytest.mark.parametrize("kind", ["quantum", "matched"])
def test_shift_equivariance(kind):
    m = model(kind)
    x = state(2, 32)
    a = m(torch.roll(x, (5, 7), dims=(-2, -1)))
    b = torch.roll(m(x), (5, 7), dims=(-2, -1))
    assert torch.allclose(a, b, atol=1e-5)


def test_core_sizes():
    sizes = {k: hybrid.core_parameters(model(k)) for k in hybrid.KINDS}
    print("core parameter counts:", sizes)
    assert sizes == {"fno": 0, "mlp": 76, "quantum": 16, "quantum_noent": 16, "matched": 16}


def test_same_start_for_every_model():
    ref = model("fno").state_dict()
    for kind in hybrid.KINDS[1:]:
        sd = model(kind).state_dict()
        assert all(torch.equal(ref[k], sd[k]) for k in ref)  # backbone identical
    shared = {k: model("mlp").state_dict()[k] for k in ("summary.weight", "angle_scale", "up.weight")}
    for kind in hybrid.KINDS[2:]:
        assert all(torch.equal(v, model(kind).state_dict()[k]) for k, v in shared.items())
    q, qn = model("quantum"), model("quantum_noent")
    assert torch.equal(q.core.theta, qn.core.theta)


def test_gradients_reach_circuit_backbone_and_interface():
    m = model("quantum")
    x, y = state(4, 32, 0), state(4, 32, 1)
    train.loss_fn(m, x, y).backward()
    for name in ("core.theta", "summary.weight", "angle_scale", "up.weight", "lift.weight", "spectral.0.w_pos"):
        g = dict(m.named_parameters())[name].grad
        print(f"{name}: gradient norm {g.abs().sum():.2e}")
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    assert m.core.executor.circuits_run == 4 * 49


def test_end_to_end_gradient_matches_finite_difference():
    m = model("quantum", double=True)
    x, y = state(2, 32, 0).double(), state(2, 32, 1).double()
    loss = train.loss_fn(m, x, y)
    loss.backward()
    auto = m.core.theta.grad.clone()
    eps, numeric = 1e-5, torch.zeros(16, dtype=torch.float64)
    for i in range(16):
        with torch.no_grad():
            m.core.theta[i] += eps
            hi = train.loss_fn(m, x, y).item()
            m.core.theta[i] -= 2 * eps
            lo = train.loss_fn(m, x, y).item()
            m.core.theta[i] += eps
        numeric[i] = (hi - lo) / (2 * eps)
    rel = (auto - numeric).abs().max() / numeric.abs().max()
    print(f"end-to-end circuit-weight gradient, relative difference {rel:.1e}")
    assert rel < 1e-4


def test_quantum_branch_changes_the_prediction():
    m = model("quantum")
    x = state(2, 32)
    before = m(x).detach()
    with torch.no_grad():
        m.core.theta += 1.0
    assert (m(x) - before).abs().max() > 1e-6


def test_evaluation_uses_one_circuit_per_sample():
    m = model("quantum")
    with torch.no_grad():
        m(state(5, 32))
    assert m.core.executor.circuits_run == 5


@pytest.mark.parametrize("kind", ["quantum", "mlp"])
def test_checkpoint_round_trip(tmp_path, kind):
    m = model(kind).eval()
    train.save_checkpoint(tmp_path / "m.pt", m, CFG, SCALE, {"seed": 0})
    again, ck = train.load_checkpoint(tmp_path / "m.pt")
    x = state()
    with torch.no_grad():
        assert torch.equal(m(x), again(x))
    assert ck["kind"] == kind


def test_phase4_checkpoint_still_loads():
    from pathlib import Path
    p = Path("results_swe/phase4/fno_seed0.pt")
    if p.exists():
        m, ck = train.load_checkpoint(p)
        assert m.__class__.__name__ == "FNO2d"

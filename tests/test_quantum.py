"""Phase 5 tests of the Qiskit circuit. Limits: docs/phase5_pass_limits.md"""
import time

import numpy as np
import pytest
import torch

pytest.importorskip("qiskit_aer")
from qiskit.quantum_info import Statevector

from swe import quantum as Q


@pytest.fixture(scope="module")
def point():
    rng = np.random.default_rng(0)
    return rng.uniform(-np.pi, np.pi, (6, 4)), rng.uniform(-np.pi, np.pi, Q.N_WEIGHTS)


def test_circuit_structure():
    for entangle, cx in ((True, 8), (False, 0)):
        qc, params = Q.build_circuit(entangle)
        ops = qc.count_ops()
        print(f"entangle={entangle}: depth {qc.depth()}, gates {dict(ops)}")
        assert qc.num_qubits == 4 and len(params) == 24 and qc.num_parameters == 24
        assert ops.get("cx", 0) == cx and ops["ry"] == 16 and ops["rz"] == 8
    assert len(Q.DATA_SLOTS) == 8 and Q.N_WEIGHTS == 16


def test_runs_on_aer_statevector(point):
    ex = Q.CircuitExecutor()
    out = ex.values(*point)
    print("backend:", ex.backend.name, "| metadata method:", ex.last_metadata.get("method"),
          "| circuits run:", ex.circuits_run)
    assert ex.backend.name == "aer_simulator_statevector"
    assert ex.last_metadata["method"] == "statevector" and ex.circuits_run == 6
    assert out.shape == (6, 4) and np.abs(out).max() <= 1 + 1e-12


def test_matches_qiskit_statevector(point):
    x, w = point
    ex = Q.CircuitExecutor()
    got = ex.values(x, w)
    qc, params = Q.build_circuit(True)
    a = ex._slots(x, w)
    want = np.array([[Statevector(qc.assign_parameters(dict(zip(params, row)))).expectation_value(o).real
                      for o in Q.OBSERVABLES] for row in a])
    print(f"Aer vs Statevector: max difference {np.abs(got - want).max():.1e}")
    assert np.abs(got - want).max() < 1e-9


@pytest.mark.parametrize("entangle", [True, False])
def test_gradients_match_finite_differences(point, entangle):
    x, w = point
    ex = Q.CircuitExecutor(entangle)
    _, jx, jw = ex.values_and_jacobians(x, w)
    e = 1e-5
    fd_w = np.stack([(ex.values(x, w + e * u) - ex.values(x, w - e * u)) / (2 * e) for u in np.eye(16)], -1)
    fd_x = np.stack([(ex.values(x + e * u, w) - ex.values(x - e * u, w)) / (2 * e) for u in np.eye(4)], -1)
    print(f"entangle={entangle}: weight gradient error {np.abs(fd_w - jw).max():.1e}, "
          f"input gradient error {np.abs(fd_x - jx).max():.1e}")
    assert np.abs(fd_w - jw).max() < 1e-6 and np.abs(fd_x - jx).max() < 1e-6


def test_matches_qiskit_machine_learning_torchconnector(point):
    pytest.importorskip("qiskit_machine_learning")
    from qiskit.circuit import ParameterVector, QuantumCircuit
    from qiskit_machine_learning.connectors import TorchConnector
    from qiskit_machine_learning.neural_networks import EstimatorQNN
    x, w = point
    xp, wp = ParameterVector("x", 4), ParameterVector("w", 16)
    qc, k = QuantumCircuit(4), 0
    for _ in range(Q.N_LAYERS):  # same gate sequence, but shared parameters as Qiskit ML expects
        for q in range(4):
            qc.ry(xp[q], q)
        for q in range(4):
            qc.rz(wp[k], q)
            qc.ry(wp[k + 1], q)
            k += 2
        for q in range(4):
            qc.cx(q, (q + 1) % 4)
    ref = TorchConnector(EstimatorQNN(circuit=qc, observables=Q.OBSERVABLES, input_params=list(xp),
                                      weight_params=list(wp), input_gradients=True),
                         initial_weights=w)
    ours = Q.QiskitFeatureCircuit()
    with torch.no_grad():
        ours.theta.copy_(torch.tensor(w))
    results = []
    for model in (ref, ours):
        xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        y = model(xt)
        (y * torch.arange(1.0, 5.0)).sum().backward()
        gw = (model.weight if model is ref else model.theta).grad
        results.append((y.detach(), xt.grad, gw))
    diffs = [float((a - b).abs().max()) for a, b in zip(*results)]
    print(f"vs TorchConnector: value {diffs[0]:.1e}, input grad {diffs[1]:.1e}, weight grad {diffs[2]:.1e}")
    assert max(diffs) < 1e-6


def test_every_weight_gets_gradient(point):
    x, w = point
    _, _, jw = Q.CircuitExecutor().values_and_jacobians(x, w)
    per_weight = np.abs(jw).max(axis=(0, 1))
    print("smallest per-weight gradient magnitude:", f"{per_weight.min():.2e}")
    assert (per_weight > 1e-6).all()


def test_weights_update_and_loss_falls():
    torch.manual_seed(0)
    layer = Q.QiskitFeatureCircuit()
    before = layer.theta.detach().clone()
    x = torch.rand(8, 4) * 2 - 1
    target = torch.tensor([[0.5, -0.2, 0.1, 0.3]]).expand(8, 4)
    opt = torch.optim.Adam(layer.parameters(), lr=0.1)
    losses = []
    for _ in range(25):
        opt.zero_grad()
        loss = ((layer(x) - target) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    print(f"toy loss {losses[0]:.4f} -> {losses[-1]:.4f}; weights moved by {(layer.theta - before).abs().max():.2f}")
    assert not torch.equal(before, layer.theta.detach()) and losses[-1] < 0.5 * losses[0]


def test_reproducible():
    torch.manual_seed(5)
    a = Q.QiskitFeatureCircuit()
    torch.manual_seed(5)
    b = Q.QiskitFeatureCircuit()
    assert torch.equal(a.theta, b.theta)
    x = torch.rand(10, 4) * 3
    assert torch.equal(a(x), a(x)) and torch.equal(a(x), b(x))


def test_entanglement_ablation_changes_dependence():
    rng = np.random.default_rng(1)
    x, w = rng.uniform(-2, 2, (1, 4)), rng.uniform(-2, 2, 16)
    x2 = x.copy()
    x2[0, 3] += 0.7  # change only input 3
    for entangle, expect_dependence in ((False, False), (True, True)):
        ex = Q.CircuitExecutor(entangle)
        change = np.abs(ex.values(x2, w) - ex.values(x, w))[0, :3].max()  # outputs 0-2
        print(f"entangle={entangle}: outputs 0-2 change by {change:.1e} when only input 3 changes")
        assert (change > 1e-3) == expect_dependence
        if not expect_dependence:
            assert change < 1e-12


def test_speed_in_training_loop():
    layer = Q.QiskitFeatureCircuit()
    x = (torch.rand(20, 4) * 2 - 1).requires_grad_()
    layer(x).sum().backward()  # warm-up
    layer.executor.reset_counters()
    t = time.perf_counter()
    for _ in range(5):
        layer(x).sum().backward()
    per = (time.perf_counter() - t) / 5
    print(f"forward+backward, batch of 20: {per:.2f} s; circuits per call: {layer.executor.circuits_run // 5}")
    assert per < 2.0


def test_no_grad_mode_runs_only_one_circuit_per_sample():
    layer = Q.QiskitFeatureCircuit()
    x = torch.rand(7, 4, requires_grad=True)
    with torch.no_grad():
        layer(x)
    assert layer.executor.circuits_run == 7  # no shifted circuits when no gradient is needed

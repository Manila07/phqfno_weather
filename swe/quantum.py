"""The Qiskit quantum feature circuit and its PyTorch interface.

Circuit (4 qubits, all start in |0>), repeated for 2 layers:
    RY(x_q)              data encoding; the same 4 inputs are uploaded again in every layer
    RZ(a_q) then RY(b_q) trainable rotations on every qubit (8 weights per layer, 16 in total)
    CNOT(q, q+1 mod 4)   ring of entangling gates (omitted in the "no entanglement" ablation)
Readout: expectation values <Z_0>, <Z_1>, <Z_2>, <Z_3>, each between -1 and 1.

Every gate angle is a separate Qiskit Parameter ("slot"), so the parameter-shift rule can be applied
gate by gate:  dE/dtheta = [E(theta + pi/2) - E(theta - pi/2)] / 2.
Because the inputs enter the circuit twice, the input gradient is the sum over both uses.
All shifted circuits of a batch are sent to AerSimulator in one call.
"""
import time

import numpy as np
import torch
import torch.nn as nn
from qiskit.circuit import ParameterVector, QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator

N_QUBITS, N_LAYERS = 4, 2
SLOTS_PER_LAYER = 12  # 4 data angles + 8 trainable angles
N_SLOTS = N_LAYERS * SLOTS_PER_LAYER
DATA_SLOTS = [l * SLOTS_PER_LAYER + q for l in range(N_LAYERS) for q in range(N_QUBITS)]
WEIGHT_SLOTS = [s for s in range(N_SLOTS) if s not in DATA_SLOTS]
N_WEIGHTS = len(WEIGHT_SLOTS)  # 16
N_FEATURES = N_QUBITS
OBSERVABLES = [SparsePauliOp.from_sparse_list([("Z", [q], 1.0)], num_qubits=N_QUBITS) for q in range(N_QUBITS)]


def build_circuit(entangle=True, with_readout=False):
    """Qiskit circuit with one free Parameter per gate. Returns (circuit, parameters)."""
    p = ParameterVector("t", N_SLOTS)
    qc = QuantumCircuit(N_QUBITS, name="feature_circuit" if entangle else "feature_circuit_no_cnot")
    k = 0
    for _ in range(N_LAYERS):
        for q in range(N_QUBITS):
            qc.ry(p[k], q)
            k += 1
        qc.barrier()
        for q in range(N_QUBITS):
            qc.rz(p[k], q)
            qc.ry(p[k + 1], q)
            k += 2
        if entangle:
            for q in range(N_QUBITS):
                qc.cx(q, (q + 1) % N_QUBITS)
        qc.barrier()
    if with_readout:  # Aer instructions that return exact expectation values
        for q, obs in enumerate(OBSERVABLES):
            qc.save_expectation_value(obs, list(range(N_QUBITS)), label=f"z{q}")
    return qc, list(p)


class CircuitExecutor:
    """Runs the circuit on AerSimulator and keeps a count of the work done."""

    def __init__(self, entangle=True, threads=1):
        self.entangle = entangle
        self.circuit, self.params = build_circuit(entangle, with_readout=True)
        self.backend = AerSimulator(method="statevector", precision="double",
                                    max_parallel_threads=threads, max_parallel_experiments=1)
        self.circuits_run = self.calls = 0
        self.seconds = 0.0
        self.last_metadata = {}

    def settings(self):
        return {"backend": self.backend.name, "method": "statevector", "precision": "double",
                "shots": "none (exact expectation values via save_expectation_value)",
                "max_parallel_threads": self.backend.options.max_parallel_threads,
                "gradient": "parameter-shift, all shifted circuits in one batched Aer call"}

    def reset_counters(self):
        self.circuits_run = self.calls = 0
        self.seconds = 0.0

    def _run(self, angles):
        """angles: (N, 24) -> expectation values (N, 4)."""
        start = time.perf_counter()
        binds = {self.params[i]: angles[:, i].tolist() for i in range(N_SLOTS)}
        res = self.backend.run(self.circuit, parameter_binds=[binds], shots=1).result()
        if not res.success:
            raise RuntimeError("Aer simulation failed")
        self.last_metadata = res.results[0].metadata
        out = np.array([[res.data(j)[f"z{q}"] for q in range(N_QUBITS)] for j in range(len(angles))])
        self.circuits_run += len(angles)
        self.calls += 1
        self.seconds += time.perf_counter() - start
        return out

    @staticmethod
    def _slots(x, w):
        a = np.zeros((len(x), N_SLOTS))
        a[:, DATA_SLOTS] = np.tile(x, (1, N_LAYERS))
        a[:, WEIGHT_SLOTS] = w
        return a

    def values(self, x, w):
        return self._run(self._slots(x, w))

    def values_and_jacobians(self, x, w):
        """Returns values (B,4), d values / d x (B,4,4), d values / d w (B,4,16)."""
        a = self._slots(x, w)
        b = len(a)
        eye = np.eye(N_SLOTS) * (np.pi / 2)
        shifted = np.concatenate([a] + [a + s * eye[i] for i in range(N_SLOTS) for s in (1, -1)])
        r = self._run(shifted).reshape(1 + 2 * N_SLOTS, b, N_QUBITS)
        d = (r[1::2] - r[2::2]) / 2  # (24, B, 4)
        jx = d[DATA_SLOTS[:N_QUBITS]] + d[DATA_SLOTS[N_QUBITS:]]
        return r[0], jx.transpose(1, 2, 0), d[WEIGHT_SLOTS].transpose(1, 2, 0)


class _QiskitFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, executor, want_grad):
        xn, wn = x.detach().double().cpu().numpy(), w.detach().double().cpu().numpy()
        if want_grad and (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            v, jx, jw = executor.values_and_jacobians(xn, wn)
            ctx.save_for_backward(torch.from_numpy(jx), torch.from_numpy(jw))
        else:
            v = executor.values(xn, wn)
        return torch.from_numpy(v).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        jx, jw = ctx.saved_tensors
        g = grad.double()
        return (torch.einsum("bo,boi->bi", g, jx).to(grad.dtype),
                torch.einsum("bo,boj->j", g, jw).to(grad.dtype), None, None)


class QiskitFeatureCircuit(nn.Module):
    """(batch, 4) angles -> (batch, 4) expectation values of a Qiskit circuit run on Aer."""

    def __init__(self, entangle=True, threads=1):
        super().__init__()
        self.executor = CircuitExecutor(entangle, threads)
        self.theta = nn.Parameter(0.5 * torch.randn(N_WEIGHTS))

    def forward(self, angles):
        return _QiskitFunction.apply(angles, self.theta, self.executor, torch.is_grad_enabled())

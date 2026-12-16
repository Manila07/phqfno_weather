"""Noisy and finite-shot execution of the Phase 5 circuit (inference only).

NoisyExecutor replaces CircuitExecutor._run.  Two modes:
  shots=None : exact expectation values with gate noise (density-matrix method, save_expectation_value)
  shots=int  : measure all qubits `shots` times (with gate noise if p > 0) and estimate <Z_q> from the counts
Depolarising noise: error p on every single-qubit gate (RY, RZ), 10 p on every CNOT.
"""
import time

import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from . import quantum


def make_noise_model(p):
    nm = NoiseModel()
    if p > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p, 1), ["ry", "rz"])
        nm.add_all_qubit_quantum_error(depolarizing_error(min(10 * p, 0.75), 2), ["cx"])
    return nm


class NoisyExecutor(quantum.CircuitExecutor):
    def __init__(self, entangle=True, p=0.0, shots=None, seed=0):
        super().__init__(entangle, threads=1)
        self.p, self.shots = p, shots
        self.noise_model = make_noise_model(p)
        self.rng_seed = seed
        if shots is None:
            self.backend = AerSimulator(method="density_matrix", precision="double", noise_model=self.noise_model, max_parallel_threads=1)
        else:
            self.circuit, self.params = quantum.build_circuit(entangle, with_readout=False)
            self.circuit.measure_all()
            self.backend = AerSimulator(method="density_matrix" if p > 0 else "statevector", precision="double",
                                        noise_model=self.noise_model, max_parallel_threads=1, seed_simulator=seed)

    def _run(self, angles):
        start = time.perf_counter()
        binds = {self.params[i]: angles[:, i].tolist() for i in range(quantum.N_SLOTS)}
        if self.shots is None:
            res = self.backend.run(self.circuit, parameter_binds=[binds], shots=1).result()
            out = np.array([[res.data(j)[f"z{q}"] for q in range(quantum.N_QUBITS)] for j in range(len(angles))])
        else:
            res = self.backend.run(self.circuit, parameter_binds=[binds], shots=self.shots).result()
            out = np.zeros((len(angles), quantum.N_QUBITS))
            for j in range(len(angles)):
                for bits, c in res.get_counts(j).items():
                    for q in range(quantum.N_QUBITS):  # Qiskit prints qubit 0 as the right-most character
                        out[j, q] += c * (1 - 2 * int(bits[::-1][q]))
            out /= self.shots
        self.circuits_run += len(angles)
        self.calls += 1
        self.seconds += time.perf_counter() - start
        return out

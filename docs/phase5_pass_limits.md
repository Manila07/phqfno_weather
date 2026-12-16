# Phase 5 pass limits (written before the circuit code)

| Check | Pass limit |
|---|---|
| Circuit built from Qiskit `QuantumCircuit`; 4 qubits; 16 trainable and 4 input angles | exact counts |
| Executed on `AerSimulator`, statevector method, double precision, no shot noise | backend name and result metadata |
| Output shape (batch, 4), values within [-1, 1] | exact |
| Values vs Qiskit `Statevector` (independent code path) | max difference < 1e-9 |
| Gradients vs central finite differences (weights and inputs) | max difference < 1e-6 |
| Gradients vs Qiskit Machine Learning `EstimatorQNN` + `TorchConnector` | max difference < 1e-6 |
| Every trainable weight receives a nonzero gradient | all 16 |
| An optimiser step changes the weights and lowers a toy loss | yes |
| Same inputs and weights give identical outputs on repeated calls; same seed gives same weights | exact |
| No-CNOT ablation: output i depends only on input i; with CNOTs it depends on others | exact / > 1e-3 |
| Forward + backward for a batch of 20 | < 2 s (re-measured and reported) |

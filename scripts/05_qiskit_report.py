"""Phase 5: circuit diagram, versions, simulator settings and timing.  Run: python scripts/05_qiskit_report.py"""
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swe import quantum as Q

out = Path("results_swe/phase5")
out.mkdir(parents=True, exist_ok=True)
report = {"versions": {p: version(p) for p in ("qiskit", "qiskit-aer", "qiskit-machine-learning", "torch", "numpy", "scipy")},
          "python": platform.python_version(), "machine": f"{platform.system()} {platform.machine()}"}
for name, entangle in (("with_cnot", True), ("no_cnot", False)):
    qc, _ = Q.build_circuit(entangle)
    report[name] = {"qubits": qc.num_qubits, "depth": qc.depth(), "gates": dict(qc.count_ops()),
                    "parameters": qc.num_parameters}
    (out / f"circuit_{name}.txt").write_text(str(qc.draw("text", fold=140)))
    try:
        qc.draw("mpl", filename=str(out / f"circuit_{name}.png"), fold=-1)
        report[name]["png"] = True
    except Exception as e:  # drawing needs matplotlib and pylatexenc
        report[name]["png"] = f"not drawn: {type(e).__name__}"
layer = Q.QiskitFeatureCircuit()
report["simulator"] = layer.executor.settings()
x = (torch.rand(20, 4) * 2 - 1).requires_grad_()
layer(x).sum().backward()
layer.executor.reset_counters()
t = time.perf_counter()
for _ in range(10):
    layer(x).sum().backward()
total = time.perf_counter() - t
report["cost_batch20_fwd_bwd"] = {"seconds": total / 10, "circuits": layer.executor.circuits_run // 10,
                                  "circuits_per_sample": layer.executor.circuits_run // 10 // 20}
with torch.no_grad():
    t = time.perf_counter()
    for _ in range(10):
        layer(x)
report["cost_batch20_forward_only_seconds"] = (time.perf_counter() - t) / 10
(out / "report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
print((out / "circuit_with_cnot.txt").read_text())

"""Phase 2 figures: wave evolution and the dam-break comparison.  Run: python scripts/01_validate_solver.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swe import exact, initial, solver

out = Path("results_swe/phase2")
out.mkdir(parents=True, exist_ok=True)

params = initial.sample_parameters(7)
U0 = solver.to_conserved(*initial.build_fields(params, 128))
times = [0.1, 0.2, 0.3, 0.4, 0.5]
states = [U0, *solver.simulate(U0, times)]
fields = [solver.to_primitive(U) for U in states]
vmax = max(np.abs(f[0] - 1).max() for f in fields)
smax = max(np.hypot(f[1], f[2]).max() for f in fields)
fig, ax = plt.subplots(2, 6, figsize=(17, 6), layout="constrained")
q = slice(4, None, 10)
x = initial.cell_centres(128)
for i, ((h, u, v), t) in enumerate(zip(fields, [0.0, *times])):
    a = ax[0, i].imshow(h - 1, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=(0, 1, 0, 1))
    ax[0, i].set_title(f"t = {t:.1f}")
    b = ax[1, i].imshow(np.hypot(u, v), origin="lower", vmin=0, vmax=smax, extent=(0, 1, 0, 1))
    ax[1, i].quiver(x[q], x[q], u[q, q], v[q, q], color="white", scale=8 * smax)
fig.colorbar(a, ax=ax[0].tolist(), label="height change h - 1")
fig.colorbar(b, ax=ax[1].tolist(), label="speed (arrows: direction)")
fig.savefig(out / "evolution.png", dpi=110)

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
xe = initial.cell_centres(2000)
ax.plot(xe, exact.dam_break(xe, 0.1, 1.0, 0.5, 0.5)[0], "k", label="exact (Stoker)")
for n in (50, 200):
    x = initial.cell_centres(n)
    h = np.tile(np.where(x < 0.5, 1.0, 0.5), (4, 1))
    U, now = solver.to_conserved(h, 0 * h, 0 * h), 0.0
    while 0.1 - now > 1e-12:
        dt = min(solver.time_step(U, 1 / n, 1 / n), 0.1 - now)
        U, now = solver.step(U, dt, 1 / n, 1 / n), now + dt
    ax.plot(x, U[0, 0], ".-", ms=4, label=f"solver, {n} cells")
ax.set_xlim(0.25, 0.75)
ax.set_xlabel("x")
ax.set_ylabel("depth h")
ax.set_title("1D dam break at t = 0.1")
ax.legend()
fig.savefig(out / "dam_break.png", dpi=300)
print("saved", out)

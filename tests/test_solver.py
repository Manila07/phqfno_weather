"""Numerical validation of the shallow-water solver. Limits: docs/phase2_pass_limits.md"""
import numpy as np
import pytest

from swe import exact, initial, solver


def random_state(seed, n=64, **kw):
    return solver.to_conserved(*initial.build_fields(initial.sample_parameters(seed, **kw), n))


def test_still_water_stays_still():
    U0 = solver.to_conserved(np.ones((32, 32)), np.zeros((32, 32)), np.zeros((32, 32)))
    U = solver.simulate(U0, [0.5])[0]
    err = np.abs(U - U0).max()
    print(f"still water: max change {err:.1e}")
    assert err < 1e-13


def test_mass_and_momentum_are_conserved():
    worst = 0.0
    for seed in range(5):
        U0 = random_state(seed)
        for U in solver.simulate(U0, [0.1, 0.3, 0.5]):
            drift = np.abs(U.mean((1, 2)) - U0.mean((1, 2))) / U0[0].mean()
            worst = max(worst, drift.max())
    print(f"conservation: largest relative drift {worst:.1e}")
    assert worst < 1e-12


def test_depth_stays_positive_with_deep_depression():
    n = 64
    x = initial.cell_centres(n)
    X, Y = np.meshgrid(x, x)
    h = 1 - 0.9 * np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / (2 * 0.08**2))
    snaps = solver.simulate(solver.to_conserved(h, 0 * h, 0 * h), np.linspace(0.05, 1.0, 20))
    print(f"depression: initial min h {h.min():.3f}, min h over run {snaps[:, 0].min():.3f}")
    assert snaps[:, 0].min() > 0 and np.isfinite(snaps).all()


def test_energy_does_not_increase():
    worst = -np.inf
    for seed in range(5):
        U0 = random_state(seed)
        E = [solver.total_energy(U0)] + [solver.total_energy(U) for U in
                                         solver.simulate(U0, np.linspace(0.05, 0.5, 10))]
        worst = max(worst, (np.diff(E) / E[0]).max())
    print(f"energy: largest relative rise between snapshots {worst:.1e}")
    assert worst < 1e-8


def dam_break_error(n, t=0.1):
    x = initial.cell_centres(n)
    h = np.tile(np.where(x < 0.5, 1.0, 0.5), (4, 1))
    U0 = solver.to_conserved(h, 0 * h, 0 * h)
    # dy is set by the 4 rows; the solution does not vary in y
    dx, dy, U, now = 1.0 / n, 1.0 / n, U0, 0.0
    while t - now > 1e-12:
        dt = min(solver.time_step(U, dx, dy), t - now)
        U = solver.step(U, dt, dx, dy)
        now += dt
    window = (x > 0.25) & (x < 0.75)  # the periodic second jump has not arrived here
    h_exact, _ = exact.dam_break(x, t, 1.0, 0.5, 0.5)
    return np.abs(U[0, 0] - h_exact)[window].mean() / h_exact[window].mean()


def test_dam_break_matches_exact_solution():
    cells = [50, 100, 200, 400]
    errors = [dam_break_error(n) for n in cells]
    order = -np.polyfit(np.log(cells), np.log(errors), 1)[0]
    print("dam break L1 errors:", ", ".join(f"{n}: {100*e:.3f}%" for n, e in zip(cells, errors)),
          f"| order {order:.2f}")
    assert all(np.diff(errors) < 0) and order > 0.7 and errors[-1] < 0.005


def coarsen(a, factor):
    n = a.shape[-1] // factor
    return a.reshape(*a.shape[:-2], n, factor, n, factor).mean((-3, -1))


def smooth_start(n):
    """Cell averages (by fine sampling) of one smooth bump."""
    x = initial.cell_centres(n * 8)
    X, Y = np.meshgrid(x, x)
    h = coarsen(1 + 0.05 * np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / (2 * 0.1**2)), 8)
    return solver.to_conserved(h, 0 * h, 0 * h)


def test_smooth_flow_grid_convergence():
    ref = solver.simulate(smooth_start(256), [0.2])[0, 0]
    cells = [32, 64, 128]
    errors = [np.abs(solver.simulate(smooth_start(n), [0.2])[0, 0] - coarsen(ref, 256 // n)).mean()
              for n in cells]
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    fit = -np.polyfit(np.log(cells), np.log(errors), 1)[0]
    print(f"smooth convergence: errors {['%.2e' % e for e in errors]} orders {orders.round(2)} fit {fit:.2f}")
    assert fit > 1.6


def test_small_wave_matches_linear_theory():
    n, t = 64, 0.25
    x = initial.cell_centres(n)
    X, Y = np.meshgrid(x, x)
    h = 1 + 1e-3 * np.sin(2 * np.pi * (X + Y))
    U = solver.simulate(solver.to_conserved(h, 0 * h, 0 * h), [t])[0]
    h_lin, _, _ = exact.linear_wave(h, 0 * h, 0 * h, t)
    err = np.linalg.norm(U[0] - h_lin) / np.linalg.norm(h_lin - 1)
    print(f"linear wave: relative error {100*err:.2f}%")
    assert err < 0.03


def test_xy_symmetry():
    U0 = random_state(3, n=48)
    swapped = U0[[0, 2, 1]].transpose(0, 2, 1)
    a = solver.simulate(U0, [0.2])[0][[0, 2, 1]].transpose(0, 2, 1)
    b = solver.simulate(swapped, [0.2])[0]
    err = np.abs(a - b).max()
    print(f"x-y symmetry: max difference {err:.1e}")
    assert err < 1e-12


def test_time_step_obeys_cfl():
    U = random_state(0)
    h, u, v = solver.to_primitive(U)
    dt = solver.time_step(U, 1 / 64, 1 / 64)
    courant = dt * 64 * np.max(np.abs(u) + np.abs(v) + 2 * np.sqrt(h))
    print(f"CFL: dt {dt:.2e}, combined Courant number {courant:.3f}")
    assert courant <= solver.CFL + 1e-12


def test_negative_depth_is_rejected():
    U = random_state(0, n=16)
    U[0, 3, 3] = -0.1
    with pytest.raises(FloatingPointError):
        solver.simulate(U, [0.1])

"""Random smooth initial conditions: water-height bumps plus a weak large-scale flow."""
import numpy as np

DEFAULTS = {"n_bumps": [1, 3], "amplitude": [0.05, 0.2], "width": [0.06, 0.12], "max_speed": [0.0, 0.1]}


def cell_centres(n):
    return (np.arange(n) + 0.5) / n


def sample_parameters(seed, **overrides):
    """All random numbers for one trajectory. Independent of the grid size."""
    cfg = {**DEFAULTS, **overrides}
    rng = np.random.default_rng(seed)
    n = int(rng.integers(cfg["n_bumps"][0], cfg["n_bumps"][1] + 1))
    bumps = [{"x": rng.uniform(), "y": rng.uniform(),
              "amplitude": rng.uniform(*cfg["amplitude"]), "width": rng.uniform(*cfg["width"])}
             for _ in range(n)]
    modes = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2)]
    flow = rng.normal(size=(2, len(modes), 2))  # (component, mode, cos/sin)
    return {"bumps": bumps, "modes": modes, "flow": flow.tolist(),
            "max_speed": rng.uniform(*cfg["max_speed"])}


def build_fields(p, n):
    """Evaluate (h, u, v) at the cell centres of an n x n grid."""
    x = cell_centres(n)
    X, Y = np.meshgrid(x, x)
    h = np.ones((n, n))
    for b in p["bumps"]:
        for i in (-1, 0, 1):  # periodic images
            for j in (-1, 0, 1):
                r2 = (X - b["x"] + i) ** 2 + (Y - b["y"] + j) ** 2
                h += b["amplitude"] * np.exp(-r2 / (2 * b["width"] ** 2))
    flow = np.array(p["flow"])
    vel = np.zeros((2, n, n))
    for k, (mx, my) in enumerate(p["modes"]):
        phase = 2 * np.pi * (mx * X + my * Y)
        for c in range(2):
            vel[c] += flow[c, k, 0] * np.cos(phase) + flow[c, k, 1] * np.sin(phase)
    # scale on a fixed fine grid so the field does not depend on the output grid
    f = cell_centres(256)
    FX, FY = np.meshgrid(f, f)
    fine = np.zeros((2, 256, 256))
    for k, (mx, my) in enumerate(p["modes"]):
        phase = 2 * np.pi * (mx * FX + my * FY)
        for c in range(2):
            fine[c] += flow[c, k, 0] * np.cos(phase) + flow[c, k, 1] * np.sin(phase)
    vel *= p["max_speed"] / np.sqrt((fine**2).sum(0)).max()
    return h, vel[0], vel[1]

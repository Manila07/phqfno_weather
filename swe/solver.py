"""Finite-volume solver for the 2D shallow-water equations (flat bottom, periodic box).

Array layout: U has shape (3, ny, nx) holding cell averages of (h, hu, hv).
Axis -2 is y and axis -1 is x. The domain is [0, 1) x [0, 1).

Scheme: MUSCL reconstruction (monotonised-central limiter) of h, u, v,
Rusanov (local Lax-Friedrichs) flux, 2-stage SSP Runge-Kutta, CFL-limited time step.
"""
import numpy as np

G = 1.0
CFL = 0.45  # combined x+y Courant number; <= 0.5 is needed for depth positivity


def to_conserved(h, u, v):
    return np.stack([h, h * u, h * v])


def to_primitive(U):
    h = U[0]
    return np.stack([h, U[1] / h, U[2] / h])


def check_state(h):
    if not np.all(np.isfinite(h)) or h.min() <= 0:
        raise FloatingPointError(f"non-physical state: min depth {np.nanmin(h)}")


def _limited_slope(q, axis):
    """Monotonised-central slope per cell. Keeps face values between neighbouring cells."""
    dl = q - np.roll(q, 1, axis)
    dr = np.roll(q, -1, axis) - q
    size = np.minimum(np.minimum(2 * np.abs(dl), 2 * np.abs(dr)), 0.5 * np.abs(dl + dr))
    return np.where(dl * dr > 0, np.sign(dl) * size, 0.0)


def _flux(h, un, ut, g):
    """Physical flux through a face. un = normal velocity, ut = tangential velocity."""
    return np.stack([h * un, h * un * un + 0.5 * g * h * h, h * un * ut])


def _face_flux(W, axis, normal, g):
    """Rusanov flux at the face between cell i and i+1 along `axis`.

    W = (h, u, v). normal = 1 for x faces, 2 for y faces.
    """
    tangent = 3 - normal
    slope = _limited_slope(W, axis)
    L = W + 0.5 * slope                       # left side of face i+1/2
    R = np.roll(W - 0.5 * slope, -1, axis)    # right side of face i+1/2
    hl, hr = L[0], R[0]
    ul, ur = L[normal], R[normal]
    tl, tr = L[tangent], R[tangent]
    speed = np.maximum(np.abs(ul) + np.sqrt(g * hl), np.abs(ur) + np.sqrt(g * hr))
    jump = np.stack([hr - hl, hr * ur - hl * ul, hr * tr - hl * tl])
    F = 0.5 * (_flux(hl, ul, tl, g) + _flux(hr, ur, tr, g)) - 0.5 * speed * jump
    # reorder from (mass, normal, tangential) to (mass, x-momentum, y-momentum)
    return F if normal == 1 else F[[0, 2, 1]]


def rhs(U, dx, dy, g=G):
    W = to_primitive(U)
    F = _face_flux(W, -1, 1, g)
    H = _face_flux(W, -2, 2, g)
    return -(F - np.roll(F, 1, -1)) / dx - (H - np.roll(H, 1, -2)) / dy


def time_step(U, dx, dy, g=G, cfl=CFL):
    h, u, v = to_primitive(U)
    c = np.sqrt(g * h)
    return cfl / np.max((np.abs(u) + c) / dx + (np.abs(v) + c) / dy)


def step(U, dt, dx, dy, g=G):
    U1 = U + dt * rhs(U, dx, dy, g)
    check_state(U1[0])
    U2 = 0.5 * U + 0.5 * (U1 + dt * rhs(U1, dx, dy, g))
    check_state(U2[0])
    return U2


def simulate(U0, times, g=G, cfl=CFL):
    """Return snapshots at the requested increasing times: shape (len(times), 3, ny, nx)."""
    U = np.array(U0, dtype=np.float64)
    check_state(U[0])
    dx, dy = 1.0 / U.shape[-1], 1.0 / U.shape[-2]
    t, out, steps = 0.0, [], 0
    for target in times:
        while target - t > 1e-12:
            dt = min(time_step(U, dx, dy, g, cfl), target - t)
            U = step(U, dt, dx, dy, g)
            t += dt
            steps += 1
        out.append(U.copy())
    simulate.last_steps = steps
    return np.stack(out)


def total_energy(U, g=G):
    h, u, v = to_primitive(U)
    return np.mean(0.5 * h * (u * u + v * v) + 0.5 * g * h * h)

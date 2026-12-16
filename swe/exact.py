"""Reference solutions used for validation and as a no-learning baseline."""
import numpy as np
from scipy.optimize import brentq

from .solver import G


def dam_break(x, t, h_left, h_right, x0, g=G):
    """Stoker's exact solution of the 1D wet-bed dam break (h_left > h_right > 0)."""
    cl = np.sqrt(g * h_left)

    def mismatch(hm):
        u_rare = 2 * (cl - np.sqrt(g * hm))
        u_shock = (hm - h_right) * np.sqrt(g * (hm + h_right) / (2 * hm * h_right))
        return u_rare - u_shock

    hm = brentq(mismatch, h_right, h_left)
    um = 2 * (cl - np.sqrt(g * hm))
    cm = np.sqrt(g * hm)
    shock = hm * um / (hm - h_right)
    xi = (x - x0) / t
    h = np.select([xi < -cl, xi < um - cm, xi < shock],
                  [h_left, (2 * cl - xi) ** 2 / (9 * g), hm], h_right)
    u = np.select([xi < -cl, xi < um - cm, xi < shock], [0.0, 2 / 3 * (cl + xi), um], 0.0)
    return h, u


def linear_wave(h, u, v, t, g=G):
    """Exact solution of the equations linearised about still water of depth mean(h).

    Works on arrays (..., ny, nx) in primitive variables. Returns h, u, v at time t.
    """
    ny, nx = h.shape[-2:]
    kx = 2 * np.pi * np.fft.fftfreq(nx, 1.0 / nx)
    ky = 2 * np.pi * np.fft.fftfreq(ny, 1.0 / ny)
    KX, KY = np.meshgrid(kx, ky)
    K = np.sqrt(KX**2 + KY**2)
    K[0, 0] = 1.0
    nxk, nyk = KX / K, KY / K
    H = h.mean(axis=(-2, -1), keepdims=True)
    eta, uh, vh = np.fft.fft2(h - H), np.fft.fft2(u), np.fft.fft2(v)
    q = nxk * uh + nyk * vh           # velocity along the wave direction (oscillates)
    r = -nyk * uh + nxk * vh          # velocity across it (stays constant)
    w = K * np.sqrt(g * H)
    w[..., 0, 0] = 0.0
    c, s = np.cos(w * t), np.sin(w * t)
    eta_t = eta * c - 1j * np.sqrt(H / g) * q * s
    q_t = q * c - 1j * np.sqrt(g / H) * eta * s
    u_t = nxk * q_t - nyk * r
    v_t = nyk * q_t + nxk * r
    u_t[..., 0, 0], v_t[..., 0, 0] = uh[..., 0, 0], vh[..., 0, 0]
    return (H + np.fft.ifft2(eta_t).real, np.fft.ifft2(u_t).real, np.fft.ifft2(v_t).real)

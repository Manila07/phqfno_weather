"""Checks the PyTorch circuit against a separate matrix-based simulation. Run: python test_quantum.py"""
import numpy as np
import torch

from models import QuantumLayer

I = np.eye(2)
P0, P1, X = np.diag([1, 0]), np.diag([0, 1]), np.array([[0, 1], [1, 0]])


def kron(ops):
    out = np.eye(1)
    for o in ops:
        out = np.kron(out, o)
    return out


def rx(a):
    return np.array([[np.cos(a / 2), -1j * np.sin(a / 2)], [-1j * np.sin(a / 2), np.cos(a / 2)]])


def ry(a):
    return np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]])


def reference(angles, theta, n=4):
    def one(g, q):
        return kron([g if i == q else I for i in range(n)])

    def cnot(c, t):
        return (kron([P0 if i == c else I for i in range(n)])
                + kron([P1 if i == c else X if i == t else I for i in range(n)]))

    s = np.zeros(2**n, dtype=complex)
    s[0] = 1
    for q in range(n):
        s = one(ry(angles[q]), q) @ s
    for layer in theta:
        for q in range(n):
            s = one(ry(layer[q, 1]), q) @ one(rx(layer[q, 0]), q) @ s
        for q in range(n):
            s = cnot(q, (q + 1) % n) @ s
    return np.abs(s) ** 2


torch.manual_seed(0)
layer = QuantumLayer()
with torch.no_grad():
    layer.theta.uniform_(-3, 3)
    angles = torch.empty(5, 4).uniform_(-3, 3)
    got = layer(angles).numpy()
want = np.stack([reference(a, layer.theta.detach().numpy()) for a in angles.numpy()])
assert np.allclose(got, want, atol=1e-5), np.abs(got - want).max()
assert np.allclose(got.sum(1), 1, atol=1e-5)
print("OK: quantum layer matches the reference simulation")

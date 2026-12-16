"""Stage 2: sanity limits for the noisy / finite-shot circuit evaluator (limits in docs/stage2_protocol.md)."""
import numpy as np

from swe import quantum, quantum_noise

RNG = np.random.default_rng(0)
X = RNG.uniform(-np.pi, np.pi, (60, 4))
W = RNG.normal(0, 0.5, 16)


def exact(entangle=True):
    return quantum.CircuitExecutor(entangle).values(X, W)


def test_noise_free_density_matrix_matches_statevector():
    for ent in (True, False):
        out = quantum_noise.NoisyExecutor(ent, p=0.0, shots=None).values(X, W)
        assert np.abs(out - exact(ent)).max() < 1e-10


def test_shot_error_scales_as_inverse_sqrt_shots():
    ref = exact()
    shots = np.array([100, 1600, 25600])
    err = []
    for s in shots:
        out = quantum_noise.NoisyExecutor(True, p=0.0, shots=int(s), seed=1).values(X, W)
        err.append(np.sqrt(np.mean((out - ref) ** 2)))
    slope = np.polyfit(np.log(shots), np.log(err), 1)[0]
    assert abs(slope + 0.5) < 0.1, (slope, err)


def test_depolarising_noise_shrinks_expectations_and_shots_agree_with_exact_noisy():
    clean = exact()
    noisy = quantum_noise.NoisyExecutor(True, p=0.02, shots=None).values(X, W)
    assert np.abs(noisy).mean() < np.abs(clean).mean()
    sampled = quantum_noise.NoisyExecutor(True, p=0.02, shots=20000, seed=3).values(X, W)
    assert np.sqrt(np.mean((sampled - noisy) ** 2)) < 0.02

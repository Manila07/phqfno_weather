# Fourier Neural Operator with a Simulated Quantum Global Feature Branch

Does a small simulated quantum circuit help a Fourier Neural Operator (FNO) learn PDE solutions?
Five models, 10 paired seeds, two PDEs, matched controls and generalization tests.

**Result: no measurable improvement on either problem.**

> Not the "PHQFNO" method of Marcandelli et al. ([arXiv:2507.08746](https://arxiv.org/abs/2507.08746)),
> which has a different design. In this code, the key `phqfno` is only a short internal name.

## Architecture

```mermaid
flowchart TD
    A["Input field + extra channels"] --> B["Lift<br/>(1x1 convolution)"]
    B --> C["4 Fourier layers<br/>FFT, learned weights, inverse FFT<br/>+ 1x1 convolution"]
    C --> M["Multiply:<br/>features x (1 + gain)"]
    C --> D["Average over space"]
    D --> E["Linear: 4 angles"]
    E --> F["Simulated 4-qubit circuit<br/>16 probabilities"]
    F --> G["Linear: one gain per channel"]
    G --> M
    M --> H["Output head"] --> I["Field at t=1"]
```

| Model | What replaces the circuit |
|---|---|
| FNO | No branch at all |
| FNO+quantum | The circuit (16 trainable weights) |
| FNO+quantum, no CNOTs | Same circuit without entanglement (16) |
| FNO+matched classical | 4x4 matrix, tanh, fixed random projection, softmax (16) |
| FNO+MLP | Small neural network (58) |

## The quantum circuit in simple words

A qubit can be in a mix of 0 and 1, so 4 qubits are described by 2^4 = 16 numbers (amplitudes).

1. **Encode:** each of the 4 input angles rotates one qubit (`RY`).
2. **Learn:** every qubit gets two trainable rotations (`RX`, `RY`).
3. **Entangle:** `CNOT` gates link the qubits in a ring, so they depend on each other.
4. Steps 2 and 3 are done twice (2 x 4 x 2 = 16 trainable weights).
5. **Read out:** the probability of each of the 16 outcomes, from `0000` to `1111`.

```
          encode      one variational layer (repeated twice)
q0: |0> - RY(a0) - RX - RY - o-----------X -
q1: |0> - RY(a1) - RX - RY - X - o-------|--
q2: |0> - RY(a2) - RX - RY ----- X - o---|--
q3: |0> - RY(a3) - RX - RY --------- X - o -
          (o = CNOT control, X = CNOT target)
```

It runs as ordinary matrix arithmetic in PyTorch. No quantum computer is used.

## Experiment 1: 2D advection-diffusion

`du/dt + c . grad(u) = nu * laplacian(u)`, 64x64 periodic grid, `nu = 0.002`, random velocity `c`.
800 training and 200 test samples.

![Sample prediction, FNO+quantum](figures/sample_advection.png)

## Experiment 2: 1D Burgers (nonlinear)

`du/dt + u du/dx = nu d2u/dx2`, 128 points, `nu = 0.01`. Data from the exact Cole-Hopf solution,
checked against a separate time-stepping solver. 1000 training and 200 test samples.

![Sample prediction, FNO+quantum](figures/sample_burgers.png)

## Results: test relative L2 error, mean and 95% CI over 10 seeds

| Model | 2D advection-diffusion | 1D Burgers |
|---|---|---|
| FNO | 5.51% (5.11 - 5.90) | 0.361% (0.340 - 0.381) |
| FNO+MLP | 5.52% (5.13 - 5.91) | 0.362% (0.346 - 0.378) |
| FNO+quantum | 5.56% (5.14 - 5.98) | 0.358% (0.339 - 0.376) |
| FNO+quantum, no CNOTs | 5.59% (5.23 - 5.96) | 0.360% (0.343 - 0.377) |
| FNO+matched classical | 5.44% (5.00 - 5.88) | 0.362% (0.346 - 0.379) |

![Error per seed, 2D](results/paired_seeds.png)

Neither experiment met the criterion fixed beforehand (beat all three primary controls, with corrected
p < 0.05 and at least 5% less error). Paired tests, shift tests and cost are in
[2D results](results/summary.md) and [Burgers results](results_burgers/summary.md).

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / Mac
pip install -r requirements.txt

python test_data.py               # check the 2D solver
python test_burgers.py            # check the Burgers solver
python test_quantum.py            # check the circuit

python experiment.py --quick      # smoke tests
python burgers.py --quick
```

Full run. The `results*` folders already hold finished runs, which are skipped, so delete or rename
them first to retrain.

```bash
python experiment.py              # 2D: 50 runs, about 2 hours on 2 CPU cores
python burgers.py                 # Burgers: 50 runs, under 1 hour
python benchmark.py               # time and memory (2D models)
python analyze.py
python analyze.py burgers
python make_figures.py
```

Small differences between machines are normal. Analysis plans: [2D](PROTOCOL.md), [Burgers](PROTOCOL_BURGERS.md).

## Limitations

- Both problems are synthetic and fairly easy; the branch itself adds nothing over plain FNO.
- The circuit is classically simulated, noise-free, and sees only 4 numbers pooled from the field.
- No hyperparameter search or validation set; one fixed training set per problem.
- In 2D, all models fail on faster velocities (about 44% error). `nu` is not a model input.

## Future work

1. ~~2D advection-diffusion baseline~~ and ~~1D Burgers~~ (done).
2. A public benchmark such as PDEBench, with tuned baselines and a validation set.
3. Only then, test new quantum branch designs, for example acting on Fourier modes.

More detail in [AUDIT.md](AUDIT.md).

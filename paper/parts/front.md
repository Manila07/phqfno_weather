---
title: "Hybrid Quantum–Classical Fourier Neural Operator for Two-Dimensional Shallow-Water Dynamics"
subtitle: "A controlled simulation study with a Qiskit circuit"
author: "[Author name], undergraduate project. Code, experiments and drafting were produced with AI assistance (Claude, Anthropic); see Section 11.4."
date: "December 2026 (draft, not peer reviewed)"
geometry: margin=2.3cm
fontsize: 10pt
colorlinks: true
---

## 1. Abstract

@@ABSTRACT@@

## 2. Introduction

Neural operators learn the map from an initial state of a partial differential equation (PDE) to a later
state, and can be evaluated much faster than a numerical solver once trained. The Fourier Neural Operator
(FNO) [Li et al., 2020] is a widely used architecture of this kind: it mixes information globally by
transforming features into Fourier space, applying learned weights to a small number of low-frequency modes, and
transforming back. Several recent works ask whether parts of such a network can be replaced or
supplemented by parameterised quantum circuits (Section 6).

This report asks a narrow question. **If a small parameterised quantum circuit is added to an FNO that predicts
two-dimensional shallow-water dynamics, does prediction accuracy improve compared with an FNO alone, with a classical
branch of the same interface, and with the same circuit without its entangling gates?** The circuit is
built from Qiskit objects and run on a classical statevector simulator (Qiskit Aer). No quantum hardware
is used, no quantum speed-up is tested, and none is claimed.

The contribution is an end-to-end, tested and reproducible comparison, not a new state-of-the-art model. We
describe a validated finite-volume solver and dataset (Section 10), a classical FNO baseline (Section 7),
a differentiable Qiskit circuit with verified gradients (Section 8), a hybrid network (Section 9), and
a pre-specified experiment with matched controls (Sections 11 to 13).

## 3. Research motivation

Shallow-water equations are a standard simplified model of large-scale flows such as atmospheric and ocean waves,
tides and flood waves, and are a common test problem for surrogate models. Quantum machine learning
is sometimes proposed as a source of expressive models with few parameters. Whether this helps a specific
scientific task is an empirical question. A fair test needs (i) a trustworthy data source, (ii) a working classical
baseline, (iii) controls that separate "a quantum circuit" from "a small nonlinear bottleneck", and (iv) enough
repetitions to tell real differences from training noise. This work was designed around those four needs. We expected
no particular outcome, and the analysis rules were fixed before the experiment was run (`docs/phase7_protocol.md`).

## 4. Problem formulation

Let $\mathbf{q}(t)=(h,u,v)$ be the state on the periodic unit square at time $t$. We learn the one-step operator
$$\mathcal{G}_\theta:\ \mathbf{q}(t)\mapsto\mathbf{q}(t+\Delta t),\qquad \Delta t=0.1,$$
from simulated pairs, and evaluate it (a) one step ahead and (b) by feeding predictions back in
("rollout") up to $t=0.5$. The training loss and the primary metric are the relative $L_2$ error
$$\mathrm{rel}L_2(\hat{\mathbf q},\mathbf q)=\frac{\lVert (\hat{\mathbf q}-\mathbf q)/\boldsymbol\sigma\rVert_2}{\lVert (\mathbf q-\mathbf q_0)/\boldsymbol\sigma\rVert_2},$$
averaged over samples, where $\mathbf q_0=(1,0,0)$ is the resting state and $\boldsymbol\sigma$ the per-channel
root-mean-square of $\mathbf q-\mathbf q_0$ over the training inputs. Dividing by the deviation from rest means that a
trivial "nothing changes" prediction scores near 100%, not near 0%.

## 5. Mathematical formulation of shallow-water dynamics

With water depth $h$, horizontal velocity $(u,v)$ and gravitational acceleration $g$, and with no
bottom topography, rotation, friction or viscosity, the conservative form is
$$
\begin{aligned}
\partial_t h + \partial_x(hu) + \partial_y(hv) &= 0,\\
\partial_t (hu) + \partial_x\!\left(hu^2+\tfrac12 g h^2\right) + \partial_y(huv) &= 0,\\
\partial_t (hv) + \partial_x(huv) + \partial_y\!\left(hv^2+\tfrac12 g h^2\right) &= 0 .
\end{aligned}
$$
The first line expresses conservation of mass; the other two are conservation of momentum, where $\tfrac12 g h^2$
is the hydrostatic pressure term. On the periodic domain the integrals of $h$, $hu$ and $hv$ are exactly
conserved by the continuous equations. The total energy $\int \tfrac12 h(u^2+v^2)+\tfrac12 g h^2\,dx$ is conserved by
smooth solutions and decreases across shocks. We use non-dimensional units with $g=1$ and mean depth 1.

For small perturbations $h=1+\eta$ about rest, the equations reduce to the linear wave equations
$\eta_t+\nabla\!\cdot\mathbf u=0,\ \mathbf u_t+g\nabla\eta=0$, whose solutions have frequency $\omega=\sqrt{g H}\,|\mathbf k|$
for wavenumber $\mathbf k$. We use this closed-form linear solution (computed with FFTs) as a no-learning reference
and as a solver check.

**Assumptions.** Periodic boundaries; flat bottom; no source terms; depth never close to zero (all data have
$0.83\le h\le 1.67$); gentle subcritical flow in the training data (Froude number up to about 0.15). These are
idealised simulations, **not weather observations**.

## 6. Related work

*Neural operators.* The FNO was introduced by Li et al. [2020]. PDEBench [Takamoto et al., 2022] provides a public
benchmark, including shallow-water data, with FNO baselines; we did not use it here, because its settings
(e.g. non-periodic boundaries) differ from ours, but it is the natural next test (Section 15).

*Quantum Fourier operators.* Jain et al. [2023] propose quantum circuit designs that implement a quantum version of the
FNO using a unary-basis quantum Fourier transform, and report simulated results comparable to classical FNOs and
CNNs. Marcandelli et al. [2025] propose a Partitioned Hybrid Quantum FNO (PHQFNO) that splits the Fourier operator
computation between classical and quantum resources, and report accuracy matching classical FNO and
advantages on incompressible Navier–Stokes and under input noise. Papierz et al. [arXiv:2604.04828] replace part of the dense
spectral channel mixing in an FNO for laser-processing simulations with a mode-shared variational circuit and report
lower parameter counts and modestly better errors. **Our design differs from all three**: the circuit does not
implement the Fourier transform or the spectral mixing; it is a small branch fed with four summary numbers
(Section 9). Our model is not the PHQFNO of Marcandelli et al.

*Quantum machine learning tools.* Angle encoding with repeated data upload follows Pérez-Salinas et al. [2020]; the
parameter-shift rule for gradients follows Mitarai et al. [2018] and Schuld et al. [2019].

*Novelty.* A brief search did not find a quantum-FNO study on two-dimensional shallow-water flow, but this
is not a systematic review, and we make no novelty claim.

## 7. Classical Fourier Neural Operator

Let $v_0=P\,\tilde{\mathbf q}$ be the lifted state, where $\tilde{\mathbf q}=(\mathbf q-\mathbf q_0)/\boldsymbol\sigma$ and $P$ is a $1\times1$ convolution to $W=20$ channels. Each of four blocks computes
$$v_{l+1}=\sigma\big(\mathcal K_l v_l + W_l v_l\big),\qquad (\mathcal K_l v)(x)=\mathcal F^{-1}\!\big(R_l\cdot \mathcal F v\big)(x),$$
where $\mathcal F$ is the 2D real FFT, $R_l$ a learned complex matrix (channel mixing) acting only on the 12 lowest
modes per direction (mode truncation; two weight blocks cover positive and negative $k_y$),
$W_l$ a $1\times 1$ convolution, and $\sigma$ = GELU (omitted after the last block). A head (two $1\times1$ convolutions with a GELU) outputs
the *change* in the normalised state, which is added to the input. All tensor shapes are documented in
`swe/fno.py` and `docs/phase4_fno.md`. The model has 464,099 trainable parameters. It is equivariant to periodic shifts
(verified by a unit test). Trained for 60 epochs on three seeds it reached 0.55 ± 0.02% one-step test error, against 2.91% for the
linear-wave formula (Phase 4); the experiments below use half that budget (Section 11).

## 8. Qiskit quantum circuit architecture

**Circuit.** Four qubits start in $|0000\rangle$. For each of two layers $\ell=1,2$ we apply

1. *Encoding:* $R_Y(x_q)$ on every qubit $q$, with the same four inputs $x_q$ re-uploaded in both layers;
2. *Trainable rotations:* $R_Z(\alpha_{\ell q})$ followed by $R_Y(\beta_{\ell q})$ on every qubit (16 weights in total);
3. *Entanglement:* a ring of CNOT gates $\mathrm{CX}(q,\,q+1 \bmod 4)$.

Writing $U_\ell(x,\theta)=\mathrm{CX}_{\text{ring}}\prod_q R_Y(\beta_{\ell q})R_Z(\alpha_{\ell q})\prod_q R_Y(x_q)$, the output is
$$ z_q(x,\theta)=\langle 0000|\,U_1^\dagger U_2^\dagger\, Z_q\, U_2U_1\,|0000\rangle\in[-1,1],\qquad q=0,\dots,3. $$
Gate matrices: $R_Y(\phi)=\begin{pmatrix}\cos\frac\phi2&-\sin\frac\phi2\\ \sin\frac\phi2&\cos\frac\phi2\end{pmatrix}$ rotates a qubit about the $y$ axis of the
Bloch sphere (turning a number into a real superposition of 0 and 1); $R_Z(\phi)=\mathrm{diag}(e^{-i\phi/2},e^{i\phi/2})$ changes the relative phase;
CNOT flips the target qubit when the control is 1 and so creates correlations between qubits.
The circuit has depth 14 (6 without CNOTs), 16 $R_Y$, 8 $R_Z$ and 8 CNOT gates (Figure 1).

![The Qiskit circuit (drawn by Qiskit). Parameters t[0..3] and t[12..15] receive the four input angles; the others are the 16 trainable weights.](../results_swe/phase5/circuit_with_cnot.png){width=95%}

**Execution.** The circuit is a `qiskit.QuantumCircuit` with one free `Parameter` per gate. It is executed on
`AerSimulator` (statevector method, double precision). Expectation values are computed exactly
(`save_expectation_value`); there is no shot noise, no noise model, and no hardware. Backend name, method and
version numbers are checked in the tests and recorded in `results_swe/phase5/report.json`.

**Gradients.** Because every gate has its own parameter and the generators are Pauli rotations, the
parameter-shift rule is exact: $\partial z/\partial\phi=\tfrac12[z(\phi+\tfrac\pi2)-z(\phi-\tfrac\pi2)]$. For the inputs, which enter twice, the two contributions are added. For a batch, all $1+2\times24=49$ circuits per sample are sent to Aer in one call and wrapped in a
`torch.autograd.Function`. We checked these gradients against (a) central finite differences (error below $10^{-10}$),
(b) Qiskit Machine Learning's `EstimatorQNN` with `TorchConnector` (error below $10^{-6}$, limited by that
connector's single-precision output), and (c) a finite-difference estimate of the *whole network's* loss with respect to the 16 circuit weights (relative
difference $6\times10^{-7}$). We use our own wrapper for training because it was about 20 times faster
than the standard connector in a preliminary test (0.19 s against 4.2 s per batch of 20, Phase 1).

**Ordering note.** With $R_Y$ placed before $R_Z$, four of the 16 weights had exactly zero gradient; the
$R_Z$-then-$R_Y$ order used here gives all 16 weights a nonzero gradient.

## 9. Hybrid integration methodology

The branch sits between the last Fourier block and the output head (Figure 2).

![Architecture of the hybrid operator. Only the CORE box differs between the compared models.](figures/architecture.png){width=45%}

1. *Reduction.* A $1\times1$ convolution maps the features $v$ ($B\times20\times64\times64$) to a summary field $s$. Its 2D Fourier coefficients $S_k$ at the four lowest non-constant modes
$k\in\{(0,1),(1,0),(1,1),(-1,1)\}$ give magnitudes $f_k=|S_k|/\mathrm{rms}(s)$. Magnitudes do not change when the field is shifted, so the model stays shift-equivariant.
2. *Encoding.* $x_k=\pi\tanh(a_kf_k+b_k)$ with trainable $a_k$ (initialised to 4) and $b_k$.
3. *Core.* Four angles in, four numbers in $[-1,1]$ out. In the quantum model this is the Qiskit circuit.
4. *Fusion.* A linear layer gives one gain per channel, $g=Ax+c$, and the features become $v'=v+g\odot\mathrm{lowpass}(v)$, where lowpass keeps $|k_y|\le2$, $0\le k_x\le2$ of each channel.
5. The head then predicts the change of the state.

Compared models (all share steps 1, 2, 4 and 5 and the same starting weights for the FNO backbone and interface for a given seed):

| Model | Core | Trainable core weights |
|---|---|---|
| FNO | no branch | 0 |
| FNO + MLP | 4→8→4 network with tanh output | 76 |
| FNO + quantum | the Qiskit circuit | 16 |
| FNO + quantum, no CNOT | same circuit, entangling gates removed | 16 |
| FNO + matched classical | $\tanh(xA)$ with $A\in\mathbb R^{4\times4}$ | 16 |

The matched classical control has the same number of trainable core weights as the circuit and the same input and output ranges. It does not
reproduce the circuit's function class, so it controls for "a small nonlinear bottleneck", not for every property of the circuit. The no-CNOT model tests whether
entanglement matters: without CNOTs each output depends only on its own input (verified by a unit test).

## 10. Dataset and numerical solver

**Solver.** A finite-volume scheme stores cell averages of $(h,hu,hv)$ on a uniform periodic grid. Face states come from a
second-order MUSCL reconstruction of $(h,u,v)$ with the monotonised-central limiter. The numerical flux is
Rusanov (local Lax–Friedrichs),
$$F_{i+1/2}=\tfrac12\big(F(U_L)+F(U_R)\big)-\tfrac12 s_{\max}(U_R-U_L),\quad s_{\max}=\max\big(|u_L|+\sqrt{gh_L},\,|u_R|+\sqrt{gh_R}\big),$$
applied direction by direction. Time stepping uses a two-stage strong-stability-preserving Runge–Kutta
method with $\Delta t=\mathrm{CFL}\big/\max\big[(|u|+c)/\Delta x+(|v|+c)/\Delta y\big]$, $c=\sqrt{gh}$, CFL $=0.45$.
Depth is checked after every stage and the solver stops with an error if it is not positive and finite; nothing is clipped.
Because the scheme is in conservative form on a periodic domain, mass and momentum are conserved to rounding error.

**Solver validation** (limits written before the tests; `tests/test_solver.py`, full output in `results_swe/test_output.txt`): still water unchanged;
mass and momentum drift $2\times10^{-16}$; the one-dimensional dam break matches the exact Stoker solution with
$L_1$ errors 1.70%, 0.89%, 0.39%, 0.20% at 50, 100, 200, 400 cells (observed order 1.05, as expected at a shock); a smooth flow converges at observed order about 2.4;
a small wave matches the linear solution to 0.29%; swapping $x$ and $y$ swaps $u$ and $v$ exactly; energy does not increase; a deep depression
(initial minimum depth 0.109) stays positive.

**Data.** Initial depth is $1+$ one to three Gaussian bumps (height 0.05 to 0.2, width 0.06 to 0.12) plus a smooth random large-scale velocity field
(largest speed up to 0.1). Each trajectory is solved on $128\times128$, averaged to $64\times64$ and stored at $t=0,0.1,\dots,0.5$ as float32.
There are 200 training, 40 validation and 100 test trajectories (1000, 200 and 500 one-step pairs), split by trajectory with disjoint seeds. We checked that the data are finite with
depth 0.90 to 1.34, mass and momentum drift below $4\times10^{-9}$, that regenerating a sample from its seed reproduces it exactly, and that no initial state is shared between splits.
**Label accuracy:** comparing the labels with a solver on a twice finer grid gives errors of 0.10% (at $t=0.1$) to 0.54% (at $t=0.5$) in relative $L_2$ of the depth deviation, so model errors of that size
cannot be told apart from solver error.

**Generalisation sets** (Phase 7; each differs from the training distribution in one way; 50 trajectories each, 30 for the finest grid): bigger bumps (height 0.2 to 0.35), faster initial flow (0.1 to 0.2),
narrower bumps (width 0.04 to 0.06), more bumps (4 to 6), gravity $g=1.5$, resolution 32 and resolution 128.
Gravity is not an input of any model, so that set tests nothing a model could have learned from its training data.

## 11. Experimental setup

### 11.1 Protocol

The full protocol, including the rules used to call the outcome, was written before any hybrid model was trained (`docs/phase7_protocol.md`). Five models (Section 9) were trained with six seeds (0 to 5) on identical data.
Within a seed, all models share the same starting weights for the backbone and interface and the same batch order. Training: Adam, learning rate 0.003 with cosine decay, batch 20, 30 epochs, relative-$L_2$ loss, no tuning for any model; the
checkpoint with the lowest validation loss is evaluated. The primary metric is the one-step test relative $L_2$ error. Primary comparisons (paired by seed): quantum against FNO, against the matched classical control and
against the no-CNOT circuit, with Holm correction over these three; the MLP comparison is secondary.
We report relative differences with 95% $t$-intervals. The rule is: **improvement** if the quantum model is at least 5% better than each of the three with Holm $p<0.05$; **worse** if it is at least 5% worse than the plain FNO with Holm $p<0.05$; **no measurable difference** if all three intervals lie within $\pm5\%$;
**inconclusive** otherwise. The 5% margin is a judgement, not a physical constant.
Pass limits for each earlier phase were also written before running that phase.

### 11.2 Software and hardware

Python 3.13, PyTorch 2.15.0, Qiskit 2.6.3, Qiskit Aer 0.18.4 (statevector, double precision), Qiskit Machine Learning 0.9.1 (cross-check only), NumPy 2.5.3, SciPy 1.18.1. All runs used a 2-core CPU in a cloud container
without a GPU; two runs shared the cores at one thread each. No quantum hardware was used.

### 11.3 Reproducibility

Every script, configuration, unit test (@@NTESTS@@ at the time of writing), pass-limit document, per-run result file and the commands to regenerate the data, train and analyse are in the repository (`README.md`, `docs/REPRODUCE.md`).
Data generation is deterministic from seeds (hash-checked). Training uses fixed seeds, but results can differ in the last digits across machines and library versions. A summary of the reproduction check is in `docs/phase8_audit.md`.

### 11.4 Use of AI assistance

The code, tests, experiment design and this draft were produced in dialogue with an AI model (Claude, Anthropic) at the direction of the project owner. The owner is responsible for understanding, running and verifying the work before relying on it or submitting it anywhere.

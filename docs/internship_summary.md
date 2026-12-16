# Project summary for internship applications (draft; edit to match what you actually did)

**Hybrid quantum–classical Fourier Neural Operator for 2D shallow-water dynamics (undergraduate research project).**
I built and tested a reproducible pipeline that compares a classical Fourier Neural Operator with versions that include a small
four-qubit Qiskit circuit (run on a simulator), for predicting 2D shallow-water flow. The pipeline has a finite-volume
solver validated against exact and linear solutions, a generated dataset, a PyTorch FNO, a differentiable Qiskit circuit
with checked gradients, and two pre-specified experiments (smooth data: 5 models, 6 seeds; harder data with steepening waves, after a pilot on separate seeds: 4 models, 8 seeds; paired statistics with multiple-comparison
correction). Result: no measurable accuracy difference between the quantum branch and classical controls in either experiment (about 0.81% and 1.39% one-step error respectively, intervals within about ±0.5% in the second), at about 2.6× the training cost on the simulator. I report this as a null result; no quantum
advantage or hardware claim is made. I also kept my earlier advection–diffusion/Burgers experiments (also a null result) as a separate archived version.

**Honest scope notes (keep these when you talk about it):**
- The code, tests and first drafts were produced with an AI assistant (Claude) under my direction. Before using this in an application, make sure you can explain: the shallow-water equations and the solver scheme, what an FNO does, how the circuit encodes inputs and how the parameter-shift gradient works, why the controls exist, and why the result is a null result.
- The work is a small simulation study on an easy problem with a reduced training budget, not a state-of-the-art model or a publication.
- Do not say you ran on quantum hardware, found quantum advantage, or that this was submitted/accepted anywhere.

Skills it can honestly support (only if you can demonstrate them): PyTorch, numerical PDE solvers, neural operators, Qiskit and Aer, experiment design, statistics, testing and reproducibility.

"""Sample predictions (first test sample, seed 0). Run after experiment.py and burgers.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import burgers
from data import make_dataset
from models import FNO2d

Path("figures").mkdir(exist_ok=True)


def predict(model, path, x):
    model.load_state_dict(torch.load(path))
    model.eval()
    with torch.no_grad():
        return model(x)


# 2D advection-diffusion
x, y = make_dataset(200, seed=2)
x, y = x[:1], y[:1]
pred = predict(FNO2d("phqfno"), "results/runs/phqfno_0.pth", x)[0, 0]
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4), layout="constrained")
vmax = float(max(x[0, 0].max(), y.max()))
for a, img, title in zip(ax, [x[0, 0], y[0, 0], pred], ["Input (t=0)", "True (t=1)", "Predicted (t=1)"]):
    shown = a.imshow(img, vmin=0, vmax=vmax)
    a.set_title(title)
fig.colorbar(shown, ax=ax[:3].tolist(), shrink=0.8)
err = ax[3].imshow((pred - y[0, 0]).abs(), cmap="magma")
ax[3].set_title("Absolute error (own scale)")
fig.colorbar(err, ax=ax[3], shrink=0.8)
for a in ax:
    a.axis("off")
fig.savefig("figures/sample_advection.png", dpi=150)

# 1D Burgers
x, y = burgers.make_dataset(200, seed=2)
x, y = x[:1], y[:1]
pred = predict(burgers.FNO1d("phqfno"), "results_burgers/runs/phqfno_0.pth", x)[0, 0]
grid = torch.arange(x.shape[-1]) / x.shape[-1]
fig, ax = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True, height_ratios=[3, 1], layout="constrained")
ax[0].plot(grid, x[0, 0], color="gray", label="Input (t=0)")
ax[0].plot(grid, y[0, 0], color="black", lw=2.5, label="True (t=1)")
ax[0].plot(grid, pred, color="orange", ls="--", label="Predicted (t=1)")
ax[0].set_ylabel("u")
ax[0].legend()
ax[1].plot(grid, (pred - y[0, 0]).abs(), color="firebrick")
ax[1].set_ylabel("|error|")
ax[1].set_xlabel("x")
fig.savefig("figures/sample_burgers.png", dpi=150)
print("saved figures/")

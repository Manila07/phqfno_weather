"""Losses, training loop and checkpoints (shared by all models in later phases)."""
import time

import torch

from .hybrid import make_model


def rel_l2(pred, true):
    """Relative L2 error per sample over all non-batch dimensions."""
    dims = tuple(range(1, true.ndim))
    return torch.linalg.vector_norm(pred - true, dim=dims) / torch.linalg.vector_norm(true, dim=dims)


def loss_fn(model, x, y):
    """Mean relative L2 in normalised variables, so h, u and v carry similar weight."""
    return rel_l2(model.normalise(model(x)), model.normalise(y)).mean()


@torch.no_grad()
def evaluate_loss(model, x, y, batch=50):
    model.eval()
    total = sum(loss_fn(model, a, b).item() * len(a) for a, b in zip(x.split(batch), y.split(batch)))
    return total / len(x)


def channel_scales(x_train):
    """Normalisation from TRAINING inputs only."""
    z = x_train - torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1)
    return z.pow(2).mean(dim=(0, 2, 3)).sqrt().tolist()


def build_model(cfg, scale, kind="fno"):
    return make_model(kind, cfg, scale)


def save_checkpoint(path, model, cfg, scale, info):
    torch.save({"state": model.state_dict(), "config": cfg, "scale": list(scale), "info": info,
                "kind": getattr(model, "kind", "fno")}, path)


def load_checkpoint(path):
    ck = torch.load(path, weights_only=True)
    model = build_model(ck["config"], ck["scale"], ck.get("kind", "fno"))
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck


def fit(model, train, val, cfg, seed, checkpoint, scale, log=print):
    x, y = train
    shuffle = torch.Generator().manual_seed(1000 + seed)
    mult = cfg.get("core_lr_mult", 1.0)  # learning-rate multiplier for the branch core only (1 = ordinary training)
    core = [p for n, p in model.named_parameters() if n.startswith("core.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("core.")]
    groups = [{"params": rest, "lr": cfg["lr"]}] + ([{"params": core, "lr": cfg["lr"] * mult}] if core else [])
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    history, best = [], float("inf")
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(x), generator=shuffle).split(cfg["batch"]):
            loss = loss_fn(model, x[idx], y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        val_loss = evaluate_loss(model, *val)
        history.append({"epoch": epoch, "train": total / len(x), "val": val_loss})
        if val_loss < best:
            best = val_loss
            save_checkpoint(checkpoint, model, cfg, scale, {"seed": seed, "epoch": epoch, "val": val_loss})
        log(f"seed {seed} epoch {epoch:2d} train {total / len(x):.4f} val {val_loss:.4f}")
    return history, time.time() - start

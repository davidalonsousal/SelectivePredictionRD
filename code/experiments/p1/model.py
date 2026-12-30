"""Entrenamiento ordinal MIL, calibración e inferencia por partición."""
import json
import os
import time

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit
from torch import nn

from cohort import SEED, atomic, save_csv
from features import WIDTH, choose

EPOCHS = 18
PATIENCE = 5


class MIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.v = nn.Linear(WIDTH, 4 * 256, bias=False)
        self.u = nn.Linear(WIDTH, 4 * 256, bias=False)
        self.att = nn.Parameter(torch.empty(4, 256))
        nn.init.xavier_uniform_(self.att)
        self.head = nn.Sequential(nn.Linear(WIDTH * 4, 512), nn.LayerNorm(512), nn.ReLU(),
                                  nn.Dropout(.3), nn.Linear(512, 256), nn.LayerNorm(256),
                                  nn.ReLU(), nn.Dropout(.3), nn.Linear(256, 1))
        self.register_buffer("thresholds", torch.tensor([-1.5, -.5, .5, 1.5]))

    def forward(self, bags, mask):
        z = (self.v(bags).tanh() * self.u(bags).sigmoid()).unflatten(-1, (4, 256))
        scores = (z * self.att).sum(-1).masked_fill(~mask[:, :, None], -torch.inf)
        summary = torch.bmm(scores.softmax(1).transpose(1, 2), bags)
        return self.head(summary.flatten(1)).squeeze(-1)


def class_probs(z, t, xp):
    if xp is torch:
        c = (t - z[..., None]).sigmoid()
        return torch.cat((c[..., :1], c.diff(dim=-1), 1 - c[..., -1:]), dim=-1)
    c = expit(t - z[..., None])
    return np.concatenate((c[..., :1], np.diff(c, axis=-1), 1 - c[..., -1:]), axis=-1)


def batch(output, ids, device):
    bags = []
    for i in ids:
        with np.load(output / "bags" / f"{i:05d}.npz") as saved:
            bags.append(saved["x"])
    size = max(len(x) for x in bags)
    x = np.zeros((len(ids), size, WIDTH), dtype=np.float32)
    mask = np.zeros((len(ids), size), dtype=bool)
    for j, b in enumerate(bags):
        x[j, :len(b)] = b
        mask[j, :len(b)] = True
    return torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device)


def predict(net, indices, output, device, width):
    net.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(indices), width):
            ids = indices[start:start + width]
            result.extend(net(*batch(output, ids, device)).cpu().numpy())
    return np.array(result, dtype=float)


def fit_member(output, split, y, device, outer, member, epochs):
    path = output / "models" / f"outer{outer}_member{member}.pt"
    seed = SEED + outer * 10 + member
    torch.manual_seed(seed)
    net = MIL().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
    train, val = np.array(split["train"]), np.array(split["validation"])
    width = 8
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        width = saved["batch"]
    else:
        saved = {"epoch": 0, "best_loss": float("inf"), "stale": 0, "batch": width, "done": False}
    while not saved["done"] and saved["epoch"] < epochs:
        epoch = saved["epoch"]
        torch.manual_seed(seed * 100 + epoch)
        order = np.random.default_rng(seed * 100 + epoch).permutation(train)
        net.train()
        last_progress = time.monotonic()
        for start in range(0, len(order), 16):
            effective = order[start:start + 16]
            while True:
                try:
                    opt.zero_grad(set_to_none=True)
                    for j in range(0, len(effective), width):
                        ids = effective[j:j + width]
                        targets = torch.tensor(y[ids], device=device)
                        p = class_probs(net(*batch(output, ids, device)), net.thresholds, torch)
                        p_true = p.gather(1, targets[:, None]).clamp_min(1e-7)
                        loss = -((1 - p_true) * p_true.log()).sum() / len(effective)
                        loss.backward()
                    break
                except torch.cuda.OutOfMemoryError:
                    if width == 1:
                        raise
                    width //= 2
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    print(f"VRAM: microlote reducido a {width}", flush=True)
            opt.step()
            if time.monotonic() - last_progress >= 120:
                print(f"Externa {outer} modelo {member} época {epoch + 1}: "
                      f"{start + len(effective)}/{len(order)} informes", flush=True)
                last_progress = time.monotonic()
        t = net.thresholds.detach().cpu().numpy()
        p_val = class_probs(predict(net, val, output, device, width), t, np)
        nll = float(-np.log(p_val[np.arange(len(val)), y[val]].clip(1e-12)).mean())
        if not np.isfinite(nll):
            raise RuntimeError("Pérdida de validación no finita")
        if nll < saved["best_loss"]:
            saved.update(best_loss=nll, stale=0, best={k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        else:
            saved["stale"] += 1
        saved.update(epoch=epoch + 1, model=net.state_dict(), opt=opt.state_dict(), batch=width,
                     done=epoch + 1 == epochs or saved["stale"] >= PATIENCE)
        atomic(path, lambda p: torch.save(saved, p))
        print(f"Externa {outer} modelo {member} época {epoch + 1}/{epochs} NLL={nll:.5f}", flush=True)
    net.load_state_dict(saved["best"])
    return net, width


def run_models(output, reports, plan, epochs=EPOCHS):
    device = choose("cpu", os.environ.get("P1_DEVICE", "auto"))
    print(f"Entrenamiento MIL en {device} con PyTorch {torch.__version__}", flush=True)
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    y = np.array([int(r["grade"]) - 1 for r in reports])
    all_test = []
    for outer, spec in enumerate(plan):
        target = output / "predictions" / f"outer{outer}.csv"
        calib, test = np.array(spec["calibration"]), np.array(spec["test"])
        if target.is_file():
            import csv
            with target.open(newline="") as f:
                all_test.extend(csv.DictReader(f))
            continue
        prob_cal, prob_test, component = [], [], []
        for m, split in enumerate(spec["members"]):
            net, width = fit_member(output, split, y, device, outer, m, epochs)
            z_cal = predict(net, calib, output, device, width)
            z_test = predict(net, test, output, device, width)
            threshold = net.thresholds.cpu().numpy()
            def loss(log_temp):
                temp = np.exp(log_temp)
                p = class_probs(z_cal / temp, threshold / temp, np)
                return -np.log(p[np.arange(len(calib)), y[calib]].clip(1e-12)).mean()
            opt = minimize_scalar(loss, bounds=(-2.3, 2.3), method="bounded")
            if not opt.success:
                raise RuntimeError("No convergió la calibración de temperatura")
            temp = float(np.exp(opt.x))
            prob_cal.append(class_probs(z_cal / temp, threshold / temp, np))
            prob_test.append(class_probs(z_test / temp, threshold / temp, np))
            component.append((z_test, temp, threshold))
        def score(prob):
            prob = np.array(prob)
            mean = prob.mean(axis=0)
            pred = mean.argmax(axis=1)
            expected = prob @ np.arange(1, 6)
            return mean, pred, expected.std(axis=0), 1 - mean[np.arange(len(pred)), pred]
        _, _, d_cal, _ = score(prob_cal)
        p, pred, d_test, conf = score(prob_test)
        if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1.):
            raise ValueError("Probabilidades externas inválidas")
        fits = np.sort([-float(reports[i]["fit_median"]) for i in calib if reports[i]["fit_median"] != ""])
        rows = []
        for pos, i in enumerate(test):
            r = reports[i]
            fit = r["fit_median"]
            blend = None
            if fit != "" and len(fits):
                blend = float((np.searchsorted(np.sort(d_cal), d_test[pos], side="right") / len(d_cal)
                               + np.searchsorted(fits, -float(fit), side="right") / len(fits)) / 2)
            row = {**r, "outer": outer, "pred": int(pred[pos] + 1), "disagreement": d_test[pos],
                   "confidence_uncertainty": conf[pos], "blend": blend,
                   "entropy": -float((p[pos] * np.log(p[pos].clip(1e-12))).sum() / np.log(5))}
            row.update({f"p{g+1}": p[pos, g] for g in range(5)})
            for m, (z_test, temp, threshold) in enumerate(component):
                row.update({f"model{m}_logit": z_test[pos], f"model{m}_temp": temp,
                            f"model{m}_thresholds": json.dumps(threshold.tolist())})
                row.update({f"model{m}_p{g+1}": prob_test[m][pos, g] for g in range(5)})
            rows.append(row)
        save_csv(target, rows)
        all_test.extend(rows)
    if len(all_test) != len(reports) or len({r["report"] for r in all_test}) != len(reports):
        raise ValueError("Predicciones externas incompletas o duplicadas")
    save_csv(output / "predictions.csv", all_test)

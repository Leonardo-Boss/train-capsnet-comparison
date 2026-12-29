#!/usr/bin/env python3
"""Generate the 504 retraining configs with the Bayes (TPE) winners.

Source of hyperparameters: resultados/results-2/REPORT.md, method=bayes
(24 trials x 30 epochs at f=0.33/standard; winner retrained 2 seeds x 100 ep).
The chosen hyperparameters per (arch, dataset) cell are embedded below, so
this script is self-contained and can be re-run on the Windows server to
regenerate configs/ identically.

Matrix: 4 archs x 2 datasets x 3 augs x 7 fractions x 3 seeds = 504 runs,
100 epochs each. Only the tuned fields differ from templates/ (which are the
original <arch>_<dataset>_none_1_1.yaml templates): arch/loss/data settings.

Windows adjustments (applied here, so configs/ is server-ready as generated):
  - data_dir: ../data/ (CIFAR, parent of cifar-10-batches-py) and
    ../data/D-Fire/ (D-Fire root), forward slashes.
  - num_workers: 2 for every loader (templates were inconsistent: 1 or 6).
"""
import argparse
import copy
import csv
from pathlib import Path

import yaml

ARCHS = ("ecaps", "resnet18", "mobilenetv3", "deit_tiny")
DATASETS = ("cifar_10", "dfire")
AUGS = ("none", "standard", "strong")
FRACS = (0.01, 0.05, 0.1, 0.2, 0.33, 0.66, 1)
SEEDS = (1, 2, 3)
EPOCHS = 100
NUM_WORKERS = 2
DATA_DIR = {"cifar_10": "../data/", "dfire": "../data/D-Fire/"}

# Bayes winners from resultados/results-2/REPORT.md (best_params strings).
# Keys absent for a cell are not tuned for that model.
BAYES = {
    ("deit_tiny", "cifar_10"): dict(
        lr=0.000461, weight_decay=0.0005488, gamma=0.98, warmup_frac=0.1,
        drop_path_rate=0, label_smoothing=0),
    ("deit_tiny", "dfire"): dict(
        lr=0.0001779, weight_decay=0.0007518, gamma=0.97, warmup_frac=0.1,
        drop_path_rate=0, label_smoothing=0),
    ("ecaps", "cifar_10"): dict(
        lr=0.003743, weight_decay=4.148e-05, gamma=0.99, warmup_frac=0.1,
        recon_factor=0.01986),
    ("ecaps", "dfire"): dict(
        lr=0.004503, weight_decay=2.116e-05, gamma=0.99, warmup_frac=0,
        recon_factor=0.05292),
    ("mobilenetv3", "cifar_10"): dict(
        lr=0.002183, weight_decay=0.01868, gamma=0.98, warmup_frac=0.05,
        drop_rate=0, label_smoothing=0),
    ("mobilenetv3", "dfire"): dict(
        lr=0.001485, weight_decay=0.001147, gamma=0.98, warmup_frac=0.1,
        drop_rate=0, label_smoothing=0.1),
    ("resnet18", "cifar_10"): dict(
        lr=0.001272, weight_decay=0.0004131, gamma=0.99, warmup_frac=0.1,
        label_smoothing=0.1),
    ("resnet18", "dfire"): dict(
        lr=0.0007337, weight_decay=0.01704, gamma=0.99, warmup_frac=0.1,
        label_smoothing=0.1),
}


def warmup_epochs(frac, epochs):
    return 0 if frac == 0 else max(1, round(frac * epochs))


def apply_hp(cfg, hp):
    cfg["optimizer"] = {"type": "AdamW", "args": {
        "lr": hp["lr"], "weight_decay": hp["weight_decay"]}}
    cfg["lr_scheduler"] = {"type": "ExponentialLR",
                           "args": {"gamma": hp["gamma"]}}
    w = warmup_epochs(hp["warmup_frac"], EPOCHS)
    if w:
        cfg["lr_scheduler"]["warmup_epochs"] = w
    if "recon_factor" in hp:
        cfg["loss"]["args"]["recon_factor"] = hp["recon_factor"]
    if "label_smoothing" in hp:
        cfg["loss"]["args"]["label_smoothing"] = hp["label_smoothing"]
    for key in ("drop_rate", "drop_path_rate"):
        if key in hp:
            cfg["arch"]["args"][key] = hp[key]
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", default="templates")
    ap.add_argument("--out", default="configs")
    a = ap.parse_args()

    tpl_dir, out_dir = Path(a.templates), Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, written = [], 0
    for ds in DATASETS:
        for arch in ARCHS:
            tpl_p = tpl_dir / f"{arch}_{ds}_none_1_1.yaml"
            if not tpl_p.exists():
                raise SystemExit(f"missing {tpl_p}")
            tpl = yaml.safe_load(open(tpl_p))
            hp = BAYES[(arch, ds)]
            name = tpl["main"]["name"]
            rows.append({"arch": arch, "dataset": ds, **hp,
                         "warmup_epochs": warmup_epochs(hp["warmup_frac"], EPOCHS),
                         "source": "resultados/results-2 bayes"})
            for aug in AUGS:
                for frac in FRACS:
                    for seed in SEEDS:
                        cfg = apply_hp(copy.deepcopy(tpl), hp)
                        cfg["main"]["seed"] = seed
                        dl = cfg["data_loader"]["args"]
                        dl["augmentation"], dl["data_fraction"] = aug, frac
                        dl["data_dir"] = DATA_DIR[ds]
                        dl["num_workers"] = NUM_WORKERS
                        cfg["trainer"]["epochs"] = EPOCHS
                        run_id = f"{name}_{aug}_{frac:g}_{seed}"
                        (out_dir / f"{run_id}.yaml").write_text(
                            yaml.safe_dump(cfg, sort_keys=False))
                        written += 1
            print(f"{arch:12s} {ds:9s} lr={hp['lr']:g} wd={hp['weight_decay']:g} "
                  f"gamma={hp['gamma']:g} warmup={warmup_epochs(hp['warmup_frac'], EPOCHS)}ep")

    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with open("hyperparameters.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"{written} configs written to {out_dir}/ (+ hyperparameters.csv)")


if __name__ == "__main__":
    main()

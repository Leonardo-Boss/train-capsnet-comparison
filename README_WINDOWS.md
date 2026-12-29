# Retraining on the Windows server

Full-grid retraining (504 runs, 100 epochs each) with the Bayes/TPE
hyperparameter winners from `resultados/results-2/REPORT.md`.
Per-cell values: `hyperparameters.csv` (generator: `make_configs.py`).

## Datasets: reused from the HBO run, downloaded if missing

Datasets are **not** in git (`.gitignore` at the repo root and in this
folder). Configs point at `../data/` relative to `retrain-2026\`
(`../data/` for CIFAR-10, `../data/D-Fire/` for D-Fire), and
`run_all.ps1` resolves them in this order, per dataset:

1. Already at `..\data\<dataset>` — used as-is.
2. Found in a reuse candidate — a **junction** `..\data\<dataset>` →
   candidate is created (no 3 GB copy), candidates in order:
   `-DataDir <path>`, `$env:RETRAIN_DATA_DIR`, the HBO run's data at
   `C:\Research\hbo-comparison-main\hbo-comparison-main\data`
   (`-HboDataDir` to override), `..\hbo-comparison-main\hbo-comparison-main\data`.
3. Otherwise **downloaded** with the same URLs as
   `models/download-datasets.sh`: CIFAR-10 from
   `cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz` (~170 MB) and D-Fire
   from Kaggle `sayedgamal99/smoke-fire-detection-yolo` (~3 GB), extracted
   into `..\data\`. Pass `-NoDownload` to fail instead of downloading.

So on the advisor's server (HBO data still present) nothing is copied or
fetched; on a fresh machine the first run downloads both datasets.
`num_workers` is 2 in every config.

## Environment

Reuse the venv/conda env from the HPO run if it is still on the server
(Python 3.12 + CUDA torch were used for `resultados/results-2`; see
`meta_*.json` there). Otherwise create one:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Smoke test (one run, ~1 epoch path via the smallest cell)

```powershell
python train.py -c configs\ecaps_cifar_10_none_0.01_1.yaml -i smoke_ecaps
```

Then interrupt it (Ctrl+C) once training is visibly running and delete
`saved\models\ecaps_cifar_10\smoke_ecaps` so a stale checkpoint cannot be
resumed by the real run of the same run-id.

## Full run

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

One script, three phases:

1. **Preflight checks** (fails fast, before training): configs present,
   python imports (`torch/timm/cv2/...`), CUDA available, datasets
   resolved (reused from the HBO run via junction, or downloaded — see
   above), free disk space. Errors are printed and nothing runs.
   `-AllowCpu` overrides the CUDA check, `-NoDownload` disables fetching.
2. **Plan + estimate**: prints how many runs match, how many are already
   complete, and an estimated total time (from the server timings in
   `resultados/results-2`, scaled by data fraction; ~9–10 days for the
   full grid on that GPU — the live ETA quickly recalibrates this).
3. **Run loop**: sequential, with a `Write-Progress` bar weighted by
   estimated run time (not just run count), per-run status line
   `[done/total] <run_id> | remaining ~… | elapsed …`, and the same info
   in `progress.txt`. Log: `train_final.log`; per-run outputs under
   `saved\models\<model>\<run_id>\`, logs under `saved\log\...`.

Behaviour notes:

- Already-finished runs (metrics reach epoch 100 + `model_best.pth`) are
  **skipped**; use `-NoSkipCompleted` to redo everything. Interrupted runs
  resume from their latest checkpoint (train.py behaviour).
- A failed run is logged, skipped, listed in `failed.txt` at the end, and
  the script exits 1. Fix the cause and relaunch — completed runs are
  skipped automatically.
- Subset: `.\run_all.ps1 -Filter deit_tiny_dfire*` (63 runs).
  Other options: `-Python C:\path\to\python.exe`.

## Regenerating configs

`python make_configs.py` rewrites `configs\` (504 YAMLs) and
`hyperparameters.csv` from `templates\` + the embedded Bayes table.
No Linux-only paths are used.

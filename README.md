# Car_Former

Robustness of transformer-based ego-trajectory prediction to noisy perception inputs on **nuScenes**.

Given the ego vehicle's recent motion and the surrounding detected objects, a model predicts the ego trajectory for the next 3 s. This repo asks: *how much does a model that reads object tokens degrade when the detections are corrupted (position jitter, missed objects, false objects), and does noise-aware training help?*

## Models

| ID | Model | Inputs | Training |
|----|-------|--------|----------|
| `CV_baseline` | Constant velocity | ego | none (reference) |
| `A_ego_mlp` | 3-layer MLP | ego history only | clean |
| `B_obj_tf_clean` | Transformer encoder (ego token + object tokens, 4 layers, d=128) | ego + objects | clean |
| `C_obj_tf_noisy` | Same architecture as B | ego + objects | **noise-aware** (random jitter / dropout / false positives per sample) |

All trainable models use the same optimiser, schedule, and model-selection rule (mean of clean and mid-level-noise validation L2), so differences come from the inputs and the training noise only.

## Setup

- 3 past steps in, 6 future steps out (3 s at 2 Hz), up to 48 objects within 50 m.
- Splits: official nuScenes scene splits when available (official val → test; 10% of train scenes → val), otherwise a seeded 70/10/20 scene split.
- 5 seeds (0–4), 60 epochs, batch 256, AdamW (lr 5e-4, weight decay 1e-2), OneCycle schedule.

## Noise protocol (test time)

Four protocols × four severity levels, 3 random draws each. Draws are seeded, so all models see identical corruptions (paired comparison).

| Protocol | Levels 1–4 |
|----------|-----------|
| `jitter` | σ = 0.25, 0.5, 1.0, 2.0 m on position (scaled versions on heading and velocity) |
| `dropout` | miss probability 0.1, 0.2, 0.3, 0.5 |
| `false_pos` | 1, 2, 4, 8 hallucinated objects |
| `combined` | all three at the same level index |

## Metrics

L2 error at 1/2/3 s and their average, `L2_avg_cum` (ST-P3 style), ADE, FDE, and collision rate (CR) at 1/2/3 s and average. Collisions are computed against **ground-truth** future object boxes, never the noisy input. The collision rate of the logged human trajectory is reported as a reference floor.

## Repository layout

```
cell1_setup_data.py   Config, nuScenes metadata -> cached tensors, models, noise protocol, metrics
cell2_train.py        Training of A, B, C (resumable; saves last.pt, best.pt, history.csv, DONE.json)
cell3_eval_zip.py     Test evaluation, tables, figures, results_bundle.zip
run_all.py            Runs the three cells in order in one shared namespace (for scripts / local use)
requirements.txt
```

The three files are written as **notebook cells that share one global namespace**, so they must run in order in the same session. Do not run `cell2_train.py` or `cell3_eval_zip.py` on their own.

## Data

Download nuScenes (full dataset, `v1.0-trainval`, or `v1.0-mini` for a quick test) from <https://www.nuscenes.org/nuscenes>. Only the metadata JSON files are used (`scene`, `sample`, `sample_data`, `sensor`, `calibrated_sensor`, `ego_pose`, annotations); no images or LiDAR are read. nuScenes has its own terms of use, and the data is not included here.

The official split lists are fetched from the nuScenes devkit on GitHub at runtime, so internet access is needed for them. If the fetch fails, the code falls back to a random scene split and logs it.

## Usage

### Kaggle (original setup)

1. Add the nuScenes dataset as a notebook input and set `NUSC_ROOT` in `cell1_setup_data.py` to the folder containing `v1.0-trainval/`.
2. Paste each file into its own notebook cell (or use `run_all.py`) and run Cell 1, Cell 2, Cell 3 in order.
3. Download `results_bundle.zip` from `/kaggle/working`.

For a smoke test, set `NUSC_VERSION = "v1.0-mini"` and reduce `EPOCHS` and `SEEDS`.

### Resuming after the 12 h Kaggle limit

Training stops cleanly at `TIME_BUDGET_H` (default 11 h) and keeps `last.pt`. Save the notebook version, attach its output as an input to a new session, set `RESUME_DIR` in Cell 1 to that folder (it must contain `runs/`, `cache/`, `logs/`), and re-run. Finished runs are skipped; interrupted runs continue from the last epoch.

### Local

```bash
pip install -r requirements.txt
# edit NUSC_ROOT and WORK in cell1_setup_data.py first
python run_all.py
```

`NUSC_ROOT` and `WORK` default to Kaggle paths, so they must be changed for local use.

## Outputs

Written to `WORK/results/` and bundled into `results_bundle.zip`:

- `table1_clean_performance`, `table2_robustness`, `table3_mean_L2_over_levels` (`.csv` and `.tex`)
- `table4_paired_ttests.csv` (paired t-tests over seeds: B vs C, A vs C, A vs B)
- `table5_model_cost.csv` (parameters, latency)
- `all_results_raw.csv`, `aggregated_mean_std.csv`, `run_summary.csv`, `gt_reference_collision.json`
- `fig_robustness_curves`, `fig_clean_L2_by_horizon`, `fig_training_curves` (`.png` and `.pdf`)
- `config_and_env.json`, logs, per-run histories (and checkpoints if `INCLUDE_CKPTS_IN_ZIP = True`)

## Results

_Add your final tables and figures here after the full run._

## License

Code is released under the MIT License (see `LICENSE`). nuScenes data is subject to its own license.

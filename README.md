# Car_Former

Code and results for **“Robustness of an Object-Token Transformer Planner to Perception Noise: A Controlled Open-Loop Study on nuScenes”** (Syed Azmul Hasan, Redoy Pall, Mohammad Farhad Bulbul).

Given the ego vehicle’s past motion and a list of nearby objects, a model predicts the ego trajectory for the next 3 s. We measure how planning changes when the object list is corrupted, and what noise-aware training adds beyond generic regularization.

The repository name reflects the CarFormer-inspired starting point. The models are PlanT-style transformers over exact object attributes and use no slots.

**Scope:** inputs are nuScenes annotations with synthetic errors, not detector outputs. Evaluation is open-loop.

## Models

| Paper name | Code name | Training |
|---|---|---|
| CV | `CV_baseline` | none |
| Ego-MLP | `A_ego_mlp` | clean |
| Obj-TF | `B2_obj_tf_clean` | clean |
| Obj-TF-I | `C2_obj_tf_indep` | independent noise |
| Obj-TF-T | `T2_obj_tf_temporal` | temporal noise |
| Rel-TF | `RT2_rel_tf_temporal` | temporal noise |
| Rel-TF-Z | `Z2_relzero_temporal` | temporal noise |
| DeepSets | `D2_deepsets_clean` | clean |
| DeepSets-T | `D2_deepsets_temporal` | temporal noise |
| Ego-MLP-L | `A2_ego_mlp_large` | clean |
| Obj-TF-M | `B3_obj_tf_tokmask` | clean, token masking |
| Obj-TF-W10 | `B4_obj_tf_wd10` | clean, weight decay ×10 |
| Obj-TF-W100 | `B4_obj_tf_wd100` | clean, weight decay ×100 |

## Main results (clean test input, mean of 5 seeds)

| Model | L2 avg (m) | Collision rate (%) |
|---|---|---|
| CV | 1.571 | 2.10 |
| Ego-MLP | 1.295 | 1.77 |
| Obj-TF | 1.202 | 3.14 |
| Obj-TF-I | 1.157 | 1.82 |
| Obj-TF-T | 1.157 | 1.96 |

The size-matched Ego-MLP-L reaches 1.216 m, so most of the gain over the small Ego-MLP comes from model capacity. See the paper for intervals and significance tests.

## Code

The paper uses these files:

| File | Purpose |
|---|---|
| `cell1_setup_data.py` | Configuration, data caching, base models |
| `cell6_v3_data_observation.py` | Past-only inputs, official split, noise model, unit tests |
| `cell7_v3_models_training.py` | Models and training |
| `cell8_v3_evaluation.py` | Evaluation, hierarchical bootstrap, tables and figures |
| `cell9_v3_sensitivity_audit.py` | Sensitivity analysis and audit |
| `cell10_reviewer_extensions.py` | Extra failure modes, control models, permutation tests |

`cell2`–`cell5`, `run_all.py` and `extra/` belong to an earlier version of the study and are **not** used for the paper.

## How to run

The files are notebook cells that share one namespace. Run them **in the same session**, in this order:

**1 → 6 → 7 → 8 → 9 → 10**

`run_all.py` does not run this sequence.

### Setup

1. Download nuScenes `v1.0-trainval` metadata from <https://www.nuscenes.org/nuscenes> (registration required). No images or LiDAR are needed.
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   pip install --no-deps nuscenes-devkit
   ```
3. In `cell1_setup_data.py`, set `NUSC_ROOT` and `WORK` to your own paths.
4. In `cell6_v3_data_observation.py`, set `RESUME_DIR_V3 = None` for a fresh run.
5. In `cell7_v3_models_training.py`, set `DEFINE_ONLY_V3 = False` to train the models.

Paste each file into its own notebook cell. Lines starting with `!` are notebook commands.

### Resuming

Training stops before the time limit set by `TIME_BUDGET_H`. To continue, set `RESUME_DIR_V3` to the previous output folder and run the cells again.

## Environment

Python 3.13, PyTorch 2.11.0, CUDA 13.0, one NVIDIA Tesla T4 (Kaggle). Training the 40 main runs takes about 2 h and their evaluation about 1 h.

## Results files

In `results/`:

| File | Content |
|---|---|
| `results_per_model_seed.csv` | Main models, per seed and condition |
| `results_aggregated.csv` | Main models, mean and std |
| `paired_comparisons.csv` | Paired differences |
| `permutation_tests.csv` | Permutation tests with Holm correction |
| `model_confidence_intervals.csv` | Bootstrap intervals |
| `sensitivity.csv` | Noise-parameter sensitivity |
| `extra_conditions.csv` | Additional failure modes |
| `dropout_grid.csv` | Dense missed-detection grid |
| `ego_fallback.csv` | Empty object list |
| `scenario_breakdown.csv` | Results by driving scenario |
| `audit_report.json` | Automated pipeline checks |

Other files in `results/` come from the earlier version of the study.

## License

Code is released under the MIT License (see `LICENSE`). nuScenes data is not included and has its own non-commercial license.

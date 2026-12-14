# =====================================================================
# CELL 3 — Test-set evaluation (clean + 4 noise protocols x 4 levels), tables, figures, ZIP bundle
# Uses best.pt of every run. Works with partial results (runs without best.pt are skipped).
# =====================================================================
import zipfile, datetime
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sps

TEST = SPLITS["test"]; MET = ["L2_1s", "L2_2s", "L2_3s", "L2_avg", "L2_avg_cum", "ADE", "FDE", "CR_1s", "CR_2s", "CR_3s", "CR_avg"]
ALL_MODELS = list(MODEL_SPECS.keys()); LEVELS = [1, 2, 3, 4]

def load_run(name, seed):
    spec = MODEL_SPECS[name]; m = spec["build"]().to(DEVICE)
    if spec["trainable"]:
        f = RUNS/f"{name}_s{seed}"/"best.pt"
        if not f.exists(): return None
        m.load_state_dict(torch.load(f, map_location=DEVICE, weights_only=False)["model"])
    return m.eval()

rows, run_info = [], []
for name in ALL_MODELS:
    for seed in (SEEDS if MODEL_SPECS[name]["trainable"] else [0]):
        m = load_run(name, seed)
        if m is None: log(f"skip {name} s{seed} (no checkpoint)"); continue
        done = (RUNS/f"{name}_s{seed}"/"DONE.json").exists() or not MODEL_SPECS[name]["trainable"]
        bep = torch.load(RUNS/f"{name}_s{seed}"/"best.pt", map_location="cpu", weights_only=False)["epoch"] + 1 if MODEL_SPECS[name]["trainable"] else 0
        run_info.append(dict(model=name, seed=seed, complete=done, best_epoch=bep, params=count_params(m)))
        clean = evaluate(m, TEST, "clean"); rows.append(dict(model=name, seed=seed, noise="clean", level=0, draw=0, **clean))
        for kind in KINDS:
            for li in LEVELS:
                if not MODEL_SPECS[name]["uses_objs"]:      # ignores objects -> noise cannot change the output
                    rows += [dict(model=name, seed=seed, noise=kind, level=li, draw=d, **clean) for d in range(N_NOISE_DRAWS)]
                else:
                    rows += [dict(model=name, seed=seed, noise=kind, level=li, draw=d, **evaluate(m, TEST, kind, li, d)) for d in range(N_NOISE_DRAWS)]
        log(f"evaluated {name} s{seed}: clean L2_avg={clean['L2_avg']:.3f} CR_avg={clean['CR_avg']:.3f}%")
df = pd.DataFrame(rows); df.to_csv(RESULTS/"all_results_raw.csv", index=False)
pd.DataFrame(run_info).to_csv(RESULTS/"run_summary.csv", index=False)

# ---- ground-truth reference (collision rate of the logged human trajectory = label/metric noise floor)
gt = collision_metrics(TEST["fut"], TEST["objf"], TEST["objv"], TEST["objs"], TEST["mask"])
gt_ref = {k: float(v.mean()) for k, v in gt.items()}; json.dump(gt_ref, open(RESULTS/"gt_reference_collision.json", "w"), indent=2)
log(f"GT-trajectory collision reference: {gt_ref}")

# ---- aggregate: average noise draws -> per-seed -> mean/std over seeds
per_seed = df.groupby(["model", "seed", "noise", "level"])[MET].mean().reset_index()
agg = per_seed.groupby(["model", "noise", "level"])[MET].agg(["mean", "std"]); agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.reset_index(); agg.to_csv(RESULTS/"aggregated_mean_std.csv", index=False)
def pm(x): return f"{x.mean():.3f} ± {x.std(ddof=1) if len(x) > 1 else 0:.3f}"

# Table 1: clean performance
t1 = per_seed[per_seed.noise == "clean"].groupby("model")[MET].agg(pm).reindex([m for m in ALL_MODELS if m in per_seed.model.unique()])
t1.to_csv(RESULTS/"table1_clean_performance.csv")

# Table 2: robustness (L2_avg and CR_avg at mid and max severity + relative degradation)
t2 = []
for model in t1.index:
    base = per_seed[(per_seed.model == model) & (per_seed.noise == "clean")].set_index("seed")["L2_avg"]
    for kind in KINDS:
        for li in (2, 4):
            s = per_seed[(per_seed.model == model) & (per_seed.noise == kind) & (per_seed.level == li)].set_index("seed")
            rel = (s["L2_avg"] - base.reindex(s.index))/base.reindex(s.index)*100
            t2.append(dict(model=model, noise=kind, level=li, L2_avg=pm(s["L2_avg"]), CR_avg=pm(s["CR_avg"]), L2_increase_pct=pm(rel)))
t2 = pd.DataFrame(t2); t2.to_csv(RESULTS/"table2_robustness.csv", index=False)

# Table 3: mean L2_avg over all levels per noise type (area-under-degradation-curve proxy)
auc = per_seed.groupby(["model", "seed", "noise"])["L2_avg"].mean().reset_index()
t3 = auc[auc.noise != "clean"].groupby(["model", "noise"])["L2_avg"].agg(pm).unstack("noise"); t3.to_csv(RESULTS/"table3_mean_L2_over_levels.csv")

# Table 4: paired t-tests over seeds (same noise draws for all models)
tests = []
for a, b in (("B_obj_tf_clean", "C_obj_tf_noisy"), ("A_ego_mlp", "C_obj_tf_noisy"), ("A_ego_mlp", "B_obj_tf_clean")):
    for kind in ["clean"] + KINDS:
        for li in ([0] if kind == "clean" else LEVELS):
            for met in ("L2_avg", "CR_avg"):
                sa = per_seed[(per_seed.model == a) & (per_seed.noise == kind) & (per_seed.level == li)].set_index("seed")[met]
                sb = per_seed[(per_seed.model == b) & (per_seed.noise == kind) & (per_seed.level == li)].set_index("seed")[met]
                common = sa.index.intersection(sb.index)
                if len(common) >= 3:
                    t, p = sps.ttest_rel(sa[common], sb[common])
                    tests.append(dict(model_a=a, model_b=b, noise=kind, level=li, metric=met, n_seeds=len(common),
                                      mean_a=sa[common].mean(), mean_b=sb[common].mean(), t=t, p_value=p))
pd.DataFrame(tests).to_csv(RESULTS/"table4_paired_ttests.csv", index=False)

# Table 5: model cost
lat = []
for name in ALL_MODELS:
    m = load_run(name, SEEDS[0] if MODEL_SPECS[name]["trainable"] else 0)
    if m is None: continue
    b = {k: TEST[k][:256] for k in ("ego", "objs", "mask")}
    with torch.no_grad():
        for _ in range(5): m(b["ego"], b["objs"], b["mask"])
        if DEVICE.type == "cuda": torch.cuda.synchronize()
        t = time.time()
        for _ in range(30): m(b["ego"], b["objs"], b["mask"])
        if DEVICE.type == "cuda": torch.cuda.synchronize()
    lat.append(dict(model=name, params=count_params(m), latency_ms_per_batch256=(time.time()-t)/30*1000))
pd.DataFrame(lat).to_csv(RESULTS/"table5_model_cost.csv", index=False)

# LaTeX versions (best effort)
for nm, tb in (("table1_clean_performance", t1.reset_index()), ("table2_robustness", t2), ("table3_mean_L2_over_levels", t3.reset_index())):
    try: open(RESULTS/f"{nm}.tex", "w").write(tb.to_latex(index=False, escape=True))
    except Exception as e: log(f"LaTeX export skipped for {nm}: {e}")

# ------------------------------ figures ------------------------------
COL = {"CV_baseline": "gray", "A_ego_mlp": "tab:blue", "B_obj_tf_clean": "tab:orange", "C_obj_tf_noisy": "tab:green"}
models_present = [m for m in ALL_MODELS if m in per_seed.model.unique()]
def curve(model, kind, met):
    mu, sd = [], []
    for li in [0] + LEVELS:
        s = per_seed[(per_seed.model == model) & (per_seed.noise == (kind if li else "clean")) & (per_seed.level == li)][met]
        mu.append(s.mean()); sd.append(s.std(ddof=1) if len(s) > 1 else 0.0)
    return np.array(mu), np.array(sd)
def xlabels(kind):
    if kind == "combined": return ["0", "L1", "L2", "L3", "L4"]
    return [str(v) for v in NOISE_LEVELS[kind]]
fig, axes = plt.subplots(2, 4, figsize=(19, 7.5))
titles = {"jitter": "Position jitter σ (m)", "dropout": "Missed objects (prob.)", "false_pos": "False objects (count)", "combined": "Combined (level)"}
for c, kind in enumerate(KINDS):
    for r, (met, yl) in enumerate((("L2_avg", "Avg. L2 error (m)"), ("CR_avg", "Avg. collision rate (%)"))):
        ax = axes[r, c]
        for model in models_present:
            mu, sd = curve(model, kind, met); ax.plot(range(5), mu, "o-", color=COL[model], label=model); ax.fill_between(range(5), mu-sd, mu+sd, color=COL[model], alpha=0.15)
        ax.set_xticks(range(5)); ax.set_xticklabels(xlabels(kind)); ax.set_xlabel(titles[kind]); ax.set_ylabel(yl); ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=8); plt.tight_layout(); plt.savefig(RESULTS/"fig_robustness_curves.png", dpi=200); plt.savefig(RESULTS/"fig_robustness_curves.pdf"); plt.close()

fig, ax = plt.subplots(figsize=(6.5, 4)); w = 0.8/len(models_present)
for k, model in enumerate(models_present):
    s = per_seed[(per_seed.model == model) & (per_seed.noise == "clean")]
    ax.bar(np.arange(3) + k*w, [s[c].mean() for c in ("L2_1s", "L2_2s", "L2_3s")], w, yerr=[s[c].std(ddof=1) if len(s) > 1 else 0 for c in ("L2_1s", "L2_2s", "L2_3s")], color=COL[model], label=model)
ax.set_xticks(np.arange(3) + w*(len(models_present)-1)/2); ax.set_xticklabels(["1 s", "2 s", "3 s"]); ax.set_ylabel("L2 error (m)"); ax.legend(fontsize=7); ax.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig(RESULTS/"fig_clean_L2_by_horizon.png", dpi=200); plt.savefig(RESULTS/"fig_clean_L2_by_horizon.pdf"); plt.close()

hists = []
for d in sorted(RUNS.glob("*/history.csv")):
    h = pd.read_csv(d); h["run"] = d.parent.name; h["model"] = d.parent.name.rsplit("_s", 1)[0]; hists.append(h)
if hists:
    H = pd.concat(hists); H.to_csv(RESULTS/"all_training_histories.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ("train_loss", "val_L2_clean", "val_L2_noisy")):
        for model, g in H.groupby("model"):
            if model in COL:
                mm = g.groupby("epoch")[col].mean(); ax.plot(mm.index, mm.values, color=COL[model], label=model)
        ax.set_xlabel("epoch"); ax.set_title(col); ax.grid(alpha=0.3)
    axes[0].set_yscale("log"); axes[0].legend(fontsize=8); plt.tight_layout()
    plt.savefig(RESULTS/"fig_training_curves.png", dpi=200); plt.savefig(RESULTS/"fig_training_curves.pdf"); plt.close()

# ------------------------------ metadata + ZIP -----------------------
cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in dict(
    NUSC_VERSION=NUSC_VERSION, SEEDS=SEEDS, EPOCHS=EPOCHS, BATCH_SIZE=BATCH_SIZE, LR=LR, WEIGHT_DECAY=WEIGHT_DECAY, N_NOISE_DRAWS=N_NOISE_DRAWS,
    HIST=HIST, FUT=FUT, K=K, RANGE_M=RANGE_M, DT=DT, NOISE_LEVELS={k: v for k, v in NOISE_LEVELS.items() if v}, EGO_BOX=[EGO_L, EGO_W]).items()}
env = dict(python=platform.python_version(), torch=torch.__version__, device=str(DEVICE),
           gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, finished=datetime.datetime.now().isoformat(),
           wall_clock_h_this_session=(time.time()-T0)/3600)
json.dump(dict(config=cfg, env=env), open(RESULTS/"config_and_env.json", "w"), indent=2)

ZIP_PATH = WORK/"results_bundle.zip"
with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(RESULTS.glob("*")): z.write(f, f"results/{f.name}")
    for f in sorted(LOGS.glob("*")): z.write(f, f"logs/{f.name}")
    for rd in sorted(RUNS.glob("*")):
        for fn in ("history.csv", "DONE.json") + (("best.pt", "last.pt") if INCLUDE_CKPTS_IN_ZIP else ()):
            if (rd/fn).exists(): z.write(rd/fn, f"runs/{rd.name}/{fn}")
log(f"ZIP written: {ZIP_PATH} ({ZIP_PATH.stat().st_size/1e6:.1f} MB)")

print("\n=== Table 1: clean test performance (mean ± std over seeds) ==="); print(t1.to_string())
print("\n=== Table 2: robustness at max severity (level 4) ==="); print(t2[t2.level == 4].to_string(index=False))
print("\nGT-trajectory collision reference:", gt_ref)

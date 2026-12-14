# =====================================================================
# CELL 4 — Extra robustness evaluation (NO retraining)
#   * noise levels BEYOND the training range (E1-E3)
#   * scene-level bootstrap confidence intervals (test-scene sampling uncertainty)
#   * relative-increase plots + "crossover" table (where does OBJ-TF lose its edge over EGO-MLP?)
# Needs: Cell 1 run in this session + finished runs from Cell 2 (best.pt files). Does NOT need Cell 3.
# Output: results/extra/*  and  /kaggle/working/extra_eval_bundle.zip
# =====================================================================
import zipfile
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT4 = RESULTS/"extra"; OUT4.mkdir(parents=True, exist_ok=True)
TEST = SPLITS["test"]
DISP = {"CV_baseline": "CV", "A_ego_mlp": "Ego-MLP", "B_obj_tf_clean": "Obj-TF", "C_obj_tf_noisy": "Obj-TF-N"}
OBJ_MODELS = ["B_obj_tf_clean", "C_obj_tf_noisy"]
EXT = {"jitter": [3.0, 4.0, 6.0], "dropout": [0.7, 0.8, 0.9], "false_pos": [12, 16, 24]}   # beyond training range (2 m, 0.5, 8)
LEVELS4 = ["L1", "L2", "L3", "L4", "E1", "E2", "E3"]
ALL_LV = ["L0"] + LEVELS4
MET4 = ["L2_1s", "L2_2s", "L2_3s", "L2_avg", "ADE", "FDE", "CR_avg"]

def triplet(kind, lvl):
    """(sigma, p_drop, n_false) for a level tag: L1-L4 = standard protocol, E1-E3 = extended (out-of-range)."""
    if lvl[0] == "L": return level_values(kind, int(lvl[1]))
    e = int(lvl[1]) - 1; s, p, n = EXT["jitter"][e], EXT["dropout"][e], EXT["false_pos"][e]
    return {"jitter": (s, 0.0, 0), "dropout": (0.0, p, 0), "false_pos": (0.0, 0.0, n), "combined": (s, p, n)}[kind]

def load_best(name, seed):
    f = RUNS/f"{name}_s{seed}"/"best.pt"
    if not f.exists(): return None
    m = MODEL_SPECS[name]["build"]().to(DEVICE)
    m.load_state_dict(torch.load(f, map_location=DEVICE, weights_only=False)["model"]); return m.eval()

@torch.no_grad()
def per_sample(model, split, noise=None, seed=0, bs=1024):
    """Per-sample metric arrays (numpy). noise=None (clean) or (sigma, p_drop, n_false); noise is seeded -> identical across models."""
    model.eval(); N = split["ego"].shape[0]; out = defaultdict(list)
    gen = torch.Generator(device=DEVICE); gen.manual_seed(seed)
    for i in range(0, N, bs):
        ego, objs, mask, fut, objf, objv = (split[k][i:i+bs] for k in ("ego", "objs", "mask", "fut", "objf", "objv"))
        if noise is None: on, mn = objs, mask
        else:
            B = ego.shape[0]; s, p, n = noise
            on, mn = apply_noise(objs, mask, torch.full((B,), float(s), device=DEVICE),
                                 torch.full((B,), float(p), device=DEVICE), torch.full((B,), int(n), device=DEVICE), gen)
        pred = model(ego, on, mn); m = traj_metrics(pred, fut); m.update(collision_metrics(pred, objf, objv, objs, mask))
        for k, v in m.items(): out[k].append(v.cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}

# ------------------------------ evaluation ----------------------------
rows = []; ACC = defaultdict(lambda: defaultdict(float)); NACC = defaultdict(float)   # seed-averaged per-sample arrays (for bootstrap)
def add_acc(model, cond, ps, w):
    for k in ("L2_avg", "CR_avg"): ACC[(model, cond)][k] = ACC[(model, cond)][k] + ps[k]*w
    NACC[(model, cond)] += w

t_start = time.time()
cv = MODEL_SPECS["CV_baseline"]["build"]().to(DEVICE); ps_cv = per_sample(cv, TEST)
for kind in ["clean"] + KINDS: add_acc("CV_baseline", kind, ps_cv, 1.0)
cv_row = {k: float(ps_cv[k].mean()) for k in MET4}

for model in ["A_ego_mlp"] + OBJ_MODELS:
    for seed in SEEDS:
        m = load_best(model, seed)
        if m is None: log(f"skip {model} s{seed}: no best.pt"); continue
        clean = per_sample(m, TEST); cm = {k: float(clean[k].mean()) for k in MET4}
        rows.append(dict(model=model, seed=seed, kind="clean", level="L0", **cm))
        for kind in ["clean"] + KINDS if model == "A_ego_mlp" else ["clean"]: add_acc(model, kind, clean, 1.0)
        for kind in KINDS:
            for lvl in LEVELS4:
                if model == "A_ego_mlp":                       # ignores objects -> unchanged by construction
                    rows.append(dict(model=model, seed=seed, kind=kind, level=lvl, **cm)); continue
                pss = [per_sample(m, TEST, triplet(kind, lvl), seed=20_000 + 100*KINDS.index(kind) + 10*LEVELS4.index(lvl) + d)
                       for d in range(N_NOISE_DRAWS)]
                rows.append(dict(model=model, seed=seed, kind=kind, level=lvl, **{k: float(np.mean([p[k].mean() for p in pss])) for k in MET4}))
                if lvl == "L4":
                    for p_ in pss: add_acc(model, kind, p_, 1.0/N_NOISE_DRAWS)
        log(f"[extra] {model} s{seed} done ({(time.time()-t_start)/60:.1f} min)")
for kind in KINDS:                                              # CV rows for tables
    for lvl in ["L0"] + LEVELS4: rows.append(dict(model="CV_baseline", seed=0, kind=("clean" if lvl == "L0" else kind), level=lvl, **cv_row))
df = pd.DataFrame(rows).drop_duplicates(subset=["model", "seed", "kind", "level"]); df.to_csv(OUT4/"extra_raw_per_seed.csv", index=False)

# ------------------ tables: mean/std over seeds + relative increase ----------------
clean_ref = df[df.level == "L0"].set_index(["model", "seed"])["L2_avg"]
df["L2_rel_increase_pct"] = [100*(r.L2_avg - clean_ref[(r.model, r.seed)])/clean_ref[(r.model, r.seed)] for r in df.itertuples()]
agg = df.groupby(["model", "kind", "level"])[MET4 + ["L2_rel_increase_pct"]].agg(["mean", "std"]); agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.reset_index(); agg.to_csv(OUT4/"extended_robustness_mean_std.csv", index=False)

def curve(model, kind, met):
    mu, sd = [], []
    for lv in ALL_LV:
        s = df[(df.model == model) & (df.level == lv) & (df.kind == ("clean" if lv == "L0" else kind))][met]
        mu.append(s.mean()); sd.append(s.std(ddof=1) if len(s) > 1 else 0.0)
    return np.array(mu), np.array(sd)

# crossover: first level where an object model's mean L2 is no better than Ego-MLP's
cross = []
for model in OBJ_MODELS:
    for kind in KINDS:
        mu, _ = curve(model, kind, "L2_avg"); a_mu, _ = curve("A_ego_mlp", kind, "L2_avg")
        bad = [lv for lv, x, y in zip(ALL_LV, mu, a_mu) if x >= y]
        cross.append(dict(model=DISP[model], noise=kind, first_level_not_better_than_EgoMLP=(bad[0] if bad else "never (up to E3)"),
                          L2_at_E3=round(float(mu[-1]), 3), EgoMLP_L2=round(float(a_mu[-1]), 3)))
pd.DataFrame(cross).to_csv(OUT4/"crossover_vs_ego_mlp.csv", index=False)

# ------------------ scene-level bootstrap (test-scene sampling uncertainty) ------------------
scene_ids = DATA["scene"][DATA["split"] == 2]; uniq, inv = np.unique(scene_ids, return_inverse=True)
cnt = np.bincount(inv).astype(float); R = 2000
idx = np.random.RandomState(0).randint(0, len(uniq), (R, len(uniq)))
def boot(x): return (np.bincount(inv, weights=x)[idx].sum(1)) / cnt[idx].sum(1)
boot_rows = []
for cond in ["clean"] + KINDS:                                  # noisy conditions are evaluated at L4
    arr = {mdl: {k: ACC[(mdl, cond)][k]/NACC[(mdl, cond)] for k in ("L2_avg", "CR_avg")} for mdl in ["CV_baseline", "A_ego_mlp"] + OBJ_MODELS if NACC[(mdl, cond)] > 0}
    for met in ("L2_avg", "CR_avg"):
        for mdl in arr:
            b = boot(arr[mdl][met]); boot_rows.append(dict(condition=cond if cond == "clean" else f"{cond} L4", metric=met, item=DISP[mdl],
                estimate=float(arr[mdl][met].mean()), ci_low=float(np.percentile(b, 2.5)), ci_high=float(np.percentile(b, 97.5)), excludes_zero=""))
        for a, b_ in (("B_obj_tf_clean", "A_ego_mlp"), ("C_obj_tf_noisy", "A_ego_mlp"), ("C_obj_tf_noisy", "B_obj_tf_clean")):
            if a in arr and b_ in arr:
                d = arr[a][met] - arr[b_][met]; bd = boot(d); lo, hi = np.percentile(bd, [2.5, 97.5])
                boot_rows.append(dict(condition=cond if cond == "clean" else f"{cond} L4", metric=met, item=f"{DISP[a]} minus {DISP[b_]}",
                    estimate=float(d.mean()), ci_low=float(lo), ci_high=float(hi), excludes_zero=bool(lo > 0 or hi < 0)))
pd.DataFrame(boot_rows).to_csv(OUT4/"bootstrap_ci_scene_level.csv", index=False)

# ------------------------------ figures ------------------------------
COL = {"CV_baseline": "gray", "A_ego_mlp": "tab:blue", "B_obj_tf_clean": "tab:orange", "C_obj_tf_noisy": "tab:green"}
TITLES = {"jitter": "Position jitter", "dropout": "Missed objects", "false_pos": "False objects", "combined": "Combined"}
def xlab(kind):
    if kind == "combined": return ALL_LV
    vals = [0] + NOISE_LEVELS[kind][1:] + EXT[kind]; return [str(v) for v in vals]
for fname, rowsdef in (("fig_extended_noise_absolute", (("L2_avg", "Avg. L2 error (m)"), ("CR_avg", "Avg. collision rate (%)"))),
                       ("fig_extended_noise_relative", (("L2_rel_increase_pct", "L2 increase vs. clean (%)"),))):
    fig, axes = plt.subplots(len(rowsdef), 4, figsize=(19, 3.9*len(rowsdef)), squeeze=False)
    for c, kind in enumerate(KINDS):
        for r, (met, yl) in enumerate(rowsdef):
            ax = axes[r, c]
            for model in (["CV_baseline", "A_ego_mlp"] if met != "L2_rel_increase_pct" else []) + OBJ_MODELS:
                mu, sd = curve(model, kind, met); x = np.arange(len(ALL_LV))
                ax.plot(x, mu, "o-", color=COL[model], label=DISP[model]); ax.fill_between(x, mu - sd, mu + sd, color=COL[model], alpha=0.15)
            ax.axvline(4.5, color="k", ls="--", lw=0.8); ax.set_xticks(np.arange(len(ALL_LV))); ax.set_xticklabels(xlab(kind), rotation=45, fontsize=8)
            ax.set_xlabel(TITLES[kind] + "  (dashed line: beyond training range)"); ax.set_ylabel(yl); ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8); plt.tight_layout(); plt.savefig(OUT4/f"{fname}.png", dpi=200); plt.savefig(OUT4/f"{fname}.pdf"); plt.close()

# ------------------------------ ZIP ------------------------------
json.dump(dict(EXT_LEVELS=EXT, STD_LEVELS={k: v for k, v in NOISE_LEVELS.items() if v}, N_NOISE_DRAWS=N_NOISE_DRAWS, SEEDS=SEEDS,
               bootstrap_resamples=R, test_scenes=int(len(uniq)), bootstrap_unit="scene"), open(OUT4/"extra_config.json", "w"), indent=2)
ZIP4 = WORK/"extra_eval_bundle.zip"
with zipfile.ZipFile(ZIP4, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT4.glob("*")): z.write(f, f"extra/{f.name}")
    if (LOGS/"train.log").exists(): z.write(LOGS/"train.log", "logs/train.log")
log(f"Cell 4 finished in {(time.time()-t_start)/60:.1f} min -> {ZIP4} ({ZIP4.stat().st_size/1e6:.1f} MB)")
print("\n=== Crossover vs Ego-MLP ==="); print(pd.DataFrame(cross).to_string(index=False))
bt = pd.DataFrame(boot_rows); print("\n=== Bootstrap (scene-level) differences, L2_avg ==="); print(bt[(bt.metric == "L2_avg") & bt.item.str.contains("minus")].round(4).to_string(index=False))

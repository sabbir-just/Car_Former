# =====================================================================
# CELL 5 — Ablation: WHY does noise-aware training help?  (trains 4 new variants x 5 seeds)
#   Obj-TF-J  : noise-aware training with JITTER only
#   Obj-TF-D  : ... DROPOUT (missed objects) only
#   Obj-TF-F  : ... FALSE objects only
#   Obj-TF-R  : regularization control: CLEAN inputs, but dropout 0.3 instead of 0.1
# Compared with Obj-TF (clean) and Obj-TF-N (all noise) from Cell 2.
# Needs: Cell 1 in this session + Cell 2 finished (B and C best.pt files).
# Resumable exactly like Cell 2 (last.pt / best.pt per run). Output: results/ablation/* and /kaggle/working/ablation_bundle.zip
# =====================================================================
import zipfile
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sps

OUT5 = RESULTS/"ablation"; OUT5.mkdir(parents=True, exist_ok=True)
ABL_SEEDS = SEEDS
ABL_SPECS = {
    "D1_obj_tf_jitter":  dict(build=lambda: ObjTransformer(),         comps=("jitter",)),
    "D2_obj_tf_dropout": dict(build=lambda: ObjTransformer(),         comps=("dropout",)),
    "D3_obj_tf_false":   dict(build=lambda: ObjTransformer(),         comps=("false_pos",)),
    "R_obj_tf_regdrop":  dict(build=lambda: ObjTransformer(drop=0.3), comps=()),
}
DISP5 = {"B_obj_tf_clean": "Obj-TF", "C_obj_tf_noisy": "Obj-TF-N (all)", "D1_obj_tf_jitter": "Obj-TF-J (jitter only)",
         "D2_obj_tf_dropout": "Obj-TF-D (dropout only)", "D3_obj_tf_false": "Obj-TF-F (false only)", "R_obj_tf_regdrop": "Obj-TF-R (clean, dropout 0.3)"}
MODELS5 = list(DISP5.keys())
def build5(name): return ABL_SPECS[name]["build"]() if name in ABL_SPECS else MODEL_SPECS[name]["build"]()

def atomic_save(obj, path):
    tmp = str(path) + ".tmp"; torch.save(obj, tmp); os.replace(tmp, path)

def train_noise_comp(B, comps):
    """Same sampling as Cell 2's noise-aware training, but only for the chosen components (each on with prob. 0.5)."""
    on = lambda: (torch.rand(B, device=DEVICE) < 0.5).float()
    sg = torch.rand(B, device=DEVICE)*2.0*on() if "jitter" in comps else torch.zeros(B, device=DEVICE)
    pdrop = torch.rand(B, device=DEVICE)*0.5*on() if "dropout" in comps else torch.zeros(B, device=DEVICE)
    nf = (torch.randint(0, 9, (B,), device=DEVICE).float()*on()).long() if "false_pos" in comps else torch.zeros(B, dtype=torch.long, device=DEVICE)
    return sg, pdrop, nf

def run_variant(name, seed):
    spec = ABL_SPECS[name]; rd = RUNS/f"{name}_s{seed}"; rd.mkdir(parents=True, exist_ok=True)
    if (rd/"DONE.json").exists(): log(f"[{name} s{seed}] already finished - skipping"); return "done"
    set_seed(seed); model = spec["build"]().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    tr = SPLITS["train"]; N = tr["ego"].shape[0]; spe = math.ceil(N/BATCH_SIZE)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS*spe, pct_start=0.1)
    hist, best, best_ep, start, train_time = [], float("inf"), -1, 0, 0.0
    if (rd/"last.pt").exists():
        ck = torch.load(rd/"last.pt", map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        hist, best, best_ep, start, train_time = ck["hist"], ck["best"], ck["best_ep"], ck["epoch"] + 1, ck["train_time"]
        log(f"[{name} s{seed}] RESUMED from epoch {start}/{EPOCHS}")
    else: log(f"[{name} s{seed}] start | noise components={spec['comps']} | params={count_params(model):,}")
    for ep in range(start, EPOCHS):
        if time_left_h() < 0.05:
            log(f"[{name} s{seed}] TIME BUDGET REACHED at epoch {ep} - checkpoint kept, stopping."); return "paused"
        t_ep = time.time(); set_seed(seed*10007 + ep); model.train(); perm = torch.randperm(N, device=DEVICE); tot, cnt = 0.0, 0
        for i in range(0, N, BATCH_SIZE):
            b = perm[i:i+BATCH_SIZE]; ego, objs, mask, fut = tr["ego"][b], tr["objs"][b], tr["mask"][b], tr["fut"][b]
            if spec["comps"]:
                sg, p, n = train_noise_comp(len(b), spec["comps"]); objs, mask = apply_noise(objs, mask, sg, p, n)
            loss = F.smooth_l1_loss(model(ego, objs, mask)/10, fut/10, beta=0.05)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item()*len(b); cnt += len(b)
        v_clean = evaluate(model, SPLITS["val"], "clean", collision=False)["L2_avg"]
        v_noisy = evaluate(model, SPLITS["val"], "combined", 2, collision=False)["L2_avg"]; v_sel = 0.5*(v_clean + v_noisy)   # same rule as Cell 2
        dt = time.time() - t_ep; train_time += dt
        hist.append(dict(epoch=ep, train_loss=tot/cnt, val_L2_clean=v_clean, val_L2_noisy=v_noisy, val_sel=v_sel, lr=sched.get_last_lr()[0], epoch_time_s=dt))
        pd.DataFrame(hist).to_csv(rd/"history.csv", index=False)
        if v_sel < best:
            best, best_ep = v_sel, ep; atomic_save(dict(model=model.state_dict(), epoch=ep, val_sel=v_sel, name=name, seed=seed), rd/"best.pt")
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), hist=hist, best=best, best_ep=best_ep,
                         epoch=ep, train_time=train_time), rd/"last.pt")
        if ep % 5 == 0 or ep == EPOCHS - 1:
            log(f"[{name} s{seed}] ep {ep+1:3d}/{EPOCHS} loss={tot/cnt:.4f} val_clean={v_clean:.3f} val_noisy={v_noisy:.3f} best={best:.3f}@{best_ep+1} left={time_left_h():.2f}h")
    json.dump(dict(name=name, seed=seed, epochs=EPOCHS, best_epoch=best_ep, best_val_sel=best, params=count_params(model),
                   train_time_s=train_time, noise_components=list(spec["comps"])), open(rd/"DONE.json", "w"), indent=2)
    log(f"[{name} s{seed}] DONE best_val_sel={best:.4f} @ epoch {best_ep+1}"); return "done"

# ------------------------------ training ------------------------------
status5, stop = {}, False
for seed in ABL_SEEDS:
    for name in ABL_SPECS:
        status5[f"{name}_s{seed}"] = run_variant(name, seed)
        if status5[f"{name}_s{seed}"] == "paused": stop = True; break
    if stop: break
json.dump(status5, open(OUT5/"ablation_train_status.json", "w"), indent=2)
log(f"Ablation training: {sum(v == 'done' for v in status5.values())}/{len(ABL_SEEDS)*len(ABL_SPECS)} runs finished."
    + (" PAUSED by time budget: save this notebook version, then re-run with RESUME_DIR set in Cell 1." if stop else ""))

# ------------------------------ evaluation ------------------------------
if not stop:
    TEST = SPLITS["test"]; rows = []
    for name in MODELS5:
        for seed in ABL_SEEDS:
            f = RUNS/f"{name}_s{seed}"/"best.pt"
            if not f.exists(): log(f"skip {name} s{seed}: no best.pt"); continue
            m = build5(name).to(DEVICE); m.load_state_dict(torch.load(f, map_location=DEVICE, weights_only=False)["model"]); m.eval()
            rows.append(dict(model=name, seed=seed, noise="clean", level=0, draw=0, **evaluate(m, TEST, "clean")))
            for kind in KINDS:
                for li in (1, 2, 3, 4):
                    for d in range(N_NOISE_DRAWS): rows.append(dict(model=name, seed=seed, noise=kind, level=li, draw=d, **evaluate(m, TEST, kind, li, d)))
        log(f"[ablation eval] {name} done")
    df = pd.DataFrame(rows); df.to_csv(OUT5/"ablation_raw.csv", index=False)
    MET = ["L2_1s", "L2_2s", "L2_3s", "L2_avg", "ADE", "FDE", "CR_avg"]
    ps = df.groupby(["model", "seed", "noise", "level"])[MET].mean().reset_index()
    agg = ps.groupby(["model", "noise", "level"])[MET].agg(["mean", "std"]); agg.columns = [f"{a}_{b}" for a, b in agg.columns]; agg.reset_index().to_csv(OUT5/"ablation_mean_std.csv", index=False)
    def pm(x): return f"{x.mean():.3f} ± {x.std(ddof=1) if len(x) > 1 else 0:.3f}"

    # Table: clean L2/CR, L4 L2 for each noise type, relative increase
    cl = ps[ps.noise == "clean"].set_index(["model", "seed"])["L2_avg"]; tab = []
    for name in MODELS5:
        r = dict(model=DISP5[name]); s = ps[(ps.model == name) & (ps.noise == "clean")]
        if s.empty: continue
        r["clean_L2_avg"] = pm(s["L2_avg"]); r["clean_CR_avg"] = pm(s["CR_avg"])
        for kind in KINDS:
            s4 = ps[(ps.model == name) & (ps.noise == kind) & (ps.level == 4)]
            rel = [100*(x.L2_avg - cl[(name, x.seed)])/cl[(name, x.seed)] for x in s4.itertuples()]
            r[f"{kind}_L4_L2"] = pm(s4["L2_avg"]); r[f"{kind}_L4_rel_increase_pct"] = pm(pd.Series(rel))
        tab.append(r)
    tab = pd.DataFrame(tab); tab.to_csv(OUT5/"table_ablation.csv", index=False)
    try: open(OUT5/"table_ablation.tex", "w").write(tab[["model", "clean_L2_avg", "clean_CR_avg", "dropout_L4_L2", "combined_L4_L2"]].to_latex(index=False, escape=True))
    except Exception as e: log(f"LaTeX export skipped: {e}")

    # Paired t-tests (over seeds) of every variant vs Obj-TF (B) and vs Obj-TF-N (C)
    tests = []
    for a in MODELS5:
        for b in ("B_obj_tf_clean", "C_obj_tf_noisy"):
            if a == b: continue
            for cond, kind, li in (("clean", "clean", 0), ("jitter L4", "jitter", 4), ("dropout L4", "dropout", 4), ("false L4", "false_pos", 4), ("combined L4", "combined", 4)):
                for met in ("L2_avg", "CR_avg"):
                    sa = ps[(ps.model == a) & (ps.noise == kind) & (ps.level == li)].set_index("seed")[met]
                    sb = ps[(ps.model == b) & (ps.noise == kind) & (ps.level == li)].set_index("seed")[met]; common = sa.index.intersection(sb.index)
                    if len(common) >= 3:
                        t, p = sps.ttest_rel(sa[common], sb[common])
                        tests.append(dict(variant=DISP5[a], reference=DISP5[b], condition=cond, metric=met, n_seeds=len(common),
                                          mean_variant=sa[common].mean(), mean_reference=sb[common].mean(), diff=(sa[common] - sb[common]).mean(), t=t, p_value=p))
    pd.DataFrame(tests).to_csv(OUT5/"ablation_paired_ttests.csv", index=False)

    # Figures
    cols = plt.cm.tab10(np.arange(len(MODELS5)))
    fig, ax = plt.subplots(figsize=(8, 4)); w = 0.38
    for j, (kind, li, lab) in enumerate((("clean", 0, "clean"), ("combined", 4, "combined L4"))):
        mu = [ps[(ps.model == n) & (ps.noise == kind) & (ps.level == li)]["L2_avg"].mean() for n in MODELS5]
        sd = [ps[(ps.model == n) & (ps.noise == kind) & (ps.level == li)]["L2_avg"].std(ddof=1) for n in MODELS5]
        ax.bar(np.arange(len(MODELS5)) + (j - 0.5)*w, mu, w, yerr=sd, label=lab)
    ax.set_ylim(bottom=max(0, ps["L2_avg"].min()*0.9))
    ax.set_xticks(np.arange(len(MODELS5))); ax.set_xticklabels([DISP5[n].replace(" (", "\n(") for n in MODELS5], rotation=0, fontsize=6.5)
    ax.set_ylabel("Avg. L2 error (m)"); ax.legend(); ax.grid(alpha=0.3, axis="y"); plt.tight_layout()
    plt.savefig(OUT5/"fig_ablation_bars.png", dpi=200); plt.savefig(OUT5/"fig_ablation_bars.pdf"); plt.close()
    fig, axes = plt.subplots(1, 4, figsize=(19, 4))
    for c, kind in enumerate(KINDS):
        for k, n in enumerate(MODELS5):
            mu, sd = [], []
            for li in range(5):
                s = ps[(ps.model == n) & (ps.noise == (kind if li else "clean")) & (ps.level == li)]["L2_avg"]; mu.append(s.mean()); sd.append(s.std(ddof=1) if len(s) > 1 else 0.0)
            mu, sd = np.array(mu), np.array(sd); axes[c].plot(range(5), mu, "o-", color=cols[k], label=DISP5[n]); axes[c].fill_between(range(5), mu - sd, mu + sd, color=cols[k], alpha=0.12)
        axes[c].set_xticks(range(5)); axes[c].set_xticklabels(["0", "L1", "L2", "L3", "L4"]); axes[c].set_xlabel(kind); axes[c].set_ylabel("Avg. L2 error (m)"); axes[c].grid(alpha=0.3)
    axes[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(OUT5/"fig_ablation_curves.png", dpi=200); plt.savefig(OUT5/"fig_ablation_curves.pdf"); plt.close()
    print("\n=== Ablation table ==="); print(tab[["model", "clean_L2_avg", "clean_CR_avg", "dropout_L4_L2", "combined_L4_L2"]].to_string(index=False))
    tt = pd.DataFrame(tests); print("\n=== Paired t-tests vs Obj-TF (clean input, L2_avg) ===")
    print(tt[(tt.condition == "clean") & (tt.metric == "L2_avg") & (tt.reference == "Obj-TF")].round(4).to_string(index=False))

# ------------------------------ ZIP ------------------------------
json.dump(dict(variants={k: dict(comps=list(v["comps"])) for k, v in ABL_SPECS.items()}, regularization_control="dropout 0.3 on clean inputs",
               SEEDS=ABL_SEEDS, EPOCHS=EPOCHS, LR=LR, WEIGHT_DECAY=WEIGHT_DECAY, N_NOISE_DRAWS=N_NOISE_DRAWS), open(OUT5/"ablation_config.json", "w"), indent=2)
ZIP5 = WORK/"ablation_bundle.zip"
with zipfile.ZipFile(ZIP5, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT5.glob("*")): z.write(f, f"ablation/{f.name}")
    if (LOGS/"train.log").exists(): z.write(LOGS/"train.log", "logs/train.log")
    for rd in sorted(RUNS.glob("*")):
        if rd.name.rsplit("_s", 1)[0] in ABL_SPECS:
            for fn in ("history.csv", "DONE.json") + (("best.pt", "last.pt") if INCLUDE_CKPTS_IN_ZIP else ()):
                if (rd/fn).exists(): z.write(rd/fn, f"runs/{rd.name}/{fn}")
log(f"Cell 5 finished -> {ZIP5} ({ZIP5.stat().st_size/1e6:.1f} MB)")

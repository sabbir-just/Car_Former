# =====================================================================
# CELL 9 (v3) - assumption sensitivity (evaluation only, no training), experiment audit, optional detector-file check
# Needs Cells 1, 6, 7, 8.
# =====================================================================
import json, math
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt

_REQ = ["evaluate", "hier_boot", "test_scene_index", "VALID", "RUN_STATUS", "DF_V3", "MODELS_V3", "CHECKS_V3", "future_scene", "safety"]
_miss = [n for n in _REQ if n not in globals()]
if _miss: raise RuntimeError(f"Run Cell 8 first. Missing: {_miss}")

# ------------------------------ A. sensitivity ------------------------------
SENS_MODELS = ["B2_obj_tf_clean", "T2_obj_tf_temporal", "RT2_rel_tf_temporal", "Z2_relzero_temporal"]
SENS_LEVELS = ["L2"] if SMOKE_V3 else ["L2", "L4"]
SENS_GRID = dict(rho=[0.0, 0.5, 0.8, 0.95], drop_stay=[0.3, 0.7, 0.9], ghost_stay=[0.5, 0.8, 0.95])     # one factor at a time around the defaults
SENS_DRAWS = 1 if SMOKE_V3 else 3

def run_sensitivity():
    pairs = [p for p in VALID if p[0] in SENS_MODELS]
    if not pairs: print("Sensitivity skipped: no completed checkpoints for", SENS_MODELS); return None
    inv = test_scene_index(); rows = []
    for level in SENS_LEVELS:
        base = get_cond("t_comb", level)
        for factor, values in SENS_GRID.items():
            for v in values:
                c = dict(base); c[factor] = v
                res = evaluate(c | dict(level=level), pairs, draws=SENS_DRAWS) if v == base[factor] else evaluate(c | dict(kind="t_comb"), pairs, draws=SENS_DRAWS)
                for m in {m for m, _ in res}:
                    sd = sorted(s for mm, s in res if mm == m)
                    for met in ("L2_avg", "CR_avg", "MINCLR"):
                        r = hier_boot(np.stack([res[(m, s)][met] for s in sd]), inv)
                        if r: r.pop("p_boot"); rows.append(dict(factor=factor, value=v, effective=max(v, c["p"]) if factor == "drop_stay" else v,
                                                                is_default=v == base[factor], level=level, model=m, metric=met, **r))
    if not rows: print("Sensitivity produced no results (time budget)."); return None
    df = pd.DataFrame(rows); df.to_csv(RESULTS_V3 / "sensitivity.csv", index=False)
    for level in SENS_LEVELS:
        fig, ax = plt.subplots(2, 3, figsize=(11, 6), squeeze=False)
        for c_, factor in enumerate(SENS_GRID):
            for r_, met in enumerate(("L2_avg", "CR_avg")):
                for m, g in df[(df.factor == factor) & (df.metric == met) & (df.level == level)].groupby("model"):
                    g = g.sort_values("value"); ax[r_, c_].errorbar(g.value, g.estimate, yerr=[(g.estimate - g.ci_low).clip(lower=0), (g.ci_high - g.estimate).clip(lower=0)], marker="o", capsize=2, label=MODELS_V3[m]["disp"])
                ax[r_, c_].set_xlabel(factor); ax[r_, c_].set_ylabel(met)
        ax[0, 0].legend(fontsize=6); plt.tight_layout(); plt.savefig(FIGS_V3 / f"fig_sensitivity_{level}.png", dpi=300); plt.savefig(FIGS_V3 / f"fig_sensitivity_{level}.pdf"); plt.close()
    atomic_json(dict(grid=SENS_GRID, levels=SENS_LEVELS, draws=SENS_DRAWS, design="one factor at a time, identical samples and seeds; marginals unchanged; models NOT retrained",
                     note="dropout persistence below p is clipped to p (see 'effective')"), RESULTS_V3 / "sensitivity_config.json")
    return df
SENS_V3 = run_sensitivity()

# ------------------------------ B. audit ------------------------------
def audit():
    A = []
    def add(name, status, detail="", critical=True): A.append(dict(check=name, status=status, critical=critical, detail=str(detail)))
    ok = lambda name, cond, detail="", critical=True: add(name, "PASS" if cond else ("FAIL" if critical else "WARN"), detail, critical)
    for c in CHECKS_V3: add(c["check"], "PASS" if c["passed"] else ("FAIL" if c["critical"] else "WARN"), c["detail"], c["critical"])
    for name, sp in SPLITS_V3.items():
        sc = set(np.unique(sp["s"].cpu().numpy()).tolist()); allowed = {i for i, n in enumerate(DATA_V3["scene_names"]) if str(n) in SPLIT_MANIFEST[name]}
        ok(f"split provenance: every {name} sample belongs to a listed {name} scene", sc <= allowed, f"{len(sc)} scenes")
    sp = SPLITS_V3["test"]; s, f = sp["s"][:256], sp["f"][:256]; c = get_cond("t_comb", "L4")
    a = observe(WORLD, s, f, cond_field(WORLD, c, 0), c["sigma"], c["n"]); b = observe(WORLD, s, f, cond_field(WORLD, c, 0), c["sigma"], c["n"])
    ok("noise reproducibility (same seed, identical inputs)", all(torch.equal(x, y) for x, y in zip(a, b)))
    ok("corrupted inputs finite; padded tokens zero", all(torch.isfinite(x.float()).all() for x in a) and float(a[0][~a[1]].abs().sum()) == 0 and float(a[2][~a[1]].abs().sum()) == 0)
    FS = future_scene(WORLD, s, f); r = safety(sp["fut"][:256], FS)
    ok("interpolated collision rate >= discrete for every sample", bool(torch.all((r["CRI_3s"] >= r["CR_3s"]) | torch.isnan(r["CR_3s"]))))
    ok("future evaluation is not capped at the model token count", WORLD.fobj.shape[2] == int((WORLD.fobj >= 0).sum(2).max()), f"up to {WORLD.fobj.shape[2]} objects per frame")
    bad = [x for x in RUN_STATUS if x["status"].startswith("REJECTED")]; ok("checkpoint / configuration consistency", not bad, bad)
    for m, spec in MODELS_V3.items():
        if m == "CV_baseline": continue
        n = sum(1 for mm, _ in VALID if mm == m); need = spec["group"] == "primary"
        if n == 0 and not need: add(f"seeds: {m}", "NOT_IMPLEMENTED", "optional experiment not run", False)
        else: ok(f"seeds: {m} has >= 5 completed", n >= 5, f"{n} completed", need)
    ok("not a smoke run", not SMOKE_V3)
    if DF_V3 is None: add("evaluation results", "FAIL", "none")
    else:
        cfg = json.load(open(RESULTS_V3 / "eval_config.json"))
        ok("evaluation complete", cfg["complete"] == cfg["expected"], f"{cfg['complete']}/{cfg['expected']}")
        ok("evaluation cache matches current code and data", cfg["eval_code"] == EVAL_CODE and cfg["data_id"] == DATA_V3_ID)
        dup = int(DF_V3.duplicated(["model", "seed", "kind", "level"]).sum()); ok("no duplicate result rows", dup == 0, dup)
        core = DF_V3[["L2_avg", "ADE", "FDE"]].to_numpy(); ok("trajectory metrics finite in every row", np.isfinite(core).all())
        ok("no infinite values", not np.isinf(DF_V3[METRICS].to_numpy()).any())
        ok("safety metrics present in every row", DF_V3[["CR_avg", "CRI_avg", "MINCLR"]].notna().all().all())
        ok("trajectory denominators equal the sample count", bool((DF_V3.n_L2_avg == DF_V3.n_samples).all()))
        ok("safety denominators identical across rows", DF_V3.n_CR_avg.nunique() == 1, f"values {sorted(DF_V3.n_CR_avg.unique())}")
        frac = float(DF_V3.frac_no_future_objects.max()); ok("few samples without any future object label", frac < 0.05, f"{100 * frac:.2f}% excluded from safety metrics", False)
    add("sensitivity analysis", "PASS" if SENS_V3 is not None else "WARN", "" if SENS_V3 is not None else "not run", False)
    add("dropout/ghost/correlation parameters calibrated to a real detector", "UNVERIFIABLE", "assumed values; no detector outputs used", False)
    add("annotation-process causality (labels were made offline)", "UNVERIFIABLE", "outside the pipeline", False)
    add("persistent tracker identity switches", "NOT_IMPLEMENTED", "only single-frame association corruption", False)
    add("closed-loop safety / drivable area / static obstacles", "NOT_IMPLEMENTED", "open-loop, dynamic annotated objects only", False)
    T = pd.DataFrame(A); T.to_csv(RESULTS_V3 / "audit_report.csv", index=False)
    fails = T[(T.status == "FAIL") & T.critical].check.tolist()
    atomic_json(dict(suitable_for_paper=not fails, critical_failures=fails, counts=T.status.value_counts().to_dict(), checks=A), RESULTS_V3 / "audit_report.json")
    print(T.status.value_counts().to_string())
    print("RESULTS NOT SUITABLE FOR FINAL REPORTING:\n - " + "\n - ".join(fails) if fails else "No critical check failed. Read the warnings before reporting.")
    return T
AUDIT_V3 = audit()

# ------------------------------ C. optional real detector / tracker files ------------------------------
DETECTION_JSON = None      # nuScenes submission-format file, e.g. "/kaggle/input/<dataset>/results_nusc.json"
TRACKING_JSON = None

def inspect_predictions(path, kind):
    if not path or not Path(path).exists(): return dict(available=False, reason="no file configured/found; experiment unavailable")
    blob = load_json(Path(path)); res = blob.get("results")
    if not isinstance(res, dict): return dict(available=False, reason="not nuScenes submission format (no 'results' dict)")
    test = [str(t) for t, sp_ in zip(DATA_V3["sample_token"], SCENE_SPLIT[DATA_V3["AS"]]) if sp_ == 2]
    boxes = [b for t in test for b in res.get(t, [])]
    name, score = ("tracking_name", "tracking_score") if kind == "tracking" else ("detection_name", "detection_score")
    need = ["sample_token", "translation", "size", "rotation", "velocity", name, score] + (["tracking_id"] if kind == "tracking" else [])
    cover = sum(t in res for t in test) / max(1, len(test)); missing = [k for k in need if boxes and k not in boxes[0]]
    pose = {str(t): WORLD.ego[s, f, :2].cpu().numpy() for t, s, f in zip(DATA_V3["sample_token"], DATA_V3["AS"], DATA_V3["AF"])}
    dist = [float(np.linalg.norm(np.array(b["translation"][:2]) - pose[b["sample_token"]])) for b in boxes[:2000] if b.get("sample_token") in pose]
    return dict(available=bool(boxes) and not missing and cover > 0.99, token_coverage=cover, missing_fields=missing, meta=blob.get("meta"),
                median_distance_to_ego_m=float(np.median(dist)) if dist else None, global_frame_plausible=bool(dist) and float(np.median(dist)) < 100,
                velocity_note="submission velocity may use future frames depending on the method: check before claiming causality",
                proposed_adapter="filter by score (threshold chosen on VAL), map class names, take global x,y/yaw/size, transform with the anchor ego pose; "
                                 "tracking_id gives history and reliability; detection-only files give no history")
atomic_json(dict(detection=inspect_predictions(DETECTION_JSON, "detection"), tracking=inspect_predictions(TRACKING_JSON, "tracking"),
                 note="Timestamps are taken from the sample token. No detector evaluation is run by this cell."), RESULTS_V3 / "detector_file_audit.json")
say("Cell 9 done")

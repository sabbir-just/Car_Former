# =====================================================================
# CELL 8 (v3) - evaluation on completed runs only, complete future-scene collision labels, hierarchical bootstrap
# Needs Cells 1, 6, 7 (Cell 7 with DEFINE_ONLY_V3=True is enough). Uses Cell 7's SMOKE_V3 / paths.
# Collision / clearance values are OPEN-LOOP offline risk indicators against annotated dynamic objects only.
# =====================================================================
import math, time, zipfile, warnings
import numpy as np, pandas as pd, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats as sps

_REQ = ["MODELS_V3", "run_dir", "cfg_id", "build_model", "fwd", "future_scene", "cond_field", "observe", "EGO_L", "EGO_W", "RESULTS_V3", "FIGS_V3", "SMOKE_V3"]
_miss = [n for n in _REQ if n not in globals()]
if _miss: raise RuntimeError(f"Run Cells 1, 6, 7 first. Missing: {_miss}")

# ------------------------------ pre-specified analysis plan (fix BEFORE looking at test results) ------------------------------
EVAL_DRAWS = 1 if SMOKE_V3 else 3
EVAL_BS = 256; N_BOOT = 2000; INTERP_STEPS = 5; NEAR_MISS = (0.5, 1.0)
EGO_CENTER_OFFSET = 0.0      # m, forward shift of the ego box from the waypoint (0 = v2 behaviour). nuScenes ego origin is near the rear axle: see notes.
MIN_HOURS_EVAL = 0.1
PRIMARY_COMPARISONS = [("B2_obj_tf_clean", "A_ego_mlp"), ("T2_obj_tf_temporal", "B2_obj_tf_clean"), ("T2_obj_tf_temporal", "C2_obj_tf_indep"),
                       ("RT2_rel_tf_temporal", "T2_obj_tf_temporal"), ("RT2_rel_tf_temporal", "Z2_relzero_temporal"), ("T2_obj_tf_temporal", "D2_deepsets_temporal")]
PRIMARY_CONDS = [("clean", "L0"), ("t_comb", "L2")]; PRIMARY_METRICS = ["L2_avg", "CR_avg", "MINCLR"]
SECONDARY_COMPARISONS = [("B2_obj_tf_clean", "D2_deepsets_clean"), ("C2_obj_tf_indep", "B2_obj_tf_clean"), ("RT2_rel_tf_temporal", "R2_rel_tf_clean"),
                         ("R2_rel_tf_clean", "Z2_relzero_clean"), ("X1_obj_tf_novel", "B2_obj_tf_clean"), ("X2_obj_tf_countonly", "B2_obj_tf_clean"),
                         ("X3_obj_tf_shuffle", "B2_obj_tf_clean"), ("X2_obj_tf_countonly", "A_ego_mlp")]
EVAL_CONDS = [("clean", "L0")] + [(f"{a}_comb", l) for a in ("t", "i") for l in ("L1", "L2", "L3", "L4")] + \
             [(f"{a}_{k}", l) for a in ("t", "i") for k in ("meas", "drop", "fp") for l in ("L2", "L4")] + \
             [("t_comb", l) for l in ("E1", "E2", "E3")] + [("frag", "L2"), ("frag", "L4"), ("assoc1", "L2"), ("assoc1", "L4"), ("latency", "L1"), ("latency", "L2")]
if SMOKE_V3: EVAL_CONDS = [("clean", "L0"), ("t_comb", "L2"), ("i_comb", "L2"), ("t_comb", "L4"), ("latency", "L1")]
INVARIANT = {"CV_baseline", "A_ego_mlp"}          # ignore object inputs: identical under every object-input condition
METRICS = ["L2_1s", "L2_2s", "L2_3s", "L2_avg", "ADE", "FDE", "CR_1s", "CR_2s", "CR_3s", "CR_avg", "CRI_1s", "CRI_2s", "CRI_3s", "CRI_avg",
           "MINCLR", "NM05", "NM10", "FOT", "FOTI"]
UNITS = "L2/ADE/FDE/MINCLR in m; CR (discrete), CRI (interpolated approximation), NM in % of samples with >=1 annotated future object; FOT/FOTI in s over colliding samples"
EVAL_CACHE = RESULTS_V3 / "eval_cache"; EVAL_CACHE.mkdir(exist_ok=True)

# ------------------------------ geometry ------------------------------
def corners(x, y, yaw, length, width):
    c, s = torch.cos(yaw), torch.sin(yaw); hl, hw = length / 2, width / 2
    dx = torch.stack([hl, -hl, -hl, hl], -1); dy = torch.stack([hw, hw, -hw, -hw], -1)
    return torch.stack([x.unsqueeze(-1) + c.unsqueeze(-1) * dx - s.unsqueeze(-1) * dy, y.unsqueeze(-1) + s.unsqueeze(-1) * dx + c.unsqueeze(-1) * dy], -1)
def overlap(a, b):
    """Separating-axis test for oriented rectangles (...,4,2); touching counts as overlap."""
    a, b = torch.broadcast_tensors(a, b)
    ax = torch.stack([a[..., 1, :] - a[..., 0, :], a[..., 2, :] - a[..., 1, :], b[..., 1, :] - b[..., 0, :], b[..., 2, :] - b[..., 1, :]], -2)
    pa = a @ ax.transpose(-1, -2); pb = b @ ax.transpose(-1, -2)
    return ((pa.amax(-2) >= pb.amin(-2)) & (pb.amax(-2) >= pa.amin(-2))).all(-1)
def clearance(a, b):
    a, b = torch.broadcast_tensors(a, b)
    def pts_to_edges(P, Q):
        A = Q.unsqueeze(-3); AB = torch.roll(Q, -1, -2).unsqueeze(-3) - A; AP = P.unsqueeze(-2) - A
        t = ((AP * AB).sum(-1) / (AB * AB).sum(-1).clamp(min=1e-9)).clamp(0, 1)
        return (AP - t.unsqueeze(-1) * AB).norm(dim=-1).amin((-1, -2))
    ov = overlap(a, b); d = torch.minimum(pts_to_edges(a, b), pts_to_edges(b, a))
    return torch.where(ov, torch.zeros_like(d), d), ov
def wrap_t(a): return torch.atan2(torch.sin(a), torch.cos(a))
def ego_states(traj):
    """Positions and headings at k=0..FUT (k=0 is the anchor pose). Heading follows displacement; kept when the step is < 5 cm."""
    p = torch.cat([torch.zeros_like(traj[:, :1]), traj], 1); d = p[:, 1:] - p[:, :-1]; yaw = torch.zeros(len(traj), device=traj.device); ys = [yaw]
    for k in range(d.shape[1]):
        yaw = torch.where(d[:, k].norm(dim=-1) < 0.05, yaw, torch.atan2(d[:, k, 1], d[:, k, 0])); ys.append(yaw)
    return p, torch.stack(ys, 1)
def ego_boxes(p, yaw):
    x = p[..., 0] + EGO_CENTER_OFFSET * torch.cos(yaw); y = p[..., 1] + EGO_CENTER_OFFSET * torch.sin(yaw)
    return corners(x, y, yaw, torch.full_like(x, EGO_L), torch.full_like(x, EGO_W))
def obj_boxes(b): return corners(b[..., 0], b[..., 1], b[..., 2], b[..., 3], b[..., 4])

@torch.no_grad()
def safety(pred, FS):
    """pred (B,FUT,2). FS = future_scene(...): every annotated object per future frame, independent of model inputs."""
    B = len(pred); p, yaw = ego_states(pred); valid = FS["valid"][:, 1:]
    d, ov = clearance(ego_boxes(p[:, 1:], yaw[:, 1:]).unsqueeze(2), obj_boxes(FS["now"][:, 1:])); ov = ov & valid
    hit = ov.any(-1); d = d.masked_fill(~valid, float("inf")); mc = d.amin((1, 2)); has = valid.any(2).any(1)
    # interpolation: linear position, shortest-arc heading, INTERP_STEPS sub-steps per 0.5 s segment
    seg_hit = hit.clone(); t_first = torch.full((B,), float("inf"), device=pred.device)
    a, b, both = FS["now"][:, :-1], FS["nxt"], FS["both"]
    for k in range(FUT):
        for i in range(1, INTERP_STEPS + 1):
            u = i / INTERP_STEPS
            ego = ego_boxes(p[:, k] + u * (p[:, k + 1] - p[:, k]), yaw[:, k] + u * wrap_t(yaw[:, k + 1] - yaw[:, k]))
            ob = a[:, k] + u * (b[:, k] - a[:, k]); ob[..., 2] = a[:, k, :, 2] + u * wrap_t(b[:, k, :, 2] - a[:, k, :, 2])
            h = (overlap(ego.unsqueeze(1), obj_boxes(ob)) & both[:, k]).any(-1)
            if i == INTERP_STEPS: h = h | hit[:, k]                      # endpoint includes objects first annotated there
            seg_hit[:, k] |= h; t_first = torch.where(h & ~torch.isfinite(t_first), torch.full_like(t_first, (k + u) * 0.5), t_first)
    nan = torch.full((B,), float("nan"), device=pred.device); out = {}
    for tag, hh in (("CR", hit), ("CRI", seg_hit)):
        for sec, k in ((1, 2), (2, 4), (3, 6)): out[f"{tag}_{sec}s"] = torch.where(has, 100.0 * hh[:, :k].any(1).float(), nan)
        out[f"{tag}_avg"] = (out[f"{tag}_1s"] + out[f"{tag}_2s"] + out[f"{tag}_3s"]) / 3
    out["MINCLR"] = torch.where(has, mc, nan)
    for tag, thr in zip(("NM05", "NM10"), NEAR_MISS): out[tag] = torch.where(has, 100.0 * (mc <= thr).float(), nan)
    out["FOT"] = torch.where(hit.any(1), (hit.float().argmax(1) + 1).float() * 0.5, nan)
    out["FOTI"] = torch.where(torch.isfinite(t_first), t_first, nan)
    return out

def traj(pred, fut):
    e = torch.linalg.norm(pred - fut, dim=-1)
    return dict(L2_1s=e[:, 1], L2_2s=e[:, 3], L2_3s=e[:, 5], L2_avg=e[:, [1, 3, 5]].mean(1), ADE=e.mean(1), FDE=e[:, -1])

def _test_geometry():
    z = torch.zeros(1, device=DEVICE); o = torch.ones(1, device=DEVICE); box = lambda x, y: corners(z + x, z + y, z, 2 * o, 2 * o)
    d, ov = clearance(box(0, 0), box(5, 0)); check("geometry: clearance of separated squares", abs(float(d) - 3) < 1e-5 and not bool(ov))
    check("geometry: overlap gives zero clearance", float(clearance(box(0, 0), box(1, 1))[0]) == 0)
    pred = torch.stack([torch.arange(1, 7.0, device=DEVICE) * 10, torch.zeros(6, device=DEVICE)], -1)[None]        # ego 20 m/s
    now = torch.zeros(1, 7, 1, 5, device=DEVICE); now[..., 0] = 15; now[..., 3:] = 0.5                              # object between waypoints 1 and 2
    FS = dict(now=now, valid=torch.ones(1, 7, 1, dtype=torch.bool, device=DEVICE), nxt=now[:, 1:], both=torch.ones(1, 6, 1, dtype=torch.bool, device=DEVICE))
    r = safety(pred, FS); check("geometry: crossing between waypoints is found only by interpolation", float(r["CR_3s"]) == 0 and float(r["CRI_3s"]) == 100)
_test_geometry()

# ------------------------------ run discovery and cache identity ------------------------------
RUN_STATUS, VALID = [], {}
for name in MODELS_V3:
    for seed in ([0] if name == "CV_baseline" else SEEDS_V3):
        if name == "CV_baseline": VALID[(name, seed)] = "no-checkpoint"; continue
        rd = run_dir(name, seed); st = "missing"
        if (rd / "DONE.json").exists() and (rd / "best.pt").exists():
            dj = json.load(open(rd / "DONE.json")); h = file_sha(rd / "best.pt")
            if dj.get("complete") and dj.get("cfg_id") == cfg_id(name, seed) and dj.get("ckpt_sha") == h: st = "complete"; VALID[(name, seed)] = h
            else: st = "REJECTED (config or checkpoint mismatch)"
        elif (rd / "history.csv").exists(): st = "incomplete"
        RUN_STATUS.append(dict(model=name, seed=seed, status=st))
pd.DataFrame(RUN_STATUS).to_csv(RESULTS_V3 / "run_status.csv", index=False)
EVAL_CODE = code_fp(observe, make_field, cond_field, future_scene, safety, clearance, overlap, ego_states, ego_boxes, traj, fwd, apply_view)

def eval_id(name, seed, cond, draws):
    return sha(dict(data=DATA_V3_ID, ckpt=VALID[(name, seed)], code=EVAL_CODE, cond=cond, draws=draws, interp=INTERP_STEPS, near=NEAR_MISS,
                    ego=[EGO_L, EGO_W, EGO_CENTER_OFFSET], bs=EVAL_BS, n_test=split_size("test"), metrics=METRICS))
def cache_path(name, seed, cond, draws): return EVAL_CACHE / f"{name}_s{seed}_{cond['kind']}_{cond['level']}_{eval_id(name, seed, cond, draws)}.npz"

_MODEL_CACHE = {}
def loaded(name, seed):
    if (name, seed) not in _MODEL_CACHE:
        m = build_model(name)
        if name != "CV_baseline": m.load_state_dict(torch.load(run_dir(name, seed) / "best.pt", map_location=DEVICE, weights_only=False)["model"])
        _MODEL_CACHE[(name, seed)] = m.eval()
    return _MODEL_CACHE[(name, seed)]

@torch.no_grad()
def evaluate(cond, pairs, draws=EVAL_DRAWS):
    """Per-sample metrics {(model,seed): {metric: array}} for one condition. All pairs see identical corrupted inputs.
    Per-sample values are averaged over draws. Returns only what finished within the time budget."""
    draws = 1 if cond["kind"] in ("clean", "latency") else draws; out, todo = {}, []
    for pr in pairs:
        f = cache_path(*pr, cond, draws)
        if f.exists(): out[pr] = dict(np.load(f))
        else: todo.append(pr)
    if not todo or time_left_h() < MIN_HOURS_EVAL: return out
    sp = SPLITS_V3["test"]; N = split_size("test"); acc = {pr: [] for pr in todo}
    for dr in range(draws):
        fld = cond_field(WORLD, cond, dr); batches = {pr: defaultdict(list) for pr in todo}
        gens = {pr: torch.Generator(device=DEVICE).manual_seed(777 + dr) for pr in todo}
        for i in range(0, N, EVAL_BS):
            sl = slice(i, min(N, i + EVAL_BS)); s, f = sp["s"][sl], sp["f"][sl]
            objs, mask, rel = observe(WORLD, s, f, fld, cond["sigma"], cond["n"], cond["d"]); FS = future_scene(WORLD, s, f)
            for pr in todo:
                pred = fwd(loaded(*pr), MODELS_V3[pr[0]], sp["ego"][sl], objs, mask, rel, gens[pr])
                if pred.shape != sp["fut"][sl].shape or not torch.isfinite(pred).all(): raise FloatingPointError(f"bad predictions from {pr}")
                for k, v in {**traj(pred, sp["fut"][sl]), **safety(pred, FS)}.items(): batches[pr][k].append(v.float().cpu())
        for pr in todo: acc[pr].append({k: torch.cat(v).numpy() for k, v in batches[pr].items()})
    for pr in todo:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            arr = {k: np.nanmean(np.stack([a[k] for a in acc[pr]]), 0) for k in METRICS}
        atomic_npz(cache_path(*pr, cond, draws), **arr); out[pr] = arr
    return out

# ------------------------------ hierarchical paired bootstrap (seeds x scenes) ------------------------------
def test_scene_index(): sc = SPLITS_V3["test"]["s"][:split_size("test")].cpu().numpy(); return np.unique(sc, return_inverse=True)[1]
def hier_boot(A, inv, B=None, n_boot=N_BOOT, seed=0):
    """A, B: (n_seeds, n_samples). Paired: rows are matched seeds, columns identical samples. Resamples seeds and whole scenes."""
    D = A if B is None else A - B; R = D.shape[0]; G = int(inv.max()) + 1; ok = np.isfinite(D)
    S = np.stack([np.bincount(inv, np.where(ok[r], D[r], 0), G) for r in range(R)]); C = np.stack([np.bincount(inv, ok[r].astype(float), G) for r in range(R)])
    rng = np.random.default_rng(seed); Ws = rng.multinomial(R, [1 / R] * R, size=n_boot); Wt = rng.multinomial(G, [1 / G] * G, size=n_boot)
    with np.errstate(invalid="ignore", divide="ignore"):
        per = (Wt @ S.T) / (Wt @ C.T); boot = (Ws * per).sum(1) / R; point = np.mean(S.sum(1) / C.sum(1))
    boot = boot[np.isfinite(boot)]
    if not len(boot) or not np.isfinite(point): return None
    p = min(1.0, 2 * min((1 + (boot <= 0).sum()) / (1 + len(boot)), (1 + (boot >= 0).sum()) / (1 + len(boot))))
    lo, hi = np.percentile(boot, [2.5, 97.5]); return dict(estimate=float(point), ci_low=float(lo), ci_high=float(hi), p_boot=float(p), n_seeds=R, n_scenes=G)
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty_like(p); run = 0.0
    for r, i in enumerate(o): run = max(run, (len(p) - r) * p[i]); out[i] = min(1.0, run)
    return out

# ------------------------------ main ------------------------------
def main_eval():
    pairs = list(VALID)
    if not any(n != "CV_baseline" for n, _ in pairs):
        print(f"No valid completed checkpoints in {RUNS_V3}. Train with Cell 7 (same SMOKE_V3 setting). Nothing evaluated."); return None
    RES = {}                                                    # (model, seed, kind, level) -> per-sample arrays
    clean = evaluate(get_cond("clean"), pairs)
    for pr, a in clean.items():
        RES[(*pr, "clean", "L0")] = a
        if pr[0] in INVARIANT:
            for kind, lvl in EVAL_CONDS[1:]: RES[(*pr, kind, lvl)] = a
    for kind, lvl in EVAL_CONDS[1:]:
        for pr, a in evaluate(get_cond(kind, lvl), [p for p in pairs if p[0] not in INVARIANT]).items(): RES[(*pr, kind, lvl)] = a
        say(f"evaluated {kind} {lvl} | left={time_left_h():.2f}h")
    expected = len(pairs) * len(EVAL_CONDS)
    if not RES: print("No evaluation finished (time budget). Re-run: finished conditions are cached."); return None
    if len(RES) < expected: say(f"WARNING: PARTIAL evaluation {len(RES)}/{expected}")

    rows = []
    for (m, s, kind, lvl), a in RES.items():
        r = dict(model=m, seed=s, kind=kind, level=lvl, n_samples=len(a["L2_avg"]))
        for k in METRICS:
            v = a[k]; n = int(np.isfinite(v).sum()); r[k] = float(np.nanmean(v)) if n else float("nan"); r[f"n_{k}"] = n
        r["frac_no_future_objects"] = float(np.mean(~np.isfinite(a["MINCLR"]))); rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(RESULTS_V3 / "results_per_model_seed.csv", index=False)
    agg = df.groupby(["model", "kind", "level"])[METRICS].agg(["mean", "std"]); agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.join(df.groupby(["model", "kind", "level"]).seed.nunique().rename("n_seeds")).reset_index(); agg.to_csv(RESULTS_V3 / "results_aggregated.csv", index=False)

    with torch.no_grad():                                        # logged human trajectory through the same safety code
        sp = SPLITS_V3["test"]; acc = defaultdict(list)
        for i in range(0, split_size("test"), EVAL_BS):
            sl = slice(i, min(split_size("test"), i + EVAL_BS))
            for k, v in safety(sp["fut"][sl], future_scene(WORLD, sp["s"][sl], sp["f"][sl])).items(): acc[k].append(v.cpu())
    gt = {}
    for k, v in acc.items():
        a = torch.cat(v).numpy(); gt[k] = float(np.nanmean(a)) if np.isfinite(a).any() else None
    atomic_json(gt, RESULTS_V3 / "logged_trajectory_reference.json")
    if gt.get("CR_avg") is not None and gt["CR_avg"] > 1.0:
        say(f"WARNING: the logged human trajectory has CR_avg={gt['CR_avg']:.2f}% (expected ~0). Check EGO_L, EGO_W and EGO_CENTER_OFFSET before reporting any collision number.")

    inv = test_scene_index()
    def matrix(m, kind, lvl, met, seeds):
        return np.stack([RES[(m, s, kind, lvl)][met] for s in seeds])
    def seeds_of(m, kind, lvl): return sorted(s for (mm, s, k, l) in RES if (mm, k, l) == (m, kind, lvl))
    ci = []
    for m in df.model.unique():
        for kind, lvl in EVAL_CONDS:
            sd = seeds_of(m, kind, lvl)
            for met in PRIMARY_METRICS + ["CRI_avg"]:
                r = hier_boot(matrix(m, kind, lvl, met, sd), inv) if sd else None
                if r: r.pop("p_boot"); ci.append(dict(model=m, kind=kind, level=lvl, metric=met, **r))
    ci = pd.DataFrame(ci); ci.to_csv(RESULTS_V3 / "model_confidence_intervals.csv", index=False)

    comps = []
    for family, pairs_, conds in (("primary", PRIMARY_COMPARISONS, PRIMARY_CONDS),
                                  ("secondary", PRIMARY_COMPARISONS, [c for c in EVAL_CONDS if c not in PRIMARY_CONDS]),
                                  ("secondary", SECONDARY_COMPARISONS, PRIMARY_CONDS)):
        for a, b in pairs_:
            for kind, lvl in conds:
                common = sorted(set(seeds_of(a, kind, lvl)) & set(seeds_of(b, kind, lvl)))
                for met in PRIMARY_METRICS:
                    r = None
                    if len(common) >= 1:
                        Am, Bm = matrix(a, kind, lvl, met, common), matrix(b, kind, lvl, met, common); r = hier_boot(Am, inv, Bm)
                    if r is None: continue
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        d = np.nanmean(Am - Bm, 1); base = float(np.nanmean(Bm))
                    sd = d.std(ddof=1) if len(d) > 1 else float("nan")
                    comps.append(dict(family=family, model_a=a, model_b=b, kind=kind, level=lvl, metric=met, **r,
                        rel_diff_pct=100 * r["estimate"] / base if base else float("nan"), dz_over_seeds=float(d.mean() / sd) if sd and sd > 0 else float("nan"),
                        p_seed_ttest_supplementary=float(sps.ttest_1samp(d, 0).pvalue) if sd and sd > 0 else float("nan")))
    comps = pd.DataFrame(comps)
    if len(comps):
        comps["p_holm"] = np.nan
        for met in PRIMARY_METRICS:                              # family = primary comparisons x primary conditions, per metric
            ix = comps.index[(comps.family == "primary") & (comps.metric == met) & (comps.n_seeds >= 2)]
            if len(ix): comps.loc[ix, "p_holm"] = holm(comps.loc[ix, "p_boot"].values)
        comps.to_csv(RESULTS_V3 / "paired_comparisons.csv", index=False)
    prim = comps[comps.family == "primary"] if len(comps) else comps
    missing = [f"{a} vs {b}" for a, b in PRIMARY_COMPARISONS if not len(prim) or not ((prim.model_a == a) & (prim.model_b == b)).any()]
    if missing: say(f"WARNING: primary comparisons not available: {missing}")

    disp = {n: s["disp"] for n, s in MODELS_V3.items()}
    def tex(tb, name):
        tb.to_csv(RESULTS_V3 / f"{name}.csv", index=False)
        try: (RESULTS_V3 / f"{name}.tex").write_text(tb.to_latex(index=False, escape=True, float_format="%.4g"))
        except ImportError as e: say(f"LaTeX export skipped ({e})")
    fmt = lambda x: "n/a" if not len(x.dropna()) else f"{x.mean():.3f} ± {x.std(ddof=1) if len(x.dropna()) > 1 else 0:.3f}"
    cl = df[df.kind == "clean"]
    t1 = pd.DataFrame([dict(model=disp[m], n_seeds=g.seed.nunique(), **{k: fmt(g[k]) for k in ["L2_1s", "L2_2s", "L2_3s", "L2_avg", "ADE", "FDE", "CR_1s", "CR_2s", "CR_3s", "CR_avg", "CRI_avg", "MINCLR", "NM05", "NM10", "FOT"]}) for m, g in cl.groupby("model")])
    tex(t1, "table1_clean")
    tex(pd.DataFrame([dict(model=disp[m], condition=f"{k} {l}", n_seeds=g.seed.nunique(), **{x: fmt(g[x]) for x in ["L2_avg", "CR_avg", "CRI_avg", "MINCLR"]}) for (m, k, l), g in df[df.kind != "clean"].groupby(["model", "kind", "level"])]), "table2_robustness")
    if len(prim): tex(prim.drop(columns="family").assign(model_a=prim.model_a.map(disp), model_b=prim.model_b.map(disp)), "table3_primary_comparisons")

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False})
    def save(n): plt.tight_layout(); plt.savefig(FIGS_V3 / f"{n}.png", dpi=300); plt.savefig(FIGS_V3 / f"{n}.pdf"); plt.close()
    mains = [m for m in MODELS_V3 if m in set(df.model) and MODELS_V3[m]["group"] != "ablation"]
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True)
    for c, (fam, title) in enumerate((("t", "temporal corruption"), ("i", "independent corruption"))):
        levels = [("clean", "L0")] + [(f"{fam}_comb", l) for l in ("L1", "L2", "L3", "L4")]
        for r, met in enumerate(("L2_avg", "CR_avg")):
            for m in mains:
                y = [df[(df.model == m) & (df.kind == k) & (df.level == l)][met].mean() for k, l in levels]
                if np.isfinite(y).any(): ax[r, c].plot(range(5), y, "o-", ms=3, label=disp[m])
            ax[r, c].set_title(title if r == 0 else ""); ax[r, c].set_ylabel(met); ax[r, c].set_xticks(range(5), ["clean", "L1", "L2", "L3", "L4"])
    ax[0, 0].legend(fontsize=6); save("fig_robustness")
    if len(prim):
        fig, axes = plt.subplots(1, len(PRIMARY_METRICS), figsize=(12, 4.5), sharey=True)
        lab = sorted({f"{disp[r.model_a]} − {disp[r.model_b]} [{r.kind}]" for r in prim.itertuples()})
        for ax_, met in zip(axes, PRIMARY_METRICS):
            for r in prim[prim.metric == met].itertuples():
                y = lab.index(f"{disp[r.model_a]} − {disp[r.model_b]} [{r.kind}]"); ax_.errorbar(r.estimate, y, xerr=[[max(0, r.estimate - r.ci_low)], [max(0, r.ci_high - r.estimate)]], fmt="ko", ms=3, capsize=2)
            ax_.axvline(0, color="gray", lw=0.8); ax_.set_title(f"Δ {met} (95% CI)")
        axes[0].set_yticks(range(len(lab)), lab, fontsize=7); save("fig_primary_differences")
    for name_, models_, conds_ in (("fig_ablation", ["A_ego_mlp", "B2_obj_tf_clean", "X1_obj_tf_novel", "X2_obj_tf_countonly", "X3_obj_tf_shuffle"], [("clean", "L0"), ("t_comb", "L2")]),
                                   ("fig_latency", mains, [("clean", "L0"), ("latency", "L1"), ("latency", "L2")])):
        ms = [m for m in models_ if m in set(df.model)]
        if not ms: continue
        fig, ax_ = plt.subplots(figsize=(10, 3.6)); w = 0.8 / len(conds_)
        for j, (k, l) in enumerate(conds_):
            y = [df[(df.model == m) & (df.kind == k) & (df.level == l)].L2_avg.mean() for m in ms]
            ax_.bar(np.arange(len(ms)) + j * w, y, w, label=f"{k} {l}")
        ax_.set_xticks(np.arange(len(ms)) + 0.4 - w / 2, [disp[m] for m in ms], rotation=30, ha="right", fontsize=7); ax_.set_ylabel("L2_avg (m)"); ax_.legend(); save(name_)

    atomic_json(dict(data_id=DATA_V3_ID, eval_code=EVAL_CODE, smoke=SMOKE_V3, draws=EVAL_DRAWS, n_boot=N_BOOT, interp_steps=INTERP_STEPS, ego_center_offset=EGO_CENTER_OFFSET,
        conditions=[get_cond(k, l) for k, l in EVAL_CONDS], primary=dict(comparisons=PRIMARY_COMPARISONS, conditions=PRIMARY_CONDS, metrics=PRIMARY_METRICS),
        metric_units=UNITS, complete=len(RES), expected=expected, env=dict(python=platform.python_version(), torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, finished=datetime.datetime.now().isoformat())), RESULTS_V3 / "eval_config.json")
    zpath = ROOT_V3 / f"bundle{'_smoke' if SMOKE_V3 else ''}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for base in (RESULTS_V3, FIGS_V3, MANIFEST_V3):          # RESULTS_V3 includes the per-seed per-sample arrays
            for f in sorted(base.rglob("*")):
                if f.is_file(): z.write(f, f.relative_to(ROOT_V3))
        for pr in VALID:
            if pr[0] != "CV_baseline":
                for f in run_dir(*pr).glob("*"):
                    if f.name != "last.pt": z.write(f, f.relative_to(ROOT_V3))
    say(f"Cell 8 done -> {zpath} | {len(RES)}/{expected} evaluations")
    return df

from collections import defaultdict
DF_V3 = main_eval()
if DF_V3 is not None:
    print(DF_V3[DF_V3.kind == "clean"].groupby("model")[["L2_avg", "CR_avg", "CRI_avg", "MINCLR"]].mean().round(3).to_string())
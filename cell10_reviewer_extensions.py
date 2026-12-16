# =====================================================================
# CELL 10 (v3) - reviewer-response extensions. Adds the following WITHOUT editing Cells 6-9:
#   A. realistic perception failures: distance-dependent misses; nearest- and lead-object misses (with a random-object control);
#      false positives placed on the ego path (with the default disc placement as control); systematic position/heading bias;
#      a blind (no objects) input
#   B. dense dropout grid for BOTH protocols, so crossovers are reported as ranges, not points
#   C. extra baselines: size-matched ego-only MLP, token-masking Obj-TF, weight-decay Obj-TF (selected on VALIDATION only)
#   D. scenario breakdown: standing / stopping / cruising / turning, lead present / absent / within 20 m
#   E. scene-level sign-flip permutation tests + Welch over seeds + Holm; ego-fallback analysis; manifest; refreshed ZIP
# Needs Cells 1, 6, 7 (DEFINE_ONLY_V3 = True is fine) and Cell 8 in the SAME session. Cell 9 is not needed.
# Everything is cached and resumable. Scope is unchanged: annotation-derived inputs, synthetic errors, open-loop evaluation.
# =====================================================================
import math, json, hashlib, zipfile, warnings
from collections import defaultdict
from types import SimpleNamespace
import numpy as np, pandas as pd, torch, torch.nn as nn, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats as sps

_REQ = ["WORLD", "SPLITS_V3", "DATA_V3", "DATA_V3_ID", "observe", "make_field", "_markov", "_ar1", "_to_ego", "future_scene", "safety", "traj", "fwd",
        "loaded", "evaluate", "get_cond", "hier_boot", "holm", "test_scene_index", "VALID", "INVARIANT", "MODELS_V3", "_spec", "run_training",
        "run_dir", "cfg_id", "count_params", "ObjTransformer", "ES", "FUT", "RANGE_M", "EVAL_BS", "EVAL_DRAWS", "EVAL_CODE", "METRICS",
        "PRIMARY_COMPARISONS", "PRIMARY_CONDS", "PRIMARY_METRICS", "split_size", "time_left_h", "MIN_HOURS_EVAL", "RESULTS_V3", "FIGS_V3",
        "MANIFEST_V3", "ROOT_V3", "SMOKE_V3", "SEEDS_V3", "check", "say", "sha", "code_fp", "file_sha", "atomic_npz", "atomic_json", "DEVICE",
        "RHO", "DROP_STAY", "WEIGHT_DECAY", "LEVELS_V3", "run_dir"]
_miss = [n for n in _REQ if n not in globals()]
if _miss: raise RuntimeError(f"Run Cells 1, 6, 7 and 8 first (same session). Missing: {_miss}")

# ------------------------------ configuration ------------------------------
RUN_EXTRA_TRAINING = True            # C: trains up to 4 extra models x seeds; set False to skip (evaluation of A, B, D, E still runs)
TOKMASK_P = 0.3                      # training-time probability of hiding each object token
WD_MULTS = (10.0, 100.0)             # weight-decay multipliers on Cell 1's WEIGHT_DECAY (sweep points)
EXTRA_SEEDS = list(SEEDS_V3)
X_DRAWS = EVAL_DRAWS
N_PERM = 2000 if SMOKE_V3 else 20000
P_DIST = (0.1, 0.3, 0.5)             # mean miss probability, distance-dependent (matched to the uniform marginal)
Q_TARGET = (0.5, 1.0)                # probability that the targeted object is missed in a frame (persistent)
N_FP = (8, 24); FP_SIGMA = 0.5       # false positives carry L2-level noise so they are not trivially consistent tracks
BIAS_LEVELS = {"B1": (0.5, 1.0), "B2": (1.0, 2.0), "B3": (2.0, 4.0)}      # (m forward AND m left, degrees of rotation about the ego)
DROP_GRID = [0.1, 0.3, 0.5, 0.7, 0.9] if SMOKE_V3 else [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
LEAD_HALF_W, LEAD_MAX = 2.0, 60.0    # lead object: ahead of the ego, |lateral| < 2 m, within 60 m
PATH_R, PATH_DELTA = (6.0, min(35.0, float(RANGE_M))), 0.12      # path false positives: 6-35 m ahead, +-0.12 rad around the ego heading
MIN_SCENARIO_SAMPLES = 40
XROOT = RESULTS_V3 / "extra"; XCACHE = ROOT_V3 / ("extra_cache_smoke" if SMOKE_V3 else "extra_cache")
for _d in (XROOT, XCACHE): _d.mkdir(parents=True, exist_ok=True)
INV = test_scene_index()
def xseed(tag, draw): return 200_000 + int(hashlib.sha256(str(tag).encode()).hexdigest()[:6], 16) % 700_000 + int(draw)
def _sec(t): say("=" * 12 + f" {t} " + "=" * 12)

# >>> BUILDERS (new corruption types; they only produce inputs for Cell 6's observe(), which is unchanged)
_GEO = {}
@torch.no_grad()
def geom():
    """Ground-truth geometry used to decide WHICH objects are missed. Built once."""
    if _GEO: return _GEO
    W = WORLD; fr = torch.arange(W.NF, device=DEVICE)
    rc = W.row.clamp(min=0); ego = W.ego[W.inst_scene]                                        # per (instance, frame): (NI,NF,.)
    dist = (W.xy[rc] - ego[..., :2]).norm(dim=-1)
    ids = W.fobj; rws = W.row[ids.clamp(min=0), fr.view(1, -1, 1)]                            # per (scene, frame, slot): (NS,NF,M)
    v = (ids >= 0) & (rws >= 0); dd = W.xy[rws.clamp(min=0)] - W.ego[..., :2].unsqueeze(2)
    h = W.ego[..., 2].unsqueeze(-1); c, s = torch.cos(h), torch.sin(h)
    _GEO.update(ok=W.row >= 0, dist=dist, ids=ids, v=v, dist_sf=dd.norm(dim=-1), ex=c * dd[..., 0] + s * dd[..., 1], ey=-s * dd[..., 0] + c * dd[..., 1])
    return _GEO

@torch.no_grad()
def miss_distance(seed, p_mean, gamma=2.0, temporal=True):
    """Miss probability grows with distance (~ d^gamma). The scale is bisected so the mean over in-range annotated objects equals p_mean
    (same marginal as the uniform dropout it is compared with). Persistence comes from an AR(1) latent (rho = RHO) thresholded per object-frame."""
    GEO = geom(); inr = GEO["ok"] & (GEO["dist"] < RANGE_M)
    w = GEO["dist"].clamp(min=1.0) ** gamma; w = w / w[inr].mean(); lo, hi = 0.0, 100.0
    for _ in range(50):
        k = (lo + hi) / 2; m = (k * w[inr]).clamp(max=0.99).mean(); lo, hi = (k, hi) if float(m) < p_mean else (lo, k)
    p = (k * w).clamp(0, 0.99).float(); g = torch.Generator(device=DEVICE).manual_seed(int(seed))
    e = torch.randn(WORLD.NI, WORLD.NF, 1, device=DEVICE, generator=g); z = (_ar1(e, RHO) if temporal else e)[..., 0]
    return z < math.sqrt(2) * torch.erfinv((2 * p - 1).clamp(-1 + 1e-7, 1 - 1e-7))

@torch.no_grad()
def miss_target(seed, which, q, temporal=True):
    """One object per (scene, frame) is the target: 'nearest' to the ego, 'lead' (nearest ahead in the ego corridor) or 'random' (control).
    The target is missed with probability q per frame, persistently (same Markov chain as the standard dropout). Returns (extra_miss (NI,NF), target id (NS,NF))."""
    GEO = geom(); NS, NF, M = GEO["ids"].shape; INF = float("inf"); g = torch.Generator(device=DEVICE).manual_seed(int(seed))
    valid = GEO["v"] & (GEO["dist_sf"] < RANGE_M)
    if which == "nearest": key = torch.where(valid, GEO["dist_sf"], torch.full_like(GEO["dist_sf"], INF))
    elif which == "lead":
        ok = valid & (GEO["ex"] > 0) & (GEO["ey"].abs() < LEAD_HALF_W) & (GEO["ex"] < LEAD_MAX); key = torch.where(ok, GEO["ex"], torch.full_like(GEO["ex"], INF))
    elif which == "random":
        r = torch.rand(NS, NF, M, device=DEVICE, generator=g).double(); key = torch.where(valid, r, torch.full_like(r, INF))
    else: raise ValueError(which)
    kmin, j = key.min(-1); tid = torch.where(torch.isfinite(kmin), GEO["ids"].gather(-1, j.unsqueeze(-1)).squeeze(-1), torch.full_like(j, -1))
    u = torch.rand(NS, NF, device=DEVICE, generator=g); p = torch.full((NS,), float(q), device=DEVICE)
    a = torch.maximum(p, torch.full_like(p, DROP_STAY)) if temporal else p
    sel = _markov(u, p, a) & (tid >= 0); ff = torch.arange(NF, device=DEVICE).expand(NS, NF)
    extra = torch.zeros(WORLD.NI, NF, dtype=torch.bool, device=DEVICE); extra[tid[sel], ff[sel]] = True
    return extra, tid

@torch.no_grad()
def path_ghosts(fld, seed):
    """Re-places false positives: at birth each ghost sits PATH_R metres ahead of the ego, within +-PATH_DELTA rad of its heading (an in-path phantom).
    Only the birth position changes (via the uniforms that observe() reads); heading, speed, class, noise and lifetime are untouched."""
    g = torch.Generator(device=DEVICE).manual_seed(int(seed)); shp = fld["gu"].shape[:3]; gu = fld["gu"].clone()
    r = PATH_R[0] + (PATH_R[1] - PATH_R[0]) * torch.rand(shp, device=DEVICE, generator=g)
    dl = (torch.rand(shp, device=DEVICE, generator=g) * 2 - 1) * PATH_DELTA
    th = torch.remainder(WORLD.ego[..., 2].unsqueeze(1) + dl.double(), 2 * math.pi)
    gu[..., 0] = ((r / RANGE_M) ** 2).float(); gu[..., 1] = (th / (2 * math.pi)).float().clamp(max=1 - 1e-7)
    return dict(fld, gu=gu)

_BW = {}
@torch.no_grad()
def biased_world(m, rot_deg):
    """Copy of the world whose boxes are shifted by (m forward, m left) and rotated by rot_deg about the ego pose of the keyframe in which they are
    observed (a calibration/pose error). Labels (future_scene) are always read from the unbiased WORLD."""
    if (m, rot_deg) in _BW: return _BW[(m, rot_deg)]
    a_s = torch.from_numpy(DATA_V3["a_s"]).to(DEVICE); a_f = torch.from_numpy(DATA_V3["a_f"]).to(DEVICE)
    pose = WORLD.ego[a_s, a_f]; h = pose[:, 2]; c, s = torch.cos(h), torch.sin(h); dl = math.radians(rot_deg); cd, sd = math.cos(dl), math.sin(dl)
    rel = WORLD.xy - pose[:, :2]; rot = torch.stack([cd * rel[:, 0] - sd * rel[:, 1], sd * rel[:, 0] + cd * rel[:, 1]], 1)
    shift = torch.stack([c * m - s * m, s * m + c * m], 1)
    W2 = SimpleNamespace(**vars(WORLD)); W2.xy = pose[:, :2] + rot + shift; W2.yaw = WORLD.yaw + dl; _BW[(m, rot_deg)] = W2
    return W2

def base_field(tag, draw, temporal=True):
    """Standard Cell 6 field with no dropout (p = 0); the new corruptions are layered on top. Same tag + draw -> same innovations for every model."""
    return make_field(WORLD, xseed(tag, draw), p=0.0, temporal=temporal)
def _with_miss(fld, extra): return dict(fld, miss=fld["miss"] | extra)
# <<< BUILDERS

# ------------------------------ condition specs ------------------------------
def make_specs():
    S = []
    def add(group, param, build, **sig): S.append(dict(id=f"{group}_{param}", group=group, param=param, build=build, sig=dict(group=group, param=param, **sig)))
    for p in P_DIST:
        add("dist_miss", p, lambda dr, p=p: (WORLD, _with_miss(base_field(f"dist{p}", dr), miss_distance(xseed(f"dist{p}m", dr), p)), 0.0, 0), gamma=2.0, rho=RHO)
    for which in ("nearest", "lead", "random"):
        for q in Q_TARGET:
            add(f"{which}_miss", q, lambda dr, w=which, q=q: (WORLD, _with_miss(base_field(f"tgt{q}", dr), miss_target(xseed(f"tgt{w}{q}", dr), w, q)[0]), 0.0, 0),
                lead=[LEAD_HALF_W, LEAD_MAX], stay=DROP_STAY)
    for place in ("path", "disc"):
        for n in N_FP:
            add(f"{place}fp", n, lambda dr, n=n, place=place: (WORLD, (path_ghosts(base_field(f"fp{n}", dr), xseed(f"fpp{n}", dr)) if place == "path" else base_field(f"fp{n}", dr)), FP_SIGMA, n),
                sigma=FP_SIGMA, path=[PATH_R, PATH_DELTA])
    for lv, (m, rd) in BIAS_LEVELS.items():
        add("bias", lv, lambda dr, m=m, rd=rd: (biased_world(m, rd), base_field("bias", dr), 0.0, 0), offset=m, rot=rd)
    def blind(dr):
        f = base_field("blind", dr); return WORLD, dict(f, miss=torch.ones_like(f["miss"])), 0.0, 0
    add("blind", "all", blind)
    return S
SPEC_GROUPS = [("dist_miss", "distance-dependent misses (mean p)"), ("nearest_miss", "nearest object missed (q)"), ("lead_miss", "lead object missed (q)"),
               ("random_miss", "random object missed (q) [control]"), ("pathfp", "false positives on path (n)"), ("discfp", "false positives in disc (n) [control]"),
               ("bias", "systematic bias level")]

# ------------------------------ extra models (C) ------------------------------
_TARGET_PARAMS = count_params(ObjTransformer()); LARGE_LAYERS = 4
def _ego_params(d, L=LARGE_LAYERS): return 12 * d + d + (L - 1) * (d * d + d) + d * FUT * 2 + FUT * 2
LARGE_WIDTH = min(range(32, 2048), key=lambda d: abs(_ego_params(d) - _TARGET_PARAMS))
class EgoMLPLarge(nn.Module):
    """Ego-only MLP with (almost) the parameter count of the object Transformers: separates capacity from object information."""
    def __init__(s, d=LARGE_WIDTH, L=LARGE_LAYERS, drop=0.1):
        super().__init__(); s.register_buffer("es", ES.clone()); layers = [nn.Linear(12, d), nn.GELU()]
        for _ in range(L - 1): layers += [nn.Dropout(drop), nn.Linear(d, d), nn.GELU()]
        s.net = nn.Sequential(*layers, nn.Linear(d, FUT * 2))
    def forward(s, ego, objs, mask): return s.net(ego / s.es).view(len(ego), FUT, 2) * 10
class ObjTransformerTokMask(ObjTransformer):
    """Obj-TF trained on clean data with random token masking (a plain regulariser, no corruption model). Evaluation uses all tokens."""
    def forward(s, ego, objs, mask):
        if s.training: mask = mask & (torch.rand(mask.shape, device=mask.device) > TOKMASK_P)
        return super().forward(ego, objs, mask)
EXTRA_WD = {f"B4_obj_tf_wd{int(k)}": WEIGHT_DECAY * k for k in WD_MULTS}
EXTRA_SPECS = {"A2_ego_mlp_large": _spec(EgoMLPLarge, "clean", "Ego-MLP (size-matched)", "extra"),
               "B3_obj_tf_tokmask": _spec(ObjTransformerTokMask, "clean", "Obj-TF token-mask", "extra"),
               **{n: _spec(ObjTransformer, "clean", f"Obj-TF wd x{n.split('wd')[1]}", "extra") for n in EXTRA_WD}}
MODELS_V3.update(EXTRA_SPECS); INVARIANT.add("A2_ego_mlp_large")
if "_ORIG_CFG_ID" not in globals(): _ORIG_CFG_ID = cfg_id           # weight decay is part of the run identity, so lookups must see the right value
def cfg_id(name, seed):
    if name in EXTRA_WD:
        old = globals()["WEIGHT_DECAY"]; globals()["WEIGHT_DECAY"] = EXTRA_WD[name]
        try: return _ORIG_CFG_ID(name, seed)
        finally: globals()["WEIGHT_DECAY"] = old
    return _ORIG_CFG_ID(name, seed)

def refresh_valid(name, seed):
    rd = run_dir(name, seed)
    if (rd / "DONE.json").exists() and (rd / "best.pt").exists():
        dj = json.load(open(rd / "DONE.json")); h = file_sha(rd / "best.pt")
        if dj.get("complete") and dj.get("cfg_id") == cfg_id(name, seed) and dj.get("ckpt_sha") == h: VALID[(name, seed)] = h; return True
    return False

def train_extras():
    status = {}
    try:
        for seed in EXTRA_SEEDS:
            for name in EXTRA_SPECS:
                old = globals()["WEIGHT_DECAY"]; globals()["WEIGHT_DECAY"] = EXTRA_WD.get(name, old)
                try: status[(name, seed)] = run_training(name, seed)
                finally: globals()["WEIGHT_DECAY"] = old
                if status[(name, seed)] == "paused": raise StopIteration
    except StopIteration: say("extra training stopped by the time budget; re-run Cell 10 to continue")
    return status

# ------------------------------ evaluation helpers ------------------------------
def seeds_for(m): return sorted(s for mm, s in VALID if mm == m)
CLEAN = {}
def std_eval(cond, models):
    """Cell 8's evaluate() (cached). Object-invariant models reuse their clean arrays, as in Cell 8."""
    pairs = [(m, s) for m in models for s in seeds_for(m)]; inv = [p for p in pairs if p[0] in INVARIANT]; var = [p for p in pairs if p[0] not in INVARIANT]
    out = dict(evaluate(get_cond("clean"), inv)) if inv else {}
    if var: out.update(evaluate(cond, var))
    return out

X_CODE = code_fp(geom, miss_distance, miss_target, path_ghosts, biased_world, base_field)
def _xpath(spec, pr, draws):
    k = sha(dict(spec=spec["sig"], ckpt=VALID[pr], eval=EVAL_CODE, x=X_CODE, draws=draws, n_test=split_size("test"), bs=EVAL_BS))
    return XCACHE / f"{pr[0]}_s{pr[1]}_{spec['id']}_{k}.npz"

@torch.no_grad()
def evaluate_x(spec, pairs, draws=None):
    """Same loop as Cell 8's evaluate(), but the inputs come from spec['build'](draw) -> (world used for inputs, field, sigma, n). Labels use the true WORLD."""
    draws = draws or X_DRAWS; out, todo = {}, []
    for pr in pairs:
        f = _xpath(spec, pr, draws)
        if f.exists(): out[pr] = dict(np.load(f))
        else: todo.append(pr)
    if not todo or time_left_h() < MIN_HOURS_EVAL: return out
    sp = SPLITS_V3["test"]; N = split_size("test"); acc = {pr: [] for pr in todo}
    for dr in range(draws):
        Wobs, fld, sigma, n = spec["build"](dr); batches = {pr: defaultdict(list) for pr in todo}
        gens = {pr: torch.Generator(device=DEVICE).manual_seed(777 + dr) for pr in todo}
        for i in range(0, N, EVAL_BS):
            sl = slice(i, min(N, i + EVAL_BS)); s, f = sp["s"][sl], sp["f"][sl]
            objs, mask, rel = observe(Wobs, s, f, fld, sigma, n, 0); FS = future_scene(WORLD, s, f)
            for pr in todo:
                pred = fwd(loaded(*pr), MODELS_V3[pr[0]], sp["ego"][sl], objs, mask, rel, gens[pr])
                if pred.shape != sp["fut"][sl].shape or not torch.isfinite(pred).all(): raise FloatingPointError(f"bad predictions from {pr}")
                for k, v in {**traj(pred, sp["fut"][sl]), **safety(pred, FS)}.items(): batches[pr][k].append(v.float().cpu())
        for pr in todo: acc[pr].append({k: torch.cat(v).numpy() for k, v in batches[pr].items()})
        del fld
    for pr in todo:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning); arr = {k: np.nanmean(np.stack([a[k] for a in acc[pr]]), 0) for k in METRICS}
        atomic_npz(_xpath(spec, pr, draws), **arr); out[pr] = arr
    return out

def custom_eval(spec, models):
    pairs = [(m, s) for m in models for s in seeds_for(m)]; inv = [p for p in pairs if p[0] in INVARIANT]; var = [p for p in pairs if p[0] not in INVARIANT]
    out = dict(evaluate(get_cond("clean"), inv)) if inv else {}
    if var: out.update(evaluate_x(spec, var))
    return out

def ci_table(res, models, **meta):
    rows = []
    for m in models:
        sd = sorted(s for (mm, s) in res if mm == m and (m, s) in CLEAN)
        if not sd: continue
        for met in ("L2_avg", "CR_avg", "CRI_avg", "MINCLR"):
            A = np.stack([res[(m, s)][met] for s in sd]); C = np.stack([CLEAN[(m, s)][met] for s in sd]); r = hier_boot(A, INV); d = hier_boot(A, INV, C)
            if r and d: rows.append(dict(model=m, metric=met, n_seeds=len(sd), estimate=r["estimate"], ci_low=r["ci_low"], ci_high=r["ci_high"],
                                         delta_vs_clean=d["estimate"], delta_low=d["ci_low"], delta_high=d["ci_high"], **meta))
    return rows

# ------------------------------ statistics ------------------------------
def perm_test(A, B, inv, n_perm=None, seed=0):
    """Paired sign-flip permutation test over SCENES. A, B: (n_seeds, n_samples), rows = matched seeds. Per-scene differences are averaged over seeds,
    then each scene's sign is flipped at random. Scene is the exchangeable unit, so within-scene correlation is respected."""
    n_perm = n_perm or N_PERM; D = A - B; R = D.shape[0]; G = int(inv.max()) + 1; ok = np.isfinite(D)
    S = np.stack([np.bincount(inv, np.where(ok[r], D[r], 0.0), G) for r in range(R)]).mean(0); C = np.stack([np.bincount(inv, ok[r].astype(float), G) for r in range(R)]).mean(0)
    if C.sum() == 0: return None
    obs = S.sum() / C.sum(); eps = np.random.default_rng(seed).integers(0, 2, size=(n_perm, G)) * 2 - 1
    perm = (eps @ S) / C.sum(); return dict(estimate=float(obs), p_perm=float((1 + (np.abs(perm) >= abs(obs) - 1e-12).sum()) / (1 + n_perm)), n_scenes=G)

EXTRA_COMPARISONS = [("A2_ego_mlp_large", "A_ego_mlp"), ("B2_obj_tf_clean", "A2_ego_mlp_large"), ("T2_obj_tf_temporal", "A2_ego_mlp_large"),
                     ("B3_obj_tf_tokmask", "B2_obj_tf_clean"), ("B4_obj_tf_wd10", "B2_obj_tf_clean"), ("B4_obj_tf_wd100", "B2_obj_tf_clean"),
                     ("T2_obj_tf_temporal", "B3_obj_tf_tokmask"), ("T2_obj_tf_temporal", "B4_obj_tf_wd10"), ("T2_obj_tf_temporal", "B4_obj_tf_wd100"),
                     ("B2_obj_tf_clean", "X1_obj_tf_novel"), ("B2_obj_tf_clean", "X2_obj_tf_countonly"), ("B2_obj_tf_clean", "X3_obj_tf_shuffle"),
                     ("X2_obj_tf_countonly", "A2_ego_mlp_large"), ("X3_obj_tf_shuffle", "A2_ego_mlp_large")]
def run_stats():
    rows = []
    for fam, comps in (("primary", PRIMARY_COMPARISONS), ("extra", EXTRA_COMPARISONS)):
        for a, b in comps:
            for kind, lvl in PRIMARY_CONDS:
                res = std_eval(get_cond(kind, lvl), [a, b]); common = sorted({s for (m, s) in res if m == a} & {s for (m, s) in res if m == b})
                if not common: continue
                for met in PRIMARY_METRICS:
                    A = np.stack([res[(a, s)][met] for s in common]); B = np.stack([res[(b, s)][met] for s in common]); bt = hier_boot(A, INV, B); pt = perm_test(A, B, INV)
                    if not bt or not pt: continue
                    pa = np.array([np.nanmean(x) for x in A]); pb = np.array([np.nanmean(x) for x in B])
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore"); pw = float(sps.ttest_ind(pa, pb, equal_var=False).pvalue) if len(common) >= 2 else float("nan")
                    rows.append(dict(family=fam, model_a=a, model_b=b, kind=kind, level=lvl, metric=met, estimate=bt["estimate"], ci_low=bt["ci_low"], ci_high=bt["ci_high"],
                                     p_boot=bt["p_boot"], p_perm=pt["p_perm"], p_welch_seeds=pw, n_seeds=len(common), n_scenes=pt["n_scenes"]))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm_perm"] = np.nan
        for fam, g in df.groupby("family"): df.loc[g.index, "p_holm_perm"] = holm(g.p_perm.values)
        df.to_csv(XROOT / "permutation_tests.csv", index=False)
    return df

# ------------------------------ scenarios (D) ------------------------------
def scenario_masks():
    sp = SPLITS_V3["test"]; N = split_size("test"); ego = sp["ego"][:N].cpu().numpy(); fut = sp["fut"][:N].cpu().numpy()
    objs = sp["objs"][:N].cpu().numpy(); om = sp["mask"][:N].cpu().numpy()
    v0 = np.linalg.norm(ego[:, 4:6], axis=1) / 0.5                  # ego[:,4:6] = keyframe t-1 in the anchor frame -> speed over the last 0.5 s
    disp = np.linalg.norm(fut[:, -1], axis=1); vf = disp / 3.0; bearing = np.degrees(np.arctan2(fut[:, -1, 1], np.maximum(fut[:, -1, 0], 1e-3)))
    x, y = objs[..., 0], objs[..., 1]; lead = (om & (x > 0) & (x < LEAD_MAX) & (np.abs(y) < LEAD_HALF_W)).any(1); lead20 = (om & (x > 0) & (x < 20) & (np.abs(y) < LEAD_HALF_W)).any(1)
    turning = (disp > 5) & (np.abs(bearing) > 20)
    return {"all": np.ones(N, bool), "standing": (v0 < 0.5) & (disp < 1.5), "stopping": (v0 >= 2) & (vf < 0.5 * v0), "turning": turning,
            "cruising": (v0 >= 2) & (vf >= 0.8 * v0) & ~turning, "lead_present": lead, "no_lead": ~lead, "lead_within_20m": lead20}

def run_scenarios():
    masks = scenario_masks(); models = [m for m in ("A_ego_mlp", "CV_baseline", "B2_obj_tf_clean", "C2_obj_tf_indep", "T2_obj_tf_temporal", "RT2_rel_tf_temporal") if seeds_for(m)]; rows = []
    for kind, lvl in (("clean", "L0"), ("t_comb", "L2"), ("t_comb", "L4")):
        res = std_eval(get_cond(kind, lvl), models)
        for name, msk in masks.items():
            n = int(msk.sum()); ng = len(np.unique(INV[msk])) if n else 0
            if n < MIN_SCENARIO_SAMPLES or ng < 5: continue
            for m in models:
                sd = sorted(s for (mm, s) in res if mm == m)
                for met in ("L2_avg", "CR_avg", "CRI_avg", "MINCLR"):
                    A = np.where(msk[None], np.stack([res[(m, s)][met] for s in sd]), np.nan); r = hier_boot(A, INV); d = None
                    if m != "A_ego_mlp":
                        cs = sorted(set(sd) & {s for (mm, s) in res if mm == "A_ego_mlp"})
                        if cs: d = hier_boot(np.where(msk[None], np.stack([res[(m, s)][met] for s in cs]), np.nan), INV,
                                             np.where(msk[None], np.stack([res[("A_ego_mlp", s)][met] for s in cs]), np.nan))
                    if r: rows.append(dict(scenario=name, n_samples=n, n_scenes=ng, model=m, kind=kind, level=lvl, metric=met, n_seeds=len(sd), estimate=r["estimate"],
                                           ci_low=r["ci_low"], ci_high=r["ci_high"], delta_vs_ego=d["estimate"] if d else np.nan, d_low=d["ci_low"] if d else np.nan, d_high=d["ci_high"] if d else np.nan))
    df = pd.DataFrame(rows); df.to_csv(XROOT / "scenario_breakdown.csv", index=False); return df, masks

# ------------------------------ tests ------------------------------
def run_extra_tests():
    GEO = geom(); inr = GEO["ok"] & (GEO["dist"] < RANGE_M); dist = GEO["dist"][inr]
    m = miss_distance(1, 0.3)[inr].float(); med = dist.median()
    check("dist-dependent misses: marginal rate equals the target", abs(float(m.mean()) - 0.3) < 0.02, f"{float(m.mean()):.3f}")
    check("dist-dependent misses: far objects are missed more than near ones", float(m[dist >= med].mean()) > float(m[dist < med].mean()) + 0.05, f"near {float(m[dist < med].mean()):.2f}, far {float(m[dist >= med].mean()):.2f}")
    g = torch.Generator(device="cpu").manual_seed(0); NS, NF, M = GEO["ids"].shape
    for which in ("nearest", "lead"):
        ex, tid = miss_target(2, which, 1.0); ss, ff = torch.nonzero(tid >= 0, as_tuple=True); pick = torch.randperm(len(ss), generator=g)[:300].to(DEVICE)
        ss, ff = ss.to(DEVICE)[pick], ff.to(DEVICE)[pick]; ok_all = bool(ex[tid[ss, ff], ff].all()); good = True
        for s_, f_ in zip(ss[:100].tolist(), ff[:100].tolist()):
            v = GEO["v"][s_, f_] & (GEO["dist_sf"][s_, f_] < RANGE_M); j = int((GEO["ids"][s_, f_] == tid[s_, f_]).nonzero()[0])
            if which == "nearest": good &= bool(GEO["dist_sf"][s_, f_, j] <= GEO["dist_sf"][s_, f_][v].min() + 1e-9)
            else:
                lv = v & (GEO["ex"][s_, f_] > 0) & (GEO["ey"][s_, f_].abs() < LEAD_HALF_W) & (GEO["ex"][s_, f_] < LEAD_MAX)
                good &= bool(lv[j]) and bool(GEO["ex"][s_, f_, j] <= GEO["ex"][s_, f_][lv].min() + 1e-9)
        check(f"{which}-object miss with q=1: the right object is flagged in every frame", ok_all and good and len(ss) > 0, f"{len(ss)} (scene, frame) pairs with a target")
    fld = make_field(WORLD, 5, p=0.0, temporal=True); f2 = path_ghosts(fld, 9); u = f2["gu"][..., :2].double(); r = RANGE_M * torch.sqrt(u[..., 0]); rel = 2 * math.pi * u[..., 1] - WORLD.ego[..., 2].unsqueeze(1)
    check("path false positives: birth points are ahead of the ego within the corridor", bool((torch.cos(rel) > 0).all()) and bool((r * torch.sin(rel)).abs().max() <= PATH_R[1] * math.sin(PATH_DELTA) + 1e-2)
          and bool((r >= PATH_R[0] - 1e-3).all()) and bool((f2["gu"][..., 2:] == fld["gu"][..., 2:]).all()), f"range {float(r.min()):.1f}-{float(r.max()):.1f} m")
    a_s = torch.from_numpy(DATA_V3["a_s"]).to(DEVICE); a_f = torch.from_numpy(DATA_V3["a_f"]).to(DEVICE); idx = torch.arange(0, len(a_s), max(1, len(a_s) // 2000), device=DEVICE); pose = WORLD.ego[a_s[idx], a_f[idx]]
    d0 = _to_ego(biased_world(0.7, 0.0).xy[idx], pose) - _to_ego(WORLD.xy[idx], pose)
    check("bias: pure offset equals (m forward, m left) in the ego frame", bool(torch.allclose(d0, torch.full_like(d0, 0.7), atol=1e-6)))
    r0 = (biased_world(0.0, 3.0).xy[idx] - pose[:, :2]).norm(dim=-1); r1 = (WORLD.xy[idx] - pose[:, :2]).norm(dim=-1)
    check("bias: pure rotation preserves the distance to the ego", bool(torch.allclose(r0, r1, atol=1e-6)))
    sp = SPLITS_V3["test"]; fb = make_field(WORLD, 6, p=0.0, temporal=True); fb = dict(fb, miss=torch.ones_like(fb["miss"])); _, mk, _ = observe(WORLD, sp["s"][:64], sp["f"][:64], fb, 0.0, 0, 0)
    check("blind input: no object tokens at all", int(mk.sum()) == 0)
    rg = np.random.default_rng(0); inv_t = np.repeat(np.arange(100), 20); A0 = rg.normal(size=(3, 2000)); B0 = rg.normal(size=(3, 2000))
    p0 = perm_test(A0, B0, inv_t, 2000)["p_perm"]; p1 = perm_test(A0 + 0.3, B0, inv_t, 2000)["p_perm"]
    check("permutation test: no effect -> p not tiny; true effect -> p small", p0 > 0.01 and p1 < 0.01, f"null p={p0:.3f}, effect p={p1:.4f}", critical=False)
    check("size-matched ego-only MLP has about the Obj-TF parameter count", abs(count_params(EgoMLPLarge()) - _TARGET_PARAMS) / _TARGET_PARAMS < 0.03, f"{count_params(EgoMLPLarge())} vs {_TARGET_PARAMS}")

# ------------------------------ run ------------------------------
_sec("tests"); run_extra_tests()

_sec("extra training (size-matched ego-only, token-masking, weight decay)")
if RUN_EXTRA_TRAINING: train_extras()
for _n in EXTRA_SPECS:
    for _s in EXTRA_SEEDS:
        refresh_valid(_n, _s)

_val = []
for (_n, _s) in list(VALID):
    if _n in EXTRA_SPECS or _n == "B2_obj_tf_clean":
        _dj = run_dir(_n, _s) / "DONE.json"
        if _dj.exists():
            _val.append(dict(model=_n, seed=_s, best_val_sel=json.load(open(_dj))["best_val_sel"]))
if _val:
    _vt = pd.DataFrame(_val).groupby("model").best_val_sel.agg(["mean", "std", "count"]).reset_index()
    _vt.to_csv(XROOT / "extra_val_selection.csv", index=False)
    print("validation selection score (lower is better; choose a variant on this, never on test):")
    print(_vt.to_string(index=False))

MAIN = ["B2_obj_tf_clean", "C2_obj_tf_indep", "T2_obj_tf_temporal", "RT2_rel_tf_temporal",
        "Z2_relzero_temporal", "D2_deepsets_temporal", "B3_obj_tf_tokmask", "B4_obj_tf_wd10", "B4_obj_tf_wd100"]
REF = ["A_ego_mlp", "A2_ego_mlp_large", "CV_baseline"]
XM = [m for m in MAIN if seeds_for(m)]
ALLM = XM + [m for m in REF if seeds_for(m)]
if not XM:
    raise RuntimeError("No completed object-model checkpoints found; train with Cell 7 first.")
for (_m, _s), _a in std_eval(get_cond("clean"), ALLM).items():
    CLEAN[(_m, _s)] = _a

_sec("A. new perception failures")
SPECS = make_specs(); XRES = {}; rowsA = []
for sp_ in SPECS:
    if time_left_h() < MIN_HOURS_EVAL: say("time budget reached; re-run Cell 10 to finish (finished conditions are cached)"); break
    XRES[sp_["id"]] = custom_eval(sp_, ALLM); rowsA += ci_table(XRES[sp_["id"]], ALLM, group=sp_["group"], param=sp_["param"]); say(f"evaluated {sp_['id']} | left={time_left_h():.2f}h")
TA = pd.DataFrame(rowsA); TA.to_csv(XROOT / "extra_conditions.csv", index=False)

_sec("ego-fallback analysis (blind input vs ego-only models)")
rowsF = []
if "blind_all" in XRES:
    for m in XM:
        for ref in [r for r in ("A_ego_mlp", "A2_ego_mlp_large") if seeds_for(r)]:
            cs = sorted({s for (mm, s) in XRES["blind_all"] if mm == m} & {s for (mm, s) in CLEAN if mm == ref})
            for met in ("L2_avg", "CR_avg", "MINCLR"):
                if cs:
                    d = hier_boot(np.stack([XRES["blind_all"][(m, s)][met] for s in cs]), INV, np.stack([CLEAN[(ref, s)][met] for s in cs]))
                    if d: rowsF.append(dict(model=m, reference=ref, metric=met, blind_minus_ego=d["estimate"], ci_low=d["ci_low"], ci_high=d["ci_high"], n_seeds=len(cs)))
    pd.DataFrame(rowsF).to_csv(XROOT / "ego_fallback.csv", index=False)
    if rowsF: print(pd.DataFrame(rowsF).query("metric == 'L2_avg'").round(3).to_string(index=False))

_sec("B. dropout grid (crossover as a range)")
rowsB = []; gm = [m for m in ("B2_obj_tf_clean", "C2_obj_tf_indep", "T2_obj_tf_temporal") if seeds_for(m)]
for fam in ("t", "i"):
    for pv in DROP_GRID:
        if time_left_h() < MIN_HOURS_EVAL: say("time budget reached in the dropout grid"); break
        c = get_cond(f"{fam}_drop", "L2"); c["p"] = pv; res = evaluate(c, [(m, s) for m in gm for s in seeds_for(m)], draws=X_DRAWS)
        for m in gm:
            cs = sorted({s for (mm, s) in res if mm == m} & {s for (mm, s) in CLEAN if mm == "A_ego_mlp"})
            if not cs: continue
            for met in ("L2_avg", "CR_avg"):
                A = np.stack([res[(m, s)][met] for s in cs]); E = np.stack([CLEAN[("A_ego_mlp", s)][met] for s in cs]); r = hier_boot(A, INV); d = hier_boot(A, INV, E)
                if r and d: rowsB.append(dict(family=fam, p=pv, model=m, metric=met, estimate=r["estimate"], ci_low=r["ci_low"], ci_high=r["ci_high"], minus_ego=d["estimate"], d_low=d["ci_low"], d_high=d["ci_high"], n_seeds=len(cs)))
TB = pd.DataFrame(rowsB); TB.to_csv(XROOT / "dropout_grid.csv", index=False); rangeB = []
for (fam, m), g in (TB[TB.metric == "L2_avg"].groupby(["family", "model"]) if len(TB) else []):
    rangeB.append(dict(family=fam, model=m, significantly_better_than_ego_up_to_p=g[g.d_high < 0].p.max() if (g.d_high < 0).any() else np.nan,
                       significantly_worse_than_ego_from_p=g[g.d_low > 0].p.min() if (g.d_low > 0).any() else np.nan, grid=f"{min(DROP_GRID)}-{max(DROP_GRID)}"))
pd.DataFrame(rangeB).to_csv(XROOT / "dropout_crossover_ranges.csv", index=False)
if rangeB: print(pd.DataFrame(rangeB).to_string(index=False))

_sec("D. scenario breakdown")
TS, MASKS = run_scenarios()
if len(TS): print(TS[(TS.metric == "L2_avg") & (TS.kind == "clean")].groupby("scenario")[["n_samples", "n_scenes"]].first().to_string())

_sec("E. permutation tests, Welch over seeds, Holm")
TP = run_stats()
if len(TP): print(TP[(TP.metric == "L2_avg")][["family", "model_a", "model_b", "kind", "estimate", "ci_low", "ci_high", "p_perm", "p_holm_perm", "p_welch_seeds", "n_seeds"]].round(4).to_string(index=False))

# ------------------------------ figures ------------------------------
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False})
def _save(n): plt.tight_layout(); plt.savefig(FIGS_V3 / f"{n}.png", dpi=300); plt.savefig(FIGS_V3 / f"{n}.pdf"); plt.close()
disp = {n: s["disp"] for n, s in MODELS_V3.items()}
if len(TA):
    fig, ax = plt.subplots(2, len(SPEC_GROUPS), figsize=(3 * len(SPEC_GROUPS), 6), squeeze=False)
    for c_, (grp, title) in enumerate(SPEC_GROUPS):
        g = TA[TA.group == grp]
        if not len(g): continue
        ps = sorted(g.param.unique(), key=lambda x: (str(type(x)), x)); 
        for r_, met in enumerate(("L2_avg", "CR_avg")):
            for m in [m for m in XM if m in set(g.model)]:
                gg = g[(g.model == m) & (g.metric == met)].set_index("param").reindex(ps)
                ax[r_, c_].errorbar(range(len(ps)), gg.estimate, yerr=[(gg.estimate - gg.ci_low).clip(lower=0), (gg.ci_high - gg.estimate).clip(lower=0)], marker="o", ms=3, capsize=2, label=disp[m])
            ax[r_, c_].set_xticks(range(len(ps)), [str(p) for p in ps]); ax[r_, c_].set_ylabel(met); ax[0, c_].set_title(title, fontsize=7)
    ax[0, 0].legend(fontsize=5); _save("fig_extra_conditions")
if len(TB):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for c_, fam in enumerate(("t", "i")):
        for m in gm:
            g = TB[(TB.family == fam) & (TB.model == m) & (TB.metric == "L2_avg")].sort_values("p")
            ax[c_].errorbar(g.p, g.estimate, yerr=[(g.estimate - g.ci_low).clip(lower=0), (g.ci_high - g.estimate).clip(lower=0)], marker="o", ms=3, capsize=2, label=disp[m])
        if ("A_ego_mlp", 0) in CLEAN or any(k[0] == "A_ego_mlp" for k in CLEAN):
            ax[c_].axhline(np.mean([np.nanmean(a["L2_avg"]) for k, a in CLEAN.items() if k[0] == "A_ego_mlp"]), color="gray", ls="--", label=disp["A_ego_mlp"])
        ax[c_].set_title("temporal dropout" if fam == "t" else "independent dropout"); ax[c_].set_xlabel("miss probability p"); ax[0].set_ylabel("L2_avg (m)")
    ax[0].legend(fontsize=6); _save("fig_dropout_grid")
if len(TS):
    sc = [s for s in MASKS if s in set(TS.scenario)]; ms = [m for m in ("A_ego_mlp", "B2_obj_tf_clean", "T2_obj_tf_temporal", "RT2_rel_tf_temporal") if m in set(TS.model)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for c_, (kind, lvl) in enumerate((("clean", "L0"), ("t_comb", "L2"))):
        for j, m in enumerate(ms):
            y = [TS[(TS.scenario == s) & (TS.model == m) & (TS.kind == kind) & (TS.level == lvl) & (TS.metric == "L2_avg")].estimate.mean() for s in sc]
            ax[c_].bar(np.arange(len(sc)) + j * 0.8 / len(ms), y, 0.8 / len(ms), label=disp[m])
        ax[c_].set_xticks(np.arange(len(sc)) + 0.4, [f"{s}\n(n={int(MASKS[s].sum())})" for s in sc], rotation=30, ha="right", fontsize=6); ax[c_].set_title(f"{kind} {lvl}"); ax[0].set_ylabel("L2_avg (m)")
    ax[0].legend(fontsize=6); _save("fig_scenarios")

# ------------------------------ manifest and bundle ------------------------------
_ach = {}
try:
    _GE = geom(); _inr = _GE["ok"] & (_GE["dist"] < RANGE_M); _mm = miss_distance(1, 0.3); _pair = _inr[:, 1:] & _inr[:, :-1] & _mm[:, :-1]
    _ach["dist_miss_p0.3"] = dict(marginal=float(_mm[_inr].float().mean()), persistence_P_miss_given_miss=float((_mm[:, 1:] & _pair).sum() / max(1, _pair.sum())))
except Exception as e: _ach["error"] = str(e)
atomic_json(dict(data_id=DATA_V3_ID, x_code=X_CODE, smoke=SMOKE_V3, draws=X_DRAWS, n_perm=N_PERM, achieved=_ach, conditions=[s["sig"] for s in SPECS],
    extra_models=dict(width=LARGE_WIDTH, layers=LARGE_LAYERS, params_obj_tf=_TARGET_PARAMS, tokmask_p=TOKMASK_P, weight_decay={k: float(v) for k, v in EXTRA_WD.items()}),
    seed_matching="Cell 7: within a seed, the training-sample order and the corruption fields are the same for every model; initialisation is shared only between models of the same architecture and seed.",
    statistics="hierarchical bootstrap (seeds x scenes) plus scene-level sign-flip permutation test (seed-averaged), Welch over seeds as a supplementary check, Holm per family and metric",
    not_covered=["class-dependent misses", "occlusion-based misses", "persistent tracker ID switches", "static obstacles / map", "multimodal prediction / route command",
                 "ego-pose augmentation", "closed-loop evaluation", "detector-calibrated noise parameters"]), XROOT / "extra_manifest.json")
pd.DataFrame(CHECKS_V3).to_csv(MANIFEST_V3 / "cell6_cell10_checks.csv", index=False)
_z = ROOT_V3 / f"bundle{'_smoke' if SMOKE_V3 else ''}.zip"; _tmp = str(_z) + ".tmp"
with zipfile.ZipFile(_tmp, "w", zipfile.ZIP_DEFLATED) as z:
    for base in (RESULTS_V3, FIGS_V3, MANIFEST_V3):
        for f in sorted(base.rglob("*")):
            if f.is_file(): z.write(f, f.relative_to(ROOT_V3))
    for pr in VALID:
        if pr[0] != "CV_baseline" and (run_dir(*pr) / "best.pt").exists():
            for f in run_dir(*pr).glob("*"):
                if f.name != "last.pt": z.write(f, f.relative_to(ROOT_V3))
os.replace(_tmp, _z)
say(f"Cell 10 done -> {_z} ({_z.stat().st_size / 1e6:.0f} MB) | extra results in {XROOT}")
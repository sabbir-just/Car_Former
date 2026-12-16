# =====================================================================
# CELL 7 (v3) - models, matched independent/temporal training, validation-only selection, resumable runs
# Needs Cell 1 and Cell 6. For evaluation in a fresh session set DEFINE_ONLY_V3 = True.
# =====================================================================
import math, time, json, random, inspect
import numpy as np, pandas as pd, torch, torch.nn as nn

_REQ = ["WORLD", "SPLITS_V3", "DATA_V3_ID", "ROOT_V3", "observe", "make_field", "get_cond", "cond_field", "ObjTransformer", "EgoMLP", "ConstVel",
        "ES", "OS", "SEEDS", "EPOCHS", "BATCH_SIZE", "LR", "WEIGHT_DECAY", "time_left_h", "count_params"]
_miss = [n for n in _REQ if n not in globals()]
if _miss: raise RuntimeError(f"Run Cell 1 and Cell 6 first. Missing: {_miss}")

# ------------------------------ run control (edit here; every path below is re-derived on each execution) ------------------------------
SMOKE_V3 = False                  # True: 2 epochs, seed 0, small subsets, separate runs_smoke/ results_smoke/. Set False for the paper.
DEFINE_ONLY_V3 = True
RUN_GROUPS = ["primary"]         # add "ablation", "optional" when budget allows
MODELS_TO_RUN = None             # e.g. ["B2_obj_tf_clean"] overrides RUN_GROUPS
SEEDS_TO_RUN = None              # e.g. [0, 1]
VAL_DRAWS = 3
SEEDS_V3 = [0] if SMOKE_V3 else list(SEEDS)
if not SMOKE_V3 and len(SEEDS_V3) < 5: say(f"WARNING: only {len(SEEDS_V3)} seed(s) configured; the Cell 9 audit requires >= 5 per primary model. Set SEEDS in Cell 1.")
EPOCHS_V3 = 2 if SMOKE_V3 else EPOCHS
SMOKE_N = dict(train=512, val=256, test=256)
_tag = "_smoke" if SMOKE_V3 else ""
RUNS_V3, RESULTS_V3, FIGS_V3 = ROOT_V3 / f"runs{_tag}", ROOT_V3 / f"results{_tag}", ROOT_V3 / f"figs{_tag}"
for _d in (RUNS_V3, RESULTS_V3, FIGS_V3): _d.mkdir(parents=True, exist_ok=True)
if SMOKE_V3: say("SMOKE MODE - results are NOT for the paper")

# training corruption distribution, shared by the independent and temporal protocols (drawn per scene, per epoch)
TRAIN_NOISE = dict(p_active=0.5, sigma_max=2.0, p_drop_max=0.5, n_fp_max=8, rho=RHO, drop_stay=DROP_STAY, ghost_stay=GHOST_STAY)
SELECTION = dict(clean=0.5, temporal=0.25, independent=0.25, condition="comb L2", draws=VAL_DRAWS)   # balanced, so neither training protocol is favoured

# ------------------------------ models ------------------------------
class RelObjTransformer(nn.Module):
    def __init__(s, d=128, L=4, H=4, drop=0.1, n_rel=4):
        super().__init__(); s.n_rel = n_rel; s.register_buffer("es", ES.clone()); s.register_buffer("os_", OS.clone())
        s.ego_emb = nn.Linear(12, d); s.obj_emb = nn.Sequential(nn.Linear(11 + n_rel, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, H, 4 * d, drop, activation="gelu", batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, FUT * 2))
    def forward(s, ego, objs, mask, rel):
        B, Kk = mask.shape; assert objs.shape == (B, Kk, 11) and rel.shape == (B, Kk, s.n_rel) and ego.shape == (B, 12)
        x = torch.cat([s.ego_emb(ego / s.es).unsqueeze(1), s.obj_emb(torch.cat([objs / s.os_, rel], -1))], 1)
        kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=ego.device), ~mask], 1)
        return s.head(s.enc(x, src_key_padding_mask=kpm)[:, 0]).view(B, FUT, 2) * 10

class DeepSetsPlanner(nn.Module):
    """Permutation-invariant baseline without attention: per-object MLP, masked mean + max pooling, fused with the ego history."""
    def __init__(s, d=128, drop=0.1):
        super().__init__(); s.register_buffer("es", ES.clone()); s.register_buffer("os_", OS.clone())
        s.ego = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
        s.phi = nn.Sequential(nn.Linear(11, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        s.rho = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, FUT * 2))
    def forward(s, ego, objs, mask):
        h = s.phi(objs / s.os_); m = mask.unsqueeze(-1)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = torch.where(mask.any(1, keepdim=True), h.masked_fill(~m, -1e9).max(1).values, torch.zeros_like(mean))
        return s.rho(torch.cat([s.ego(ego / s.es), mean, mx], -1)).view(len(ego), FUT, 2) * 10

def _spec(build, train, disp, group, view="full", rel=None): return dict(build=build, train=train, disp=disp, group=group, view=view, rel=rel)
MODELS_V3 = {   # rel: None = model takes no reliability input; "on" = real features; "zero" = same architecture, features zeroed (control)
    "CV_baseline":          _spec(ConstVel, None, "CV", "reference"),
    "A_ego_mlp":            _spec(EgoMLP, "clean", "Ego-MLP", "primary"),
    "B2_obj_tf_clean":      _spec(ObjTransformer, "clean", "Obj-TF clean", "primary"),
    "C2_obj_tf_indep":      _spec(ObjTransformer, "indep", "Obj-TF indep-noise", "primary"),
    "T2_obj_tf_temporal":   _spec(ObjTransformer, "temporal", "Obj-TF temporal-noise", "primary"),
    "RT2_rel_tf_temporal":  _spec(RelObjTransformer, "temporal", "Rel-TF temporal", "primary", rel="on"),
    "Z2_relzero_temporal":  _spec(RelObjTransformer, "temporal", "Rel-TF(zeroed) temporal", "primary", rel="zero"),
    "D2_deepsets_clean":    _spec(DeepSetsPlanner, "clean", "DeepSets clean", "primary"),
    "D2_deepsets_temporal": _spec(DeepSetsPlanner, "temporal", "DeepSets temporal", "primary"),
    "R2_rel_tf_clean":      _spec(RelObjTransformer, "clean", "Rel-TF clean", "optional", rel="on"),
    "Z2_relzero_clean":     _spec(RelObjTransformer, "clean", "Rel-TF(zeroed) clean", "optional", rel="zero"),
    "X1_obj_tf_novel":      _spec(ObjTransformer, "clean", "No velocity", "ablation", view="novel"),
    "X2_obj_tf_countonly":  _spec(ObjTransformer, "clean", "Count only", "ablation", view="countonly"),
    "X3_obj_tf_shuffle":    _spec(ObjTransformer, "clean", "Shuffled positions", "ablation", view="shuffle"),
}

def apply_view(view, objs, mask, gen=None):
    """Object-information ablations, identical in training, validation and test; applied after corruption; mask unchanged."""
    if view == "full": return objs
    o = objs.clone(); B, Kk = mask.shape
    if view == "novel": o[..., 6:8] = 0
    elif view == "countonly": o = torch.zeros_like(o)
    elif view == "shuffle":       # permute (x,y) among valid tokens only; real tokens are a prefix or not, both handled
        r = torch.rand(B, Kk, device=o.device, generator=gen).masked_fill(~mask, 2.0); src = r.argsort(1)
        dst = torch.sort((~mask).long(), dim=1, stable=True).indices                 # valid slots first, in order
        moved = torch.gather(objs[..., :2], 1, src.unsqueeze(-1).expand(-1, -1, 2)); new = objs[..., :2].clone()
        new.scatter_(1, dst.unsqueeze(-1).expand(-1, -1, 2), moved); o[..., :2] = torch.where(mask.unsqueeze(-1), new, objs[..., :2])
    else: raise ValueError(view)
    return o

def _test_views():
    m = torch.tensor([[True, False, True, True, False]], device=DEVICE); o = torch.arange(55.0, device=DEVICE).view(1, 5, 11) * m.unsqueeze(-1)
    sh = apply_view("shuffle", o, m, torch.Generator(device=DEVICE).manual_seed(1))
    check("ablation shuffle: padding untouched, positions permuted among valid tokens only, attributes kept",
          bool((sh[~m] == 0).all()) and torch.equal(sh[m][:, 2:], o[m][:, 2:]) and torch.equal(sh[m][:, 0].sort().values, o[m][:, 0].sort().values))
    check("ablation no-velocity / count-only", bool((apply_view("novel", o, m)[..., 6:8] == 0).all()) and bool((apply_view("countonly", o, m) == 0).all()))
_test_views()

RESIDUAL_CV = False          # True: every learned model predicts a correction on top of the constant-velocity extrapolation (CV_baseline unchanged)
_CV_REF = None
def fwd(model, spec, ego, objs, mask, rel, gen=None):
    global _CV_REF
    objs = apply_view(spec["view"], objs, mask, gen)
    out = model(ego, objs, mask) if spec["rel"] is None else model(ego, objs, mask, rel if spec["rel"] == "on" else torch.zeros_like(rel))
    if RESIDUAL_CV and spec["build"] is not ConstVel:
        if _CV_REF is None: _CV_REF = ConstVel().to(DEVICE).eval()
        with torch.no_grad(): out = out + _CV_REF(ego, objs, mask)
    return out

def l2_avg(pred, fut): e = torch.linalg.norm(pred - fut, dim=-1); return e[:, [1, 3, 5]].mean(1)

def set_seed_v3(s):
    random.seed(s); np.random.seed(s % (2**32)); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

# ------------------------------ training inputs ------------------------------
def train_field(seed, protocol):
    """Per-scene activation and severity, identical for both protocols at the same seed; only the temporal structure differs."""
    g = torch.Generator(device=DEVICE).manual_seed(seed + 777); u = torch.rand(6, WORLD.NS, device=DEVICE, generator=g); C = TRAIN_NOISE
    on = (u[:3] < C["p_active"]).float()
    sig = u[3] * C["sigma_max"] * on[0]; p = u[4] * C["p_drop_max"] * on[1]; n = (torch.floor(u[5] * (C["n_fp_max"] + 1)) * on[2]).long()
    fld = make_field(WORLD, seed, p=p, temporal=(protocol == "temporal"), rho=C["rho"], drop_stay=C["drop_stay"], ghost_stay=C["ghost_stay"])
    return fld, sig, n

def split_size(name): N = SPLITS_V3[name]["ego"].shape[0]; return min(N, SMOKE_N[name]) if SMOKE_V3 else N

_VAL = None
def val_inputs():
    """Fixed validation inputs (clean, 3 temporal, 3 independent realisations). Built once; same for every model and seed."""
    global _VAL
    if _VAL is None:
        sp = SPLITS_V3["val"]; idx = torch.arange(split_size("val"), device=DEVICE); _VAL = [("clean", SELECTION["clean"], (sp["objs"][idx], sp["mask"][idx], sp["rel"][idx]))]
        for fam, key in (("t", "temporal"), ("i", "independent")):
            c = get_cond(f"{fam}_comb", "L2")
            for dr in range(VAL_DRAWS):
                fld = cond_field(WORLD, c, 900 + dr)
                parts = [observe(WORLD, sp["s"][idx[i:i + 512]], sp["f"][idx[i:i + 512]], fld, c["sigma"], c["n"]) for i in range(0, len(idx), 512)]
                _VAL.append((key, SELECTION[key] / VAL_DRAWS, tuple(torch.cat([p[j] for p in parts]) for j in range(3))))
    return _VAL

assert all(o.shape[0] == m.shape[0] == r.shape[0] == split_size("val") for _, _, (o, m, r) in val_inputs()), "validation input size mismatch"

@torch.no_grad()
def validate(model, spec):
    model.eval(); sp = SPLITS_V3["val"]; N = split_size("val"); out = dict(clean=0.0, temporal=0.0, independent=0.0, sel=0.0)
    for key, w, (objs, mask, rel) in val_inputs():
        gen = torch.Generator(device=DEVICE).manual_seed(4242); tot = 0.0
        for i in range(0, N, 512):
            sl = slice(i, min(i + 512, N)); tot += float(l2_avg(fwd(model, spec, sp["ego"][sl], objs[sl], mask[sl], rel[sl], gen), sp["fut"][sl]).sum())
        out["sel"] += w * tot / N; out[key] += (tot / N) * (1 if key == "clean" else 1 / VAL_DRAWS)
    return out

# ------------------------------ run identity ------------------------------
def build_model(name): return MODELS_V3[name]["build"]().to(DEVICE)

def run_config(name, seed):
    sp = MODELS_V3[name]; m = sp["build"]()
    return dict(data_id=DATA_V3_ID, model=name, seed=seed, train=sp["train"], view=sp["view"], rel=sp["rel"], residual_cv=RESIDUAL_CV, architecture=repr(m),
        shapes={k: list(v.shape) for k, v in m.state_dict().items()}, forward_src=code_fp(type(m).forward, fwd, apply_view, train_field, run_training, validate, val_inputs),
        train_noise=TRAIN_NOISE if sp["train"] in ("indep", "temporal") else None, selection=SELECTION, optimizer=dict(name="AdamW", lr=LR, wd=WEIGHT_DECAY),
        schedule=dict(name="OneCycle", pct_start=0.1), epochs=EPOCHS_V3, batch=BATCH_SIZE, loss="smooth_l1 beta=0.05 on /10 scale", clip=1.0,
        n_train=split_size("train"), n_val=split_size("val"), smoke=SMOKE_V3)
def cfg_id(name, seed): return sha(run_config(name, seed))
def run_dir(name, seed): return RUNS_V3 / f"{name}_s{seed}_{cfg_id(name, seed)}"

def run_training(name, seed):
    spec = MODELS_V3[name]; rd = run_dir(name, seed); cid = cfg_id(name, seed); rd.mkdir(parents=True, exist_ok=True)
    if (rd / "DONE.json").exists(): say(f"[{name} s{seed}] complete - skipped"); return "done"
    atomic_json(run_config(name, seed), rd / "config.json")
    set_seed_v3(seed); model = build_model(name); tr = SPLITS_V3["train"]; N = split_size("train"); spe = math.ceil(N / BATCH_SIZE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS_V3 * spe, pct_start=0.1)
    hist, best, best_ep, start, spent = [], float("inf"), -1, 0, 0.0
    if (rd / "last.pt").exists():
        ck = torch.load(rd / "last.pt", map_location=DEVICE, weights_only=False); assert ck["cfg_id"] == cid
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        hist, best, best_ep, start, spent = ck["hist"], ck["best"], ck["best_ep"], ck["epoch"] + 1, ck["time"]
        if ck.get("best_model") is not None: atomic_torch(dict(model=ck["best_model"], cfg_id=cid, epoch=best_ep), rd / "best.pt")
        say(f"[{name} s{seed}] resumed at epoch {start}")
    best_state = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)["model"] if (rd / "best.pt").exists() else None
    for ep in range(start, EPOCHS_V3):
        need = (hist[-1]["sec"] / 3600 * 1.5) if hist else 0.02
        if time_left_h() < need: say(f"[{name} s{seed}] PAUSED before epoch {ep} (time budget)"); return "paused"
        t0 = time.time(); set_seed_v3(seed * 10007 + ep); model.train(); tot = 0.0
        if spec["train"] in ("indep", "temporal"): fld, sig, nfp = train_field(seed * 10007 + ep, spec["train"])
        perm = torch.randperm(N, device=DEVICE)
        for i in range(0, N, BATCH_SIZE):
            ix = perm[i:i + BATCH_SIZE]; fut = tr["fut"][ix]
            if spec["train"] == "clean": objs, mask, rel = tr["objs"][ix], tr["mask"][ix], tr["rel"][ix]
            else:
                s = tr["s"][ix]; objs, mask, rel = observe(WORLD, s, tr["f"][ix], fld, sig[s], nfp[s])
            pred = fwd(model, spec, tr["ego"][ix], objs, mask, rel); assert pred.shape == fut.shape
            loss = torch.nn.functional.smooth_l1_loss(pred / 10, fut / 10, beta=0.05)
            if not torch.isfinite(loss): raise FloatingPointError(f"{name} s{seed}: non-finite loss at epoch {ep}")
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += float(loss.detach()) * len(ix)
        v = validate(model, spec); sec = time.time() - t0; spent += sec
        hist.append(dict(epoch=ep, train_loss=tot / N, val_clean=v["clean"], val_temporal=v["temporal"], val_indep=v["independent"], val_sel=v["sel"], sec=sec))
        if v["sel"] < best:
            best, best_ep = v["sel"], ep; best_state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
            atomic_torch(dict(model=best_state, cfg_id=cid, epoch=ep), rd / "best.pt")
        atomic_torch(dict(model=model.state_dict(), best_model=best_state, opt=opt.state_dict(), sched=sched.state_dict(), hist=hist, best=best, best_ep=best_ep,
                          epoch=ep, time=spent, cfg_id=cid), rd / "last.pt")
        pd.DataFrame(hist).to_csv(rd / "history.csv", index=False)
        if ep % 5 == 0 or ep == EPOCHS_V3 - 1:
            mem = torch.cuda.max_memory_allocated() / 1e9 if DEVICE.type == "cuda" else 0.0
            say(f"[{name} s{seed}] ep {ep + 1}/{EPOCHS_V3} loss={tot / N:.4f} sel={v['sel']:.3f} best={best:.3f} {sec:.1f}s peakGPU={mem:.1f}GB left={time_left_h():.2f}h")
    atomic_json(dict(complete=True, name=name, seed=seed, cfg_id=cid, ckpt_sha=file_sha(rd / "best.pt"), best_epoch=best_ep, best_val_sel=best,
                     params=count_params(model), train_time_s=spent, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                     python=platform.python_version(), torch=torch.__version__), rd / "DONE.json")
    return "done"

# ------------------------------ plan and run ------------------------------
_params = pd.DataFrame([dict(model=n, group=s["group"], params=count_params(s["build"]())) for n, s in MODELS_V3.items()])
_params.to_csv(RESULTS_V3 / "parameter_counts.csv", index=False); print(_params.to_string(index=False))
RUN_LIST = MODELS_TO_RUN or [n for g in ("primary", "ablation", "optional") if g in RUN_GROUPS for n, s in MODELS_V3.items() if s["group"] == g]
RUN_SEEDS = SEEDS_TO_RUN if SEEDS_TO_RUN is not None else SEEDS_V3
say(f"planned: {len(RUN_LIST)} models x {len(RUN_SEEDS)} seeds x {EPOCHS_V3} epochs = {len(RUN_LIST) * len(RUN_SEEDS) * EPOCHS_V3} model-epochs")
if not DEFINE_ONLY_V3:
    status = {}
    try:
        for seed in RUN_SEEDS:                       # seed-first order: a partial session still yields matched seeds across models
            for name in RUN_LIST:
                status[f"{name}_s{seed}"] = run_training(name, seed)
                if status[f"{name}_s{seed}"] == "paused": raise StopIteration
    except StopIteration: say("stopped by the time budget - save the notebook output and resume via RESUME_DIR_V3")
    except KeyboardInterrupt: say("interrupted - last completed epoch is saved")
    atomic_json(dict(status=status, models=RUN_LIST, seeds=RUN_SEEDS, smoke=SMOKE_V3), RESULTS_V3 / "train_status.json")
    say(f"{sum(v == 'done' for v in status.values())}/{len(RUN_LIST) * len(RUN_SEEDS)} runs complete")
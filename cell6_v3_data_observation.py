#in_a_different_cell
!pip install --no-deps nuscenes-devkit

# =====================================================================
# CELL 6 (v3) - exact-keyframe data, official split, observation model, unit tests
# Run order: Cell 1 -> this cell -> Cell 7 -> Cell 8 -> Cell 9.  Writes only to WORK/causal_robustness_v3/.
#
# SCOPE: inputs are built from nuScenes ANNOTATIONS plus synthetic perception errors. They are not detector
# outputs. Annotations were labelled offline by humans, so "past-only" describes this pipeline, not how the
# boxes themselves were produced. Evaluation is open-loop.
# =====================================================================
import os, sys, json, math, time, ast, gc, shutil, hashlib, inspect, tempfile, platform, datetime, importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd, torch

_REQ = ["NUSC_ROOT", "NUSC_VERSION", "WORK", "HIST", "FUT", "K", "RANGE_M", "DEVICE", "find_meta_dir", "load_json", "cat_to_cls"]
_miss = [n for n in _REQ if n not in globals()]
if _miss: raise RuntimeError(f"Run Cell 1 first. Missing: {_miss}")
assert HIST == 3 and FUT == 6, "This pipeline assumes 3 past and 6 future keyframes (12-d ego input, 3 s horizon)."

# ------------------------------ configuration ------------------------------
SCHEMA_V3 = "exactframe_v3.0"
RESUME_DIR_V3 = "/kaggle/input/notebooks/hafsatalukder/car-former-2"                 # e.g. "/kaggle/input/<previous-output>" containing causal_robustness_v3/
OFFICIAL_SPLITS_PY = None            # optional path to nuscenes/utils/splits.py (else found in the installed devkit)
VAL_FRACTION = 0.15                  # only used if the original validation scenes cannot be reused
RHO, DROP_STAY, GHOST_STAY = 0.8, 0.7, 0.8      # ASSUMED, not calibrated (see Cell 9 sensitivity analysis)
N_MAX_FP = 24; G_SLOTS = 2 * N_MAX_FP           # each false-positive slot is "alive" half of the time
N_LAGS = 7                                      # lags 0..6: current + 3 for age + 3 more for the previous velocity
VEL_DT_MIN, VEL_DT_MAX = 1e-3, 1.5              # seconds
ROOT_V3 = Path(WORK) / "causal_robustness_v3"; CACHE_V3 = ROOT_V3 / "cache"; MANIFEST_V3 = ROOT_V3 / "manifest"
for _d in (CACHE_V3, MANIFEST_V3): _d.mkdir(parents=True, exist_ok=True)
if RESUME_DIR_V3:
    _src = Path(RESUME_DIR_V3); _src = _src / ROOT_V3.name if (_src / ROOT_V3.name).exists() else _src
    if not _src.exists(): raise FileNotFoundError(f"RESUME_DIR_V3 not found: {_src}")
    shutil.copytree(_src, ROOT_V3, dirs_exist_ok=True); print("resumed v3 files from", _src)

# ------------------------------ shared utilities ------------------------------
CHECKS_V3 = []
def say(m):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {m}"; print(line, flush=True)
    with open(MANIFEST_V3 / "run_log.txt", "a") as f: f.write(line + "\n")
def check(name, ok, detail="", critical=True):
    CHECKS_V3.append(dict(check=name, passed=bool(ok), critical=bool(critical), detail=str(detail)))
    say(f"{'PASS' if ok else ('FAIL' if critical else 'WARN')} | {name}" + (f" | {detail}" if detail else ""))
    if critical and not ok: raise AssertionError(f"Critical check failed: {name} | {detail}")
def sha(obj): return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]
def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""): h.update(block)
    return h.hexdigest()[:16]
def _fp(fn):
    try: return inspect.getsource(fn)
    except (OSError, TypeError):                       # no source available: fingerprint the bytecode instead
        def walk(c): return [c.co_code.hex(), list(c.co_names), [walk(k) if hasattr(k, "co_code") else repr(k) for k in c.co_consts]]
        return walk(getattr(fn, "__wrapped__", fn).__code__)
def code_fp(*fns): return sha([_fp(f) for f in fns])
def atomic_json(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f: json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)
def atomic_torch(obj, path):
    tmp = str(path) + ".tmp"; torch.save(obj, tmp); os.replace(tmp, path)
def atomic_npz(path, **arrs):
    tmp = str(path) + ".tmp.npz"; np.savez_compressed(tmp, **arrs); os.replace(tmp, path)

# ------------------------------ past-only velocity ------------------------------
def past_only_velocity(xy, ts, prev, inst, scene):
    """v_t = (p_t - p_prev) / (t_t - t_prev). `prev` indexes the previous OBSERVATION of the same object.
    Rejects other instance/scene and dt outside (VEL_DT_MIN, VEL_DT_MAX]. Fallback: v=0, valid=False."""
    pm = prev >= 0; pp = np.maximum(prev, 0); dt = np.where(pm, ts - ts[pp], 0.0)
    ok = pm & (inst == inst[pp]) & (scene == scene[pp]) & (dt > VEL_DT_MIN) & (dt <= VEL_DT_MAX)
    v = np.zeros((len(xy), 2)); v[ok] = (xy[ok] - xy[pp[ok]]) / dt[ok, None]
    return v, ok

def _yaw(q):  # q = (N,4) as w,x,y,z
    w, x, y, z = q.T; return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

# ------------------------------ tables (world frame, exact keyframes) ------------------------------
def build_tables(meta):
    scenes, samples = load_json(meta / "scene.json"), load_json(meta / "sample.json")
    s_idx = {s["token"]: i for i, s in enumerate(samples)}; per_scene = []
    for sc in scenes:
        lst, tk = [], sc["first_sample_token"]
        while tk: i = s_idx[tk]; lst.append(i); tk = samples[i]["next"]
        per_scene.append(lst)
    NS, NF = len(scenes), max(map(len, per_scene))
    samp_s = np.full(len(samples), -1, np.int64); samp_f = samp_s.copy(); nfr = np.array([len(l) for l in per_scene])
    for s, l in enumerate(per_scene):
        samp_s[l] = s; samp_f[l] = np.arange(len(l))
    lidar = {x["token"] for x in load_json(meta / "sensor.json") if x["channel"] == "LIDAR_TOP"}
    calib = {c["token"] for c in load_json(meta / "calibrated_sensor.json") if c["sensor_token"] in lidar}
    s2p = {d["sample_token"]: d["ego_pose_token"] for d in load_json(meta / "sample_data.json") if d["is_key_frame"] and d["calibrated_sensor_token"] in calib}
    if any(s["token"] not in s2p for s in samples): raise RuntimeError("Some keyframes have no LIDAR_TOP ego pose.")
    need = set(s2p.values()); pose = {e["token"]: e for e in load_json(meta / "ego_pose.json") if e["token"] in need}
    ego = np.zeros((NS, NF, 3)); ts = np.zeros((NS, NF))
    for s, l in enumerate(per_scene):
        for f, i in enumerate(l):
            e = pose[s2p[samples[i]["token"]]]; ego[s, f, :2] = e["translation"][:2]; ego[s, f, 2] = _yaw(np.array([e["rotation"]]))[0]
            ts[s, f] = (samples[i]["timestamp"] - samples[l[0]]["timestamp"]) / 1e6
        if np.any(np.diff(ts[s, :len(l)]) <= 0): raise RuntimeError(f"Non-increasing keyframe timestamps in scene {s}")
    del pose; gc.collect()
    cats = {c["token"]: c["name"] for c in load_json(meta / "category.json")}
    cls_of_cat = {t: int(cat_to_cls(n)) for t, n in cats.items()}
    inst_cls = {i["token"]: cls_of_cat[i["category_token"]] for i in load_json(meta / "instance.json")}
    ann = [a for a in load_json(meta / "sample_annotation.json") if inst_cls[a["instance_token"]] >= 0]; A = len(ann)
    a_idx = {a["token"]: i for i, a in enumerate(ann)}; inst_ids = {}
    a_inst = np.array([inst_ids.setdefault(a["instance_token"], len(inst_ids)) for a in ann], np.int64); NI = len(inst_ids)
    a_cls = np.array([inst_cls[a["instance_token"]] for a in ann], np.int64)
    a_s = np.array([samp_s[s_idx[a["sample_token"]]] for a in ann], np.int64); a_f = np.array([samp_f[s_idx[a["sample_token"]]] for a in ann], np.int64)
    a_xy = np.array([a["translation"][:2] for a in ann], np.float64); a_wl = np.array([a["size"][:2] for a in ann], np.float32)
    a_yaw = _yaw(np.array([a["rotation"] for a in ann], np.float64))
    a_prev = np.array([a_idx.get(a["prev"], -1) for a in ann], np.int64); del ann, a_idx; gc.collect()
    if len(np.unique(a_inst * NF + a_f)) != A: raise RuntimeError("An instance has two annotations in one keyframe.")
    row = np.full((NI, NF), -1, np.int64); row[a_inst, a_f] = np.arange(A)          # EXACT (instance, frame) lookup
    key = a_s * NF + a_f; order = np.argsort(key, kind="stable"); cnt = np.bincount(key, minlength=NS * NF); M = int(cnt.max())
    fobj = np.full((NS * NF, M), -1, np.int64); slot = np.arange(A) - np.repeat(np.cumsum(cnt) - cnt, cnt); fobj[key[order], slot] = a_inst[order]
    a_v, a_vv = past_only_velocity(a_xy, ts[a_s, a_f], a_prev, a_inst, a_s)          # used for checks / ghost speed statistics
    gap = int(((a_prev >= 0) & (a_f - a_f[np.maximum(a_prev, 0)] > 1)).sum())
    AS, AF, EGO, FUTR, TOK = [], [], [], [], []
    for s, l in enumerate(per_scene):
        for j in range(HIST, len(l) - FUT):
            x0, y0, h = ego[s, j]; c, sn = math.cos(h), math.sin(h)
            def rel(p): d = p - np.array([x0, y0]); return np.stack([c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1]], 1)
            ry = ego[s, j - HIST:j, 2] - h; ry = np.arctan2(np.sin(ry), np.cos(ry))
            AS.append(s); AF.append(j); TOK.append(samples[l[j]]["token"])
            EGO.append(np.concatenate([rel(ego[s, j - HIST:j, :2]).reshape(-1), np.sin(ry), np.cos(ry)]))
            FUTR.append(rel(ego[s, j + 1:j + 1 + FUT, :2]))
    return dict(scene_names=np.array([sc["name"] for sc in scenes]), nfr=nfr, ego_tab=ego, ts_tab=ts, a_s=a_s, a_f=a_f, a_inst=a_inst, a_cls=a_cls,
                a_xy=a_xy, a_yaw=a_yaw, a_wl=a_wl, a_prev=a_prev, a_v=a_v, a_vv=a_vv, row=row, fobj=fobj.reshape(NS, NF, M), gap_links=np.array(gap),
                AS=np.array(AS, np.int64), AF=np.array(AF, np.int64), ego=np.array(EGO, np.float32), fut=np.array(FUTR, np.float32), sample_token=np.array(TOK))

# ------------------------------ official split ------------------------------
def _parse_splits_py(path):
    vals = {}
    for node in ast.parse(Path(path).read_text()).body:          # parsed, not imported: avoids devkit dependencies
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in ("train_detect", "train_track", "val", "mini_train", "mini_val"):
            vals[node.targets[0].id] = ast.literal_eval(node.value)
    if not all(k in vals for k in ("train_detect", "train_track", "val", "mini_train", "mini_val")): return None
    vals["train"] = sorted(set(vals["train_detect"]) | set(vals["train_track"]))
    return vals

def official_splits():
    import sysconfig, subprocess
    cands = []
    if OFFICIAL_SPLITS_PY: cands.append(Path(OFFICIAL_SPLITS_PY))
    spec = importlib.util.find_spec("nuscenes")
    if spec is not None and spec.origin: cands.append(Path(spec.origin).parent / "utils" / "splits.py")
    for key in ("purelib", "platlib"):
        cands.append(Path(sysconfig.get_paths()[key]) / "nuscenes" / "utils" / "splits.py")
    for root in (NUSC_ROOT, "/kaggle/input", "/kaggle/working"):            # shallow globs only (nuScenes folders are huge)
        for pat in ("splits.py", "*/splits.py", "*/utils/splits.py", "*/*/splits.py", "*/*/utils/splits.py", "*/*/*/utils/splits.py"):
            cands += sorted(Path(root).glob(pat))
    def first_valid(cs):
        for c in cs:
            try:
                if Path(c).exists():
                    v = _parse_splits_py(c)
                    if v is not None: return v, str(c), file_sha(c)
            except Exception: pass
        return None
    got = first_valid(cands)
    if got is None:                                                          # try to download the devkit (needs Internet on)
        tgt = Path(tempfile.mkdtemp(prefix="nusc_devkit_"))
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--quiet", "--target", str(tgt), "nuscenes-devkit"],
                           check=True, timeout=180, capture_output=True)
            got = first_valid(sorted(tgt.rglob("splits.py")))
        except Exception as e:
            say(f"pip install nuscenes-devkit failed ({type(e).__name__}); trying the split already built in Cell 1")
    if got is not None:
        vals, p, h = got; vals["_origin"] = "official nuScenes devkit scene lists"; return vals, p, h
    # Last resort: reuse Cell 1's split. Cell 1 reported "Using OFFICIAL nuScenes scene splits (official val = test)".
    # Accepted only if the sizes match the official ones exactly (700 train / 150 val; mini: 8 / 2).
    old = globals().get("DATA"); mini = "mini" in NUSC_VERSION
    if old is None or not all(k in old for k in ("scene_names", "split", "scene")):
        raise RuntimeError("Official split lists not found and Cell 1's DATA is unavailable. Enable Internet and `pip install --no-deps nuscenes-devkit`, or set OFFICIAL_SPLITS_PY.")
    nm = [str(n) for n in old["scene_names"]]
    codes = {nm[int(s)]: int(old["split"][old["scene"] == s][0]) for s in np.unique(old["scene"])}
    te = sorted(n for n, c in codes.items() if c == 2); tr = sorted(n for n, c in codes.items() if c in (0, 1))
    want_tr, want_te = (8, 2) if mini else (700, 150)
    if len(tr) != want_tr or len(te) != want_te:
        raise RuntimeError(f"Cell 1 split sizes {len(tr)}/{len(te)} differ from the official {want_tr}/{want_te}; refusing to use it.")
    vals = dict(train=tr, val=te, mini_train=tr, mini_val=te, train_detect=tr, train_track=[], _origin="reused from Cell 1 (which reported using the official lists); sizes verified")
    return vals, "Cell 1 DATA", sha(dict(train=tr, test=te))

def make_split_v3(names):
    off, path, h = official_splits(); mini = "mini" in NUSC_VERSION
    tr_off, te = set(off["mini_train" if mini else "train"]), set(off["mini_val" if mini else "val"]); names = [str(n) for n in names]
    if set(names) != (tr_off | te): raise RuntimeError(f"Scene names do not equal the official train+val lists ({len(set(names) ^ (tr_off | te))} differ).")
    old = globals().get("DATA"); val, how, info = None, None, {}
    if old is not None and all(k in old for k in ("scene_names", "split", "scene")):
        nm = [str(n) for n in old["scene_names"]]; codes = {nm[int(s)]: int(old["split"][old["scene"] == s][0]) for s in np.unique(old["scene"])}
        o_val = {n for n, c in codes.items() if c == 1}; o_te = {n for n, c in codes.items() if c == 2}
        info = dict(original_test_equals_official_val=(o_te == te), original_val_subset_of_official_train=(o_val <= tr_off))
        if o_val and o_val <= tr_off and 0.05 <= len(o_val) / len(tr_off) <= 0.3: val, how = o_val, "reused original Cell 1 validation scenes"
    if val is None:
        ranked = sorted(tr_off, key=lambda n: hashlib.sha256((n + "|val_v3").encode()).hexdigest())
        val, how = set(ranked[:max(1, round(VAL_FRACTION * len(tr_off)))]), "deterministic hash-ranked subset of official train"
    code = np.array([2 if n in te else (1 if n in val else 0) for n in names], np.int8)
    man = dict(source=off.get("_origin", "official nuScenes devkit scene lists"), splits_file=path, splits_file_sha=h, val_selection=how, comparison_with_original=info,
               note="'test' = official nuScenes validation split used internally; NOT the hidden nuScenes test benchmark.",
               **{k: sorted(n for n, c in zip(names, code) if c == i) for i, k in enumerate(("train", "val", "test"))})
    return code, man

# ------------------------------ world tensors ------------------------------
def to_world(T, scene_split, device):
    tr = scene_split[T["a_s"]] == 0; cls_p = np.array([(T["a_cls"][tr] == c).sum() for c in range(3)], np.float64); cls_p /= cls_p.sum()
    wl = np.array([np.median(T["a_wl"][tr & (T["a_cls"] == c)], 0) if (tr & (T["a_cls"] == c)).any() else [1.0, 1.0] for c in range(3)], np.float32)
    sp = np.linalg.norm(T["a_v"][tr & T["a_vv"]], axis=1); spq = np.quantile(sp, np.linspace(0, 1, 101)) if len(sp) else np.zeros(101)
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)
    W = SimpleNamespace(ego=t(T["ego_tab"]), ts=t(T["ts_tab"]), fobj=t(T["fobj"]), row=t(T["row"]), xy=t(T["a_xy"]), yaw=t(T["a_yaw"]), wl=t(T["a_wl"]),
                        cls=t(T["a_cls"]), cls_cdf=t(np.cumsum(cls_p)), cls_wl=t(wl), spq=t(spq), device=device)
    W.NS, W.NF = T["ego_tab"].shape[:2]; W.NI = T["row"].shape[0]
    W.inst_scene = torch.zeros(W.NI, dtype=torch.long, device=device); W.inst_scene[t(T["a_inst"])] = t(T["a_s"])
    W.ghost_stats = dict(class_probs=cls_p.tolist(), median_width_length=wl.tolist(), speed_median=float(spq[50]), source="training split annotations",
                         placement="ASSUMED: uniform in a disc of radius RANGE_M around the ego at birth; uniform heading; constant velocity")
    return W

# ------------------------------ corruption field ------------------------------
def _markov(u, p, a):
    """u (...,F) uniforms, p marginal (...), a = P(on|on). Stationary chain with marginal p."""
    b = p * (1 - a) / (1 - p).clamp(min=1e-6); out = torch.zeros_like(u, dtype=torch.bool); st = u[..., 0] < p; out[..., 0] = st
    for f in range(1, u.shape[-1]): st = u[..., f] < torch.where(st, a, b); out[..., f] = st
    return out
def _ar1(e, rho):
    z = e.clone(); c = math.sqrt(max(0.0, 1 - rho * rho))
    for f in range(1, e.shape[-2]): z[..., f, :] = rho * z[..., f - 1, :] + c * e[..., f, :]
    return z

@torch.no_grad()
def make_field(W, seed, p=0.0, temporal=True, rho=RHO, drop_stay=DROP_STAY, ghost_stay=GHOST_STAY, pfrag=0.0, passoc=0.0):
    """All randomness of one realisation, keyed by (instance, frame) or (scene, slot, frame), so it does not depend on token order.
    temporal=False: iid noise (rho=0), iid dropout, false positives redrawn every frame. Same seed -> same innovations in both protocols.
    Dropout persistence is max(drop_stay, p): never anti-persistent; the effective value equals p when p >= drop_stay."""
    dev = W.device; g = torch.Generator(device=dev).manual_seed(int(seed))
    rn = lambda *s: torch.randn(*s, device=dev, generator=g); ru = lambda *s: torch.rand(*s, device=dev, generator=g)
    p_s = torch.as_tensor(p, dtype=torch.float32, device=dev).expand(W.NS).clamp(0, 0.99)
    z = rn(W.NI, W.NF, 5); um = ru(W.NI, W.NF); uf = ru(W.NI, W.NF); ua = ru(W.NI, W.NF)
    gz = rn(W.NS, G_SLOTS, W.NF, 5); ugm = ru(W.NS, G_SLOTS, W.NF); uga = ru(W.NS, G_SLOTS, W.NF); gu = ru(W.NS, G_SLOTS, W.NF, 5)
    if temporal: z, gz = _ar1(z, rho), _ar1(gz, rho)
    p_i = p_s[W.inst_scene]; p_g = p_s.view(-1, 1).expand(-1, G_SLOTS)
    a_i = torch.maximum(p_i, torch.full_like(p_i, drop_stay)) if temporal else p_i
    a_g = torch.maximum(p_g, torch.full_like(p_g, drop_stay)) if temporal else p_g
    half = torch.full((W.NS, G_SLOTS), 0.5, device=dev)
    alive = _markov(uga, half, torch.full_like(half, ghost_stay if temporal else 0.5))
    born = torch.arange(W.NF, device=dev).repeat(W.NS, G_SLOTS, 1)
    if temporal:
        for f in range(1, W.NF): born[..., f] = torch.where(alive[..., f] & alive[..., f - 1], born[..., f - 1], born[..., f])
    return dict(z=z, miss=_markov(um, p_i, a_i), frag=uf < pfrag, assoc=ua < passoc, has_assoc=passoc > 0,
                gz=gz, gmiss=_markov(ugm, p_g, a_g), alive=alive, born=born, gu=gu)

# ------------------------------ observation model ------------------------------
def _to_ego(xy, pose):  # xy (B,...,2) world float64, pose (B,3)
    sh = (-1,) + (1,) * (xy.dim() - 2); c, s = torch.cos(pose[:, 2]).view(sh), torch.sin(pose[:, 2]).view(sh)
    dx, dy = xy[..., 0] - pose[:, 0].view(sh), xy[..., 1] - pose[:, 1].view(sh)
    return torch.stack([c * dx + s * dy, -s * dx + c * dy], -1)

@torch.no_grad()
def observe(W, s, f, fld=None, sigma=0.0, n=0, d=0):
    """Model inputs for anchors (scene s, keyframe f): the scene snapshot of keyframe f-d, expressed in the ego frame of keyframe f.
    Reads only frames <= f-d. Returns objs (B,K,11), mask (B,K), rel (B,K,4)=[age/3, vel_valid, log1p(inconsistency)/2, inc_valid].
    False positives (fld and n>0) go through the SAME feature code as real objects, from their observed history only."""
    dev = W.device; B = s.shape[0]; f0 = f - d; assert bool((f0 >= 0).all()), "latency reaches before the scene start"
    lag = torch.arange(N_LAGS, device=dev); fr = f0.view(B, 1) - lag; okf = fr >= 0; fr = fr.clamp(min=0); tl = W.ts[s.view(B, 1), fr]   # (B,L)
    ids = W.fobj[s, f0]; idc = ids.clamp(min=0); M = ids.shape[1]
    rows = W.row[idc.unsqueeze(-1), fr.unsqueeze(1)]; ex = (rows >= 0) & (ids >= 0).unsqueeze(-1) & okf.unsqueeze(1); rc = rows.clamp(min=0)
    xy = W.xy[rc]; yaw = W.yaw[rc[..., 0]]; wl = W.wl[rc[..., 0]]; cls = W.cls[rc[..., 0]]
    det = ex.clone(); noise = torch.zeros(B, M, N_LAGS, 5, device=dev); frag = torch.zeros(B, M, N_LAGS, dtype=torch.bool, device=dev); assoc = None
    if fld is not None:
        ii, ff = idc.unsqueeze(-1), fr.unsqueeze(1)
        det &= ~fld["miss"][ii, ff]; noise = fld["z"][ii, ff]; frag = fld["frag"][ii, ff] & okf.unsqueeze(1)
        if fld["has_assoc"]: assoc = fld["assoc"][idc, f0.view(B, 1)]
    nn_ = torch.as_tensor(n, device=dev).expand(B)
    if fld is not None and int(nn_.max()) > 0:
        ss = s.view(B, 1, 1); gi = torch.arange(G_SLOTS, device=dev).view(1, -1, 1); ff = fr.unsqueeze(1)
        al = fld["alive"][ss, gi, ff]; bo = fld["born"][ss, gi, ff]; b0 = bo[..., 0]
        gex = al & (bo == b0.unsqueeze(-1)) & al[..., :1] & okf.unsqueeze(1) & (gi < 2 * nn_.view(B, 1, 1))
        gdet = gex & ~fld["gmiss"][ss, gi, ff]
        u = fld["gu"][s.view(B, 1), gi.squeeze(-1), b0].double(); pb = W.ego[s.view(B, 1), b0]
        r = RANGE_M * torch.sqrt(u[..., 0]); th = 2 * math.pi * u[..., 1]; hd = pb[..., 2] + 2 * math.pi * u[..., 2]
        gc_ = torch.searchsorted(W.cls_cdf, u[..., 3].contiguous(), right=True).clamp(max=2)
        speed = W.spq[(u[..., 4] * 100).round().long()]
        p0 = pb[..., :2] + torch.stack([r * torch.cos(th), r * torch.sin(th)], -1); vw = torch.stack([speed * torch.cos(hd), speed * torch.sin(hd)], -1)
        dtg = tl.unsqueeze(1) - W.ts[s.view(B, 1), b0].unsqueeze(-1)
        gxy = p0.unsqueeze(2) + vw.unsqueeze(2) * dtg.unsqueeze(-1)
        xy = torch.cat([xy, gxy], 1); yaw = torch.cat([yaw, hd], 1); wl = torch.cat([wl, W.cls_wl[gc_]], 1); cls = torch.cat([cls, gc_], 1)
        ex = torch.cat([ex, gex], 1); det = torch.cat([det, gdet], 1); noise = torch.cat([noise, fld["gz"][ss, gi, ff]], 1)
        frag = torch.cat([frag, torch.zeros_like(gex)], 1)
        if assoc is not None: assoc = torch.cat([assoc, torch.zeros(B, G_SLOTS, dtype=torch.bool, device=dev)], 1)
    C = xy.shape[1]
    sg = torch.as_tensor(sigma, dtype=torch.float64, device=dev).expand(B).view(B, 1, 1, 1)
    obs = xy + sg * noise[..., 0:2].double(); sg1 = sg.view(B, 1)
    yobs = yaw + 0.1 * sg1 * noise[:, :, 0, 2].double()
    dts = tl[:, :1] - tl                                                                  # (B,L), >= 0
    pref = torch.nn.functional.pad(torch.cumsum(frag.long(), -1), (1, 0))                # pref[..., i] = breaks among lags < i
    linked = pref[..., :N_LAGS] == 0                                                        # unbroken back to lag 0

    def velocity(j):
        """Past-only velocity of the observation at lag j (B,C): previous DETECTED keyframe within 3 lags and VEL_DT_MAX."""
        cand = j.unsqueeze(-1) + torch.arange(1, 4, device=dev); cc = cand.clamp(max=N_LAGS - 1)
        dsub = dts.unsqueeze(1).expand(-1, C, -1)
        dt = torch.gather(dsub, 2, cc) - torch.gather(dsub, 2, j.unsqueeze(-1))
        unbroken = torch.gather(pref, 2, cc) == torch.gather(pref, 2, j.unsqueeze(-1))
        good = (cand < N_LAGS) & torch.gather(det, 2, cc) & unbroken & (dt > VEL_DT_MIN) & (dt <= VEL_DT_MAX)
        has = good.any(-1) & torch.gather(det, 2, j.unsqueeze(-1)).squeeze(-1)
        k = torch.gather(cc, 2, good.long().argmax(-1, keepdim=True)).squeeze(-1)
        g2 = lambda x, i: torch.gather(x, 2, i.view(B, C, 1, 1).expand(-1, -1, 1, x.shape[-1])).squeeze(2)
        dtk = (dts.gather(1, k) - dts.gather(1, j)).clamp(min=VEL_DT_MIN)
        v = (g2(xy, j) - g2(xy, k)) / dtk.unsqueeze(-1) + 0.25 * sg1.unsqueeze(-1) * g2(noise, j)[..., 3:5].double()
        return torch.where(has.unsqueeze(-1), v, torch.zeros_like(v)), has, k

    zero = torch.zeros(B, C, dtype=torch.long, device=dev)
    vel, vv, k1 = velocity(zero); ppos = torch.gather(obs, 2, k1.view(B, C, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)
    pdt = dts.gather(1, k1); pvel, pvv, _ = velocity(k1)
    if assoc is not None and bool(assoc.any()):               # SINGLE-FRAME association corruption (not a persistent ID switch)
        dist = torch.cdist(obs[:, :, 0], obs[:, :, 0]); bad = ~(det[:, :, 0] & det[:, :, 1])
        dist = dist.masked_fill(bad.unsqueeze(1) | torch.eye(C, dtype=torch.bool, device=dev), float("inf")); dmin, q = dist.min(2)
        sw = assoc & vv & (k1 == 1) & torch.isfinite(dmin); q2 = q.unsqueeze(-1).expand(-1, -1, 2)
        wrong = torch.gather(obs[:, :, 1], 1, q2); wv = (obs[:, :, 0] - wrong) / dts[:, 1].view(B, 1, 1).clamp(min=VEL_DT_MIN)
        vel = torch.where(sw.unsqueeze(-1), wv, vel); ppos = torch.where(sw.unsqueeze(-1), wrong, ppos)
        pvel = torch.where(sw.unsqueeze(-1), torch.gather(pvel, 1, q2), pvel); pvv = torch.where(sw, torch.gather(pvv, 1, q), pvv)
    age = torch.cumprod((det[..., 1:4] & linked[..., 1:4]).long(), -1).sum(-1)
    inc_ok = vv & pvv; inc = torch.linalg.norm(obs[:, :, 0] - (ppos + pvel * pdt.unsqueeze(-1)), dim=-1) * inc_ok
    rel = torch.stack([age.float() / 3, vv.float(), (torch.log1p(inc) / 2).float(), inc_ok.float()], -1)
    pose = W.ego[s, f]; pos = _to_ego(obs[:, :, 0], pose); h = pose[:, 2].view(B, 1); yr = yobs - h
    c, sn = torch.cos(h), torch.sin(h); ve = torch.stack([c * vel[..., 0] + sn * vel[..., 1], -sn * vel[..., 0] + c * vel[..., 1]], -1)
    feat = torch.cat([pos.float(), torch.cos(yr).float().unsqueeze(-1), torch.sin(yr).float().unsqueeze(-1), wl.flip(-1), ve.float(),
                      torch.nn.functional.one_hot(cls, 3).float()], -1)
    dist = torch.linalg.norm(pos, dim=-1); key = torch.where(det[:, :, 0] & (dist < RANGE_M), dist, torch.full_like(dist, float("inf")))
    key, order = torch.sort(key, dim=1, stable=True); order = order[:, :K]; m = torch.isfinite(key[:, :K])
    take = lambda x: torch.gather(x, 1, order.unsqueeze(-1).expand(-1, -1, x.shape[-1])) * m.unsqueeze(-1)
    o, rl = take(feat), take(rel)
    if o.shape[1] < K:
        pad = K - o.shape[1]; o = torch.nn.functional.pad(o, (0, 0, 0, pad)); rl = torch.nn.functional.pad(rl, (0, 0, 0, pad)); m = torch.nn.functional.pad(m, (0, pad))
    return o, m, rl

def scene_boxes(W, frames, ids):
    """World-frame state of instances `ids` (B,F,M) at keyframes `frames` (B,F); ok=False where not annotated."""
    rows = W.row[ids.clamp(min=0), frames.unsqueeze(-1)]; ok = (rows >= 0) & (ids >= 0); rc = rows.clamp(min=0)
    return W.xy[rc], W.yaw[rc], W.wl[rc], ok

@torch.no_grad()
def future_scene(W, s, f):
    """EVALUATION LABELS ONLY. Every annotated dynamic object (no token cap, no range filter) in keyframes f..f+FUT.
    now[k]  : objects present in frame f+k (k=0..FUT), box (x,y,yaw,length,width) in the anchor ego frame.
    nxt[k]  : the same instance at f+k+1 if annotated there (k=0..FUT-1), for interpolation."""
    B = s.shape[0]; fr = f.view(B, 1) + torch.arange(FUT + 1, device=W.device); ids = W.fobj[s.view(B, 1), fr]; pose = W.ego[s, f]
    def box(frames, ids_):
        xy, yaw, wl, ok = scene_boxes(W, frames, ids_); h = pose[:, 2].view(B, 1, 1)
        return torch.cat([_to_ego(xy, pose).float(), (yaw - h).float().unsqueeze(-1), wl.flip(-1)], -1), ok
    now, v_now = box(fr, ids); nxt, v_nxt = box(fr[:, 1:], ids[:, :-1])
    return dict(now=now, valid=v_now, nxt=nxt, both=v_now[:, :-1] & v_nxt, ids=ids)

# ------------------------------ evaluation conditions ------------------------------
LEVELS_V3 = {"L1": (0.25, 0.1, 1), "L2": (0.5, 0.2, 2), "L3": (1.0, 0.3, 4), "L4": (2.0, 0.5, 8),
             "E1": (3.0, 0.7, 12), "E2": (4.0, 0.8, 16), "E3": (6.0, 0.9, 24)}              # (sigma m, p_drop, n false); E* beyond training range
_FRAG = dict(zip(LEVELS_V3, [0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0])); _ASSOC = dict(zip(LEVELS_V3, [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]))
def get_cond(kind, level="L0"):
    """clean | t_{meas,drop,fp,comb} (temporal) | i_{...} (independent) | frag | assoc1 (single-frame) | latency (L1=1, L2=2 keyframes)."""
    c = dict(kind=kind, level=level, sigma=0.0, p=0.0, n=0, pfrag=0.0, passoc=0.0, d=0, temporal=True, rho=RHO, drop_stay=DROP_STAY, ghost_stay=GHOST_STAY)
    if kind == "clean": return c
    if kind == "latency": c["d"] = {"L1": 1, "L2": 2}[level]; return c
    if kind == "frag": c["pfrag"] = _FRAG[level]; return c
    if kind == "assoc1": c["passoc"] = _ASSOC[level]; return c
    fam, typ = kind.split("_"); assert fam in ("t", "i") and typ in ("meas", "drop", "fp", "comb"), kind
    sg, p, n = LEVELS_V3[level]; c["temporal"] = fam == "t"
    if typ in ("meas", "comb"): c["sigma"] = sg
    if typ in ("drop", "comb"): c["p"] = p
    if typ in ("fp", "comb"): c["n"] = n
    return c
def cond_seed(c, draw):                                            # t_x and i_x share innovations
    fam = c["kind"].split("_")[-1]; fams = ["meas", "drop", "fp", "comb", "frag", "assoc1", "latency", "clean"]
    lv = 0 if c["level"] == "L0" else list(LEVELS_V3).index(c["level"])
    return 50_000 + 1000 * fams.index(fam) + 100 * lv + draw
def cond_field(W, c, draw):
    if c["kind"] in ("clean", "latency"): return None
    return make_field(W, cond_seed(c, draw), p=c["p"], temporal=c["temporal"], rho=c["rho"], drop_stay=c["drop_stay"], ghost_stay=c["ghost_stay"], pfrag=c["pfrag"], passoc=c["passoc"])

# ------------------------------ unit tests on a synthetic nuScenes-format world ------------------------------
def write_synthetic_meta(d, future_shift=0.0, after=10**9):
    """1 scene, 12 keyframes, ego 4 m/s along +x. A: frames 0,2..11 (gap at 1); S: static; E: entrant from frame 6;
    X: leaves after frame 4. future_shift moves every annotation with frame > after (leakage test)."""
    d = Path(d); d.mkdir(parents=True, exist_ok=True); NFr = 12; q = lambda h: [math.cos(h / 2), 0, 0, math.sin(h / 2)]
    cat = next((c for c in ("vehicle.car", "human.pedestrian.adult") if cat_to_cls(c) >= 0), None)
    objs = dict(A=([0] + list(range(2, NFr)), lambda t: (10 + 2.0 * t, 3.0)), S=(range(NFr), lambda t: (20.0, -5.0)),
                E=(range(6, NFr), lambda t: (30.0, 5.0)), X=(range(0, 5), lambda t: (15.0, 8.0)))
    ann = []
    for name, (frames, pos) in objs.items():
        frames = list(frames)
        for n, f in enumerate(frames):
            x, y = pos(0.5 * f); x += future_shift * (f > after)
            ann.append(dict(token=f"{name}{f}", sample_token=f"s{f}", instance_token=name, translation=[x, y, 0], size=[2.0, 4.0, 1.5], rotation=q(0.0),
                            prev=f"{name}{frames[n - 1]}" if n else "", next=f"{name}{frames[n + 1]}" if n + 1 < len(frames) else ""))
    tabs = dict(scene=[dict(name="syn", first_sample_token="s0")], sample=[dict(token=f"s{f}", timestamp=500000 * f, next=f"s{f+1}" if f + 1 < NFr else "") for f in range(NFr)],
                sensor=[dict(token="L", channel="LIDAR_TOP")], calibrated_sensor=[dict(token="c", sensor_token="L")],
                sample_data=[dict(sample_token=f"s{f}", ego_pose_token=f"e{f}", calibrated_sensor_token="c", is_key_frame=True) for f in range(NFr)],
                ego_pose=[dict(token=f"e{f}", translation=[2.0 * f + future_shift * (f > after), 0, 0], rotation=q(0.0)) for f in range(NFr)],
                category=[dict(token="k", name=cat)], instance=[dict(token=n, category_token="k") for n in objs], sample_annotation=ann)
    for n, v in tabs.items(): json.dump(v, open(d / f"{n}.json", "w"))
    return d

def run_unit_tests():
    ts = 0.5 * np.arange(6); xy = np.stack([3.0 * ts, np.ones(6)], 1); prev = np.array([-1, 0, 1, 2, 3, 4]); one = np.zeros(6, int)
    v, ok = past_only_velocity(xy, ts, prev, one, one)
    check("velocity: constant-velocity track", np.allclose(v[1:], [3, 0]) and ok[1:].all())
    check("velocity: track start falls back to 0 / invalid", not ok[0] and np.all(v[0] == 0))
    x2 = xy.copy(); x2[3:] += 100; check("velocity: future positions do not change past values", np.allclose(past_only_velocity(x2, ts, prev, one, one)[0][:3], v[:3]))
    t3 = ts.copy(); t3[2] = t3[1]; t3[4] = t3[3] + 3; ok3 = past_only_velocity(xy, t3, prev, one, one)[1]; check("velocity: dt=0 and dt=3 s rejected", not ok3[2] and not ok3[4])
    t4 = ts.copy(); t4[3:] += 0.1; check("velocity: uses true dt", np.allclose(past_only_velocity(xy, t4, prev, one, one)[0][3], [1.5 / 0.6, 0]))
    other = one.copy(); other[0] = 1; check("velocity: previous annotation of another instance rejected", not past_only_velocity(xy, ts, prev, other, one)[1][1])
    with tempfile.TemporaryDirectory() as tmp:
        T = build_tables(write_synthetic_meta(Path(tmp) / "a")); W = to_world(T, np.zeros(1, np.int8), DEVICE)
        L = lambda x: torch.tensor(x, device=DEVICE)
        def token(f, world=W, obj_xy=(None, 3.0), **kw):
            o, m, r = observe(world, L([0]), L([f]), **kw); hit = m[0] & (torch.abs(o[0, :, 1] - obj_xy[1]) < 0.6)
            return (o[0][hit][0], r[0][hit][0]) if bool(hit.any()) else None
        a = token(2)[1]; check("exact frames: at frame 2, missing frame 1 is NOT replaced by frame 0 (age 0)", float(a[0]) == 0.0 and float(a[1]) == 1.0, "velocity from frame 0 uses dt=1.0 s")
        o2 = token(2)[0]; check("exact frames: gap velocity uses the true 1.0 s difference", abs(float(o2[6]) - 2.0) < 1e-5)
        a3 = token(3)[1]; check("exact frames: at frame 3 the previous keyframe is frame 2 (age 1, not 2)", abs(float(a3[0]) - 1 / 3) < 1e-6)
        check("exact frames: frame 1 is unavailable for the gapped object", int(W.row[0, 1]) == -1)
        fs = future_scene(W, L([0]), L([3])); n_per = fs["valid"][0].sum(1).tolist()
        check("future labels: entrant appears exactly from its first annotated frame", n_per == [3, 3, 2, 3, 3, 3, 3], str(n_per))
        check("future labels: aligned to timestamps (static object fixed in anchor frame)", bool(torch.allclose(fs["now"][0, :, 1, 0], torch.full((7,), 14.0, device=DEVICE))))
        base = observe(W, L([0, 0]), L([3, 4]))
        T2 = build_tables(write_synthetic_meta(Path(tmp) / "b", future_shift=50.0, after=4)); W2 = to_world(T2, np.zeros(1, np.int8), DEVICE)
        alt = observe(W2, L([0, 0]), L([3, 4]))
        check("leakage: changing annotations after t leaves all inputs at t unchanged", all(torch.equal(x, y) for x, y in zip(base, alt)) and np.array_equal(T["ego"][:2], T2["ego"][:2]))
        # latency: anchor f=6, d=2 -> snapshot of frame 4 in the ego frame of frame 6 (ego x = 12)
        o, m, _ = observe(W, L([0]), L([6]), d=2); got = sorted((round(float(x), 2), round(float(y), 2)) for x, y in o[0][m[0]][:, :2])
        check("latency: snapshot holds objects present at t-d only (keeps leaver, excludes entrant)", got == [(2.0, 3.0), (3.0, 8.0), (8.0, -5.0)], str(got))
        # false positives and dropout
        f1 = make_field(W, 7, temporal=True, ghost_stay=1.0 - 1e-9); o_, m_, r_ = observe(W, L([0]), L([8]), f1, 0.0, 24)
        real = observe(W, L([0]), L([8]))[1].sum(); check("false positives: added by the simulator", int(m_.sum()) > int(real), f"{int(m_.sum() - real)} added")
        f2 = make_field(W, 7, temporal=True, ghost_stay=1.0 - 1e-9); a_ = observe(W, L([0]), L([8]), f2, 0.0, 24)[2]; check("corruption: same seed gives identical features", torch.equal(a_, r_))
        fz = make_field(W, 7, temporal=True, ghost_stay=1.0 - 1e-9); _, mg, rg = observe(W, L([0]), L([8]), fz, 1.0, 24)
        inc = rg[mg][rg[mg][:, 3] > 0][:, 2]
        check("false positives: measurement noise applies to them too (no zero-inconsistency fingerprint)", len(inc) > 3 and bool((inc > 0).all()), f"{len(inc)} tokens")
        fa = make_field(W, 3, passoc=1.0); fc = observe(W, L([0]), L([8]), fa)[0]; base8 = observe(W, L([0]), L([8]))[0]
        check("association: single-frame error changes velocity, not current position", bool((fc[..., 6:8] - base8[..., 6:8]).abs().sum() > 0) and torch.allclose(fc[..., :2], base8[..., :2]))
        ff_ = make_field(W, 4, pfrag=1.0); _, mf, rf = observe(W, L([0]), L([8]), ff_); check("fragmentation: resets age and velocity validity", bool((rf[mf][:, :2] == 0).all()))
    dims = SimpleNamespace(NS=200, NF=40, NI=5000, device=DEVICE, inst_scene=torch.arange(5000, device=DEVICE) % 200)
    for p in (0.2, 0.5, 0.8):
        for temporal in (True, False):
            fl = make_field(dims, 11, p=p, temporal=temporal); ms = fl["miss"]; marg = float(ms.float().mean())
            pers = float((ms[:, 1:] & ms[:, :-1]).sum() / ms[:, :-1].sum()); want = max(p, DROP_STAY) if temporal else p
            check(f"dropout p={p} temporal={temporal}: marginal and persistence", abs(marg - p) < 0.02 and abs(pers - want) < 0.02, f"marginal {marg:.3f}, P(miss|miss) {pers:.3f}")
            z = fl["z"]; r = float((z[:, 1:] * z[:, :-1]).mean())
            check(f"noise temporal={temporal}: unit variance and lag-1 correlation", abs(float(z.var()) - 1) < 0.02 and abs(r - (RHO if temporal else 0)) < 0.02, f"corr {r:.3f}")
            al = float(fl["alive"].float().mean()); check(f"false-positive slots alive half of the time (temporal={temporal})", abs(al - 0.5) < 0.02, f"{al:.3f}")
run_unit_tests()

# ------------------------------ build / load real data ------------------------------
META_V3 = Path(find_meta_dir(NUSC_ROOT, NUSC_VERSION))
_files = ["scene", "sample", "sensor", "calibrated_sensor", "sample_data", "ego_pose", "category", "instance", "sample_annotation"]
META_FP = {n: file_sha(META_V3 / f"{n}.json") for n in _files}
_names = [s["name"] for s in load_json(META_V3 / "scene.json")]
SCENE_SPLIT, SPLIT_MANIFEST = make_split_v3(_names)
_catmap = {c["name"]: int(cat_to_cls(c["name"])) for c in load_json(META_V3 / "category.json")}
CACHE_CFG = dict(schema=SCHEMA_V3, version=NUSC_VERSION, meta=META_FP, split=sha(SPLIT_MANIFEST), HIST=HIST, FUT=FUT, catmap=_catmap,
                 builder=code_fp(build_tables, past_only_velocity, _yaw), vel_dt=[VEL_DT_MIN, VEL_DT_MAX])
_cache = CACHE_V3 / f"tables_{sha(CACHE_CFG)}.npz"
if _cache.exists():
    DATA_V3 = dict(np.load(_cache)); say(f"loaded {_cache.name}")
else:
    DATA_V3 = build_tables(META_V3); atomic_npz(_cache, **DATA_V3); say(f"built {_cache.name}")
DATA_V3_ID = sha(dict(cache=CACHE_CFG, K=K, RANGE_M=RANGE_M, N_LAGS=N_LAGS, G=G_SLOTS, code=code_fp(observe, make_field, to_world, _markov, _ar1)))
WORLD = to_world(DATA_V3, SCENE_SPLIT, DEVICE)

SPLITS_V3 = {}
for _i, _nm in enumerate(("train", "val", "test")):
    idx = np.where(SCENE_SPLIT[DATA_V3["AS"]] == _i)[0]; t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(DEVICE)
    sp = dict(s=t(DATA_V3["AS"][idx]), f=t(DATA_V3["AF"][idx]), ego=t(DATA_V3["ego"][idx]), fut=t(DATA_V3["fut"][idx]))
    parts = [observe(WORLD, sp["s"][i:i + 512], sp["f"][i:i + 512]) for i in range(0, len(idx), 512)]
    sp["objs"], sp["mask"], sp["rel"] = (torch.cat([p[j] for p in parts]) for j in range(3)); SPLITS_V3[_nm] = sp
    check(f"{_nm}: non-empty and finite", len(idx) > 0 and all(bool(torch.isfinite(sp[k].float()).all()) for k in ("ego", "fut", "objs", "rel")), f"{len(idx)} samples")

def check_real_data():
    D = DATA_V3; sets = [set(SPLIT_MANIFEST[k]) for k in ("train", "val", "test")]
    check("split: scene sets are disjoint", not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2]))
    r = D["row"]; ii, ff = np.nonzero(r >= 0); check("alignment: row[instance, frame] points to that instance and frame", np.array_equal(D["a_inst"][r[ii, ff]], ii) and np.array_equal(D["a_f"][r[ii, ff]], ff))
    pv = D["a_prev"]; has = pv >= 0
    check("alignment: every prev link is the most recent earlier annotation", all((D["row"][D["a_inst"][has], np.clip(D["a_f"][has] - k, 0, None)][(D["a_f"][has] - D["a_f"][pv[has]]) > k] == -1).all() for k in (1, 2, 3)))
    say(f"prev links that skip at least one keyframe: {int(D['gap_links'])} of {int(has.sum())} ({100 * D['gap_links'] / max(1, has.sum()):.3f}%) <- the v2 code mis-aligned these")
    sp = SPLITS_V3["test"]; fmax = int(sp["f"].median()); idx = torch.where(sp["f"] == fmax)[0][:64]
    before = observe(WORLD, sp["s"][idx], sp["f"][idx])
    W2 = SimpleNamespace(**vars(WORLD)); W2.xy = WORLD.xy.clone(); W2.yaw = WORLD.yaw.clone()
    fut_rows = torch.from_numpy(D["a_f"] > fmax).to(DEVICE); W2.xy[fut_rows] += 137.0; W2.yaw[fut_rows] += 1.0
    after = observe(W2, sp["s"][idx], sp["f"][idx])
    check("leakage (real data): perturbing all later annotations leaves inputs unchanged", all(torch.equal(a, b) for a, b in zip(before, after)))
    fs = future_scene(WORLD, sp["s"][:256], sp["f"][:256]); cur = fs["ids"][:, :1]
    entered = sum(int(((~(fs["ids"][:, k:k + 1].transpose(1, 2) == cur).any(-1)) & (fs["ids"][:, k] >= 0)).sum()) for k in range(1, FUT + 1))
    check("future labels include objects that were absent at t", entered > 0, f"{entered} object-frames in 256 test samples", critical=False)
    dt = np.diff(D["ts_tab"], axis=1)[np.arange(D["ts_tab"].shape[1] - 1)[None] < (D["nfr"][:, None] - 1)]
    check("keyframe spacing close to 0.5 s", abs(np.median(dt) - 0.5) < 0.05, f"median {np.median(dt):.3f}, range [{dt.min():.3f}, {dt.max():.3f}]", critical=False)
check_real_data()

MANIFEST = dict(data_id=DATA_V3_ID, cache_config=CACHE_CFG, split=SPLIT_MANIFEST, counts={k: int(v["ego"].shape[0]) for k, v in SPLITS_V3.items()},
    feature_schema=dict(objs=["x", "y", "cos", "sin", "length", "width", "vx", "vy", "cls0", "cls1", "cls2"], rel=["age/3", "vel_valid", "log1p(inc_m)/2", "inc_valid"]),
    assumptions=dict(RHO=RHO, DROP_STAY=DROP_STAY, GHOST_STAY=GHOST_STAY, ghosts=WORLD.ghost_stats, levels=LEVELS_V3,
        velocity_noise="independent channel, std 0.25*sigma; NOT derived from noisy positions (keeps marginals matched across protocols)",
        association="single-frame association corruption; does not reproduce persistent tracker ID switches", latency="perception only; ego pose/history are current"),
    limitations=["annotation-derived inputs, synthetic errors, not detector outputs", "open-loop evaluation", "static obstacles/map are not modelled"],
    env=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__))
atomic_json(MANIFEST, MANIFEST_V3 / f"manifest_{DATA_V3_ID}.json")
pd.DataFrame(CHECKS_V3).to_csv(MANIFEST_V3 / "cell6_checks.csv", index=False)
say(f"Cell 6 done | data_id={DATA_V3_ID} | {sum(c['passed'] for c in CHECKS_V3)}/{len(CHECKS_V3)} checks passed")
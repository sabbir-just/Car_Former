# =====================================================================
# CELL 1 — Config • nuScenes metadata -> cached dataset • shared code
# (models, noise protocol, metrics).  Safe to re-run; the dataset is cached.
# =====================================================================
import os, sys, json, time, math, glob, gc, shutil, random, platform, subprocess, logging
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

T0 = time.time()

# ------------------------------ CONFIG -------------------------------
NUSC_ROOT     = "/kaggle/input/datasets/syedazmulhasansabbir/nuscenes-car-former"  # folder that contains v1.0-trainval/
#   Any folder that contains (at any depth) <NUSC_VERSION>/scene.json, sample.json, ...
NUSC_VERSION  = "v1.0-trainval"     # use "v1.0-mini" for a quick debug run
RESUME_DIR    = None                # e.g. "/kaggle/input/my-previous-run-output" (folder holding runs/, cache/, logs/)
WORK          = Path("/kaggle/working")
SEEDS         = [0, 1, 2, 3, 4]
EPOCHS        = 60
BATCH_SIZE    = 256
LR            = 5e-4
WEIGHT_DECAY  = 1e-2
TIME_BUDGET_H = 11.0                # stop gracefully before Kaggle's 12 h limit
N_NOISE_DRAWS = 3                   # random noise draws per (noise type, level) at test time
INCLUDE_CKPTS_IN_ZIP = True
HIST, FUT, K, RANGE_M, DT = 3, 6, 48, 50.0, 0.5   # 3 past steps, 6 future steps (3 s @ 2 Hz), 48 objects, 50 m

CACHE, RUNS, RESULTS, LOGS = WORK/"cache", WORK/"runs", WORK/"results", WORK/"logs"
for d in (CACHE, RUNS, RESULTS, LOGS): d.mkdir(parents=True, exist_ok=True)
if RESUME_DIR and Path(RESUME_DIR).exists():
    for sub in ("cache", "runs", "logs"):
        if (Path(RESUME_DIR)/sub).exists():
            shutil.copytree(Path(RESUME_DIR)/sub, WORK/sub, dirs_exist_ok=True)
    print("Resumed files copied from", RESUME_DIR)

# ------------------------------ logging ------------------------------
logger = logging.getLogger("exp"); logger.setLevel(logging.INFO); logger.handlers.clear()
_fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
for h in (logging.FileHandler(LOGS/"train.log", mode="a"), logging.StreamHandler(sys.stdout)):
    h.setFormatter(_fmt); logger.addHandler(h)
log = logger.info

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
def time_left_h(): return TIME_BUDGET_H - (time.time() - T0) / 3600
log(f"Device={DEVICE} torch={torch.__version__} budget_left={time_left_h():.2f}h")

# ======================= DATASET BUILDING (numpy) =====================
def load_json(p):
    with open(p) as f: return json.load(f)
def quat_to_yaw(q):                       # q: (N,4) = w,x,y,z
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
def wrap(a): return (a + np.pi) % (2*np.pi) - np.pi
def cat_to_cls(name):                     # 0 vehicle, 1 pedestrian, 2 two-wheeler, -1 ignore
    if name.startswith(("vehicle.bicycle", "vehicle.motorcycle")): return 2
    if name.startswith("vehicle."): return 0
    if name.startswith("human.pedestrian"): return 1
    return -1

def find_meta_dir(root, version):
    hits = glob.glob(f"{root}/**/{version}/scene.json", recursive=True) + glob.glob(f"{root}/{version}/scene.json")
    if not hits: hits = glob.glob(f"{root}/**/scene.json", recursive=True)
    if not hits: raise FileNotFoundError(f"scene.json not found under {root}. Edit NUSC_ROOT in Cell 1.")
    return Path(hits[0]).parent

def _get_create_splits_scenes():
    """Load the official split lists straight from the devkit's splits.py (no heavy devkit dependencies needed)."""
    import urllib.request, types
    url = "https://raw.githubusercontent.com/nutonomy/nuscenes-devkit/master/python-sdk/nuscenes/utils/splits.py"
    src = urllib.request.urlopen(url, timeout=30).read().decode()
    stub = types.ModuleType("nuscenes"); stub.NuScenes = object          # splits.py only needs it for type hints
    had = sys.modules.get("nuscenes"); sys.modules["nuscenes"] = stub
    try:
        ns = {"__name__": "splits"}; exec(compile(src, "splits.py", "exec"), ns)
    finally:
        if had is None: sys.modules.pop("nuscenes", None)
        else: sys.modules["nuscenes"] = had
    return ns["create_splits_scenes"]

def make_split(names, version, seed=0):
    """0=train 1=val 2=test. Official nuScenes train/val scenes if the devkit splits are importable
    (official val -> our test, 10% of official train scenes -> our val); else a seeded 70/10/20 scene split."""
    n = len(names); split = np.zeros(n, np.int8); rng = np.random.RandomState(seed); ok = False
    try:
        create_splits_scenes = _get_create_splits_scenes()
        sp = create_splits_scenes(); mini = "mini" in version
        tr, te = set(sp["mini_train" if mini else "train"]), set(sp["mini_val" if mini else "val"])
        tr_i = [i for i, s in enumerate(names) if s in tr]; te_i = [i for i, s in enumerate(names) if s in te]
        ok = len(tr_i) > 0 and len(te_i) > 0
    except Exception as e:
        log(f"Official splits unavailable ({type(e).__name__}: {e}); using random scene split.")
    if ok:
        rng.shuffle(tr_i); nv = max(1, int(round(0.1*len(tr_i))))
        split[tr_i[:nv]] = 1; split[te_i] = 2; log("Using OFFICIAL nuScenes scene splits (official val = test).")
    else:
        perm = rng.permutation(n); nt, nv = max(1, int(0.2*n)), max(1, int(0.1*n))
        split[perm[:nt]] = 2; split[perm[nt:nt+nv]] = 1; log("Using RANDOM 70/10/20 scene split.")
    return split

def build_dataset(meta):
    t = time.time(); log(f"Building dataset from {meta} ...")
    scenes, samples = load_json(meta/"scene.json"), load_json(meta/"sample.json")
    s_idx = {s["token"]: i for i, s in enumerate(samples)}; Ns = len(samples)
    s_ts = np.array([s["timestamp"] for s in samples], np.float64) / 1e6
    lidar_sensors = {s["token"] for s in load_json(meta/"sensor.json") if s["channel"] == "LIDAR_TOP"}
    lidar_calib = {c["token"] for c in load_json(meta/"calibrated_sensor.json") if c["sensor_token"] in lidar_sensors}
    sd = load_json(meta/"sample_data.json")
    s2pose = {d["sample_token"]: d["ego_pose_token"] for d in sd if d["is_key_frame"] and d["calibrated_sensor_token"] in lidar_calib}
    del sd; gc.collect()
    needed = set(s2pose.values()); pose = {}
    for e in load_json(meta/"ego_pose.json"):
        if e["token"] in needed: pose[e["token"]] = e
    ego_xy = np.zeros((Ns, 2)); ego_yaw = np.zeros(Ns)
    for tok, pt in s2pose.items():
        i = s_idx[tok]; e = pose[pt]
        ego_xy[i] = e["translation"][:2]; ego_yaw[i] = quat_to_yaw(np.array([e["rotation"]]))[0]
    del pose; gc.collect()

    cat_name = {c["token"]: c["name"] for c in load_json(meta/"category.json")}
    inst_cls = {i["token"]: cat_to_cls(cat_name[i["category_token"]]) for i in load_json(meta/"instance.json")}
    ann = load_json(meta/"sample_annotation.json"); A = len(ann)
    a_idx = {a["token"]: i for i, a in enumerate(ann)}
    a_sample = np.fromiter((s_idx[a["sample_token"]] for a in ann), np.int64, A)
    a_xy = np.array([a["translation"][:2] for a in ann], np.float64)
    a_wl = np.array([a["size"][:2] for a in ann], np.float32)            # width, length
    a_yaw = quat_to_yaw(np.array([a["rotation"] for a in ann], np.float64))
    a_cls = np.fromiter((inst_cls[a["instance_token"]] for a in ann), np.int64, A)
    a_next = np.fromiter((a_idx[a["next"]] if a["next"] else -1 for a in ann), np.int64, A)
    a_prev = np.fromiter((a_idx[a["prev"]] if a["prev"] else -1 for a in ann), np.int64, A)
    del ann, a_idx; gc.collect()
    ts = s_ts[a_sample]; a_v = np.zeros((A, 2))                           # global-frame velocity (finite diff.)
    m = a_next >= 0
    a_v[m] = (a_xy[a_next[m]] - a_xy[m]) / (ts[a_next[m]] - ts[m])[:, None]
    m2 = (~m) & (a_prev >= 0)
    a_v[m2] = (a_xy[m2] - a_xy[a_prev[m2]]) / (ts[m2] - ts[a_prev[m2]])[:, None]
    chain = np.full((A, FUT), -1, np.int64); cur = np.arange(A)           # chain[:,k] = same object at sample +k+1
    for k in range(FUT):
        nxt = np.where(cur >= 0, a_next[np.maximum(cur, 0)], -1); chain[:, k] = nxt; cur = nxt
    order = np.argsort(a_sample, kind="stable"); starts = np.searchsorted(a_sample[order], np.arange(Ns + 1))

    scene_samples = []
    for sc in scenes:
        lst, tk = [], sc["first_sample_token"]
        while tk:
            i = s_idx[tk]; lst.append(i); tk = samples[i]["next"]
        scene_samples.append(lst)
    total = sum(max(0, len(l) - FUT - HIST) for l in scene_samples)
    EGO = np.zeros((total, 12), np.float32); OBJ = np.zeros((total, K, 11), np.float32)
    MASK = np.zeros((total, K), bool); FUTR = np.zeros((total, FUT, 2), np.float32)
    OBJF = np.zeros((total, K, FUT, 3), np.float32); OBJV = np.zeros((total, K, FUT), bool)
    SCN = np.zeros(total, np.int32); n_out = 0
    for si, S in enumerate(scene_samples):
        for j in range(HIST, len(S) - FUT):
            i = S[j]; c, s_ = np.cos(ego_yaw[i]), np.sin(ego_yaw[i])
            def to_ego(xy):
                d = xy - ego_xy[i]; return np.stack([c*d[..., 0] + s_*d[..., 1], -s_*d[..., 0] + c*d[..., 1]], -1)
            past = S[j-HIST:j]; ry = wrap(ego_yaw[past] - ego_yaw[i])
            EGO[n_out] = np.concatenate([to_ego(ego_xy[past]).reshape(-1), np.sin(ry), np.cos(ry)])
            FUTR[n_out] = to_ego(ego_xy[S[j+1:j+1+FUT]])
            aa = order[starts[i]:starts[i+1]]; aa = aa[a_cls[aa] >= 0]
            p = to_ego(a_xy[aa]); d = np.hypot(p[:, 0], p[:, 1]); keep = d < RANGE_M
            aa, p, d = aa[keep], p[keep], d[keep]; o = np.argsort(d)[:K]; aa, p = aa[o], p[o]; mm = len(aa)
            if mm:
                yr = wrap(a_yaw[aa] - ego_yaw[i]); vv = a_v[aa]
                vx = c*vv[:, 0] + s_*vv[:, 1]; vy = -s_*vv[:, 0] + c*vv[:, 1]
                oh = np.eye(3, dtype=np.float32)[a_cls[aa]]
                OBJ[n_out, :mm] = np.concatenate([p, np.cos(yr)[:, None], np.sin(yr)[:, None], a_wl[aa][:, ::-1],
                                                  vx[:, None], vy[:, None], oh], 1)       # [x,y,cos,sin,len,wid,vx,vy,onehot3]
                MASK[n_out, :mm] = True
                fi = chain[aa]; v = fi >= 0; fj = np.maximum(fi, 0)
                OBJF[n_out, :mm, :, :2] = to_ego(a_xy[fj]); OBJF[n_out, :mm, :, 2] = wrap(a_yaw[fj] - ego_yaw[i])
                OBJV[n_out, :mm] = v
            SCN[n_out] = si; n_out += 1
    names = np.array([sc["name"] for sc in scenes]); split = make_split(names, NUSC_VERSION)
    out = dict(ego=EGO, objs=OBJ, mask=MASK, fut=FUTR, objf=OBJF, objv=OBJV, scene=SCN,
               split=split[SCN].astype(np.int8), scene_names=names)
    log(f"Built {n_out} samples from {len(scenes)} scenes in {time.time()-t:.0f}s"); return out

cache_f = CACHE / f"dataset_{NUSC_VERSION}.npz"
if cache_f.exists():
    DATA = dict(np.load(cache_f)); log(f"Loaded cached dataset {cache_f}")
else:
    DATA = build_dataset(find_meta_dir(NUSC_ROOT, NUSC_VERSION)); np.savez_compressed(cache_f, **DATA)

SPLITS = {}
for nm, sid in (("train", 0), ("val", 1), ("test", 2)):
    idx = np.where(DATA["split"] == sid)[0]
    SPLITS[nm] = {k: torch.from_numpy(DATA[k][idx]).to(DEVICE) for k in ("ego", "objs", "mask", "fut", "objf", "objv")}
stats = {nm: dict(samples=int(s["ego"].shape[0]), scenes=int(len(np.unique(DATA["scene"][DATA["split"] == sid]))),
                  mean_objects=float(s["mask"].float().sum(1).mean()), frac_no_objects=float((s["mask"].sum(1) == 0).float().mean()))
         for (nm, s), sid in zip(SPLITS.items(), (0, 1, 2))}
json.dump(stats, open(RESULTS/"dataset_stats.json", "w"), indent=2); log(f"Dataset stats: {stats}")
assert stats["train"]["samples"] > 0 and stats["test"]["samples"] > 0, "Empty split - check NUSC_ROOT/NUSC_VERSION"

# ======================== SHARED DEFINITIONS ==========================
NOISE_LEVELS = {"jitter":    [0.0, 0.25, 0.5, 1.0, 2.0],   # sigma (m) on x,y; 0.1*sigma rad on heading; 0.25*sigma m/s on velocity
                "dropout":   [0.0, 0.1, 0.2, 0.3, 0.5],    # probability that an object is missed
                "false_pos": [0, 1, 2, 4, 8]}              # number of hallucinated objects (up to free slots)
NOISE_LEVELS["combined"] = None                            # all three at the same level index
KINDS = ["jitter", "dropout", "false_pos", "combined"]
def level_values(kind, li):
    if kind == "combined": return NOISE_LEVELS["jitter"][li], NOISE_LEVELS["dropout"][li], NOISE_LEVELS["false_pos"][li]
    return (NOISE_LEVELS[kind][li] if kind == "jitter" else 0.0, NOISE_LEVELS[kind][li] if kind == "dropout" else 0.0,
            NOISE_LEVELS[kind][li] if kind == "false_pos" else 0)
def noise_args(kind, li, B):
    s, p, n = level_values(kind, li)
    return (torch.full((B,), float(s), device=DEVICE), torch.full((B,), float(p), device=DEVICE), torch.full((B,), int(n), device=DEVICE))
def train_noise_args(B):                                    # noise-aware training: random type/magnitude per sample
    on = lambda: (torch.rand(B, device=DEVICE) < 0.5).float()
    return (torch.rand(B, device=DEVICE)*2.0*on(), torch.rand(B, device=DEVICE)*0.5*on(),
            (torch.randint(0, 9, (B,), device=DEVICE).float()*on()).long())

def apply_noise(objs, mask, sigma, p_drop, n_fp, gen=None):
    """objs (B,K,11) raw features, mask (B,K) bool; sigma,p_drop,n_fp: (B,) per-sample magnitudes."""
    B, Kk, _ = objs.shape; dev = objs.device; objs = objs.clone(); mask = mask.clone()
    rnd = lambda *sh: torch.rand(*sh, device=dev, generator=gen)
    rndn = lambda *sh: torch.randn(*sh, device=dev, generator=gen)
    sg = sigma.view(B, 1)
    objs[..., 0] += rndn(B, Kk)*sg; objs[..., 1] += rndn(B, Kk)*sg                       # position jitter
    ang = rndn(B, Kk)*sg*0.1; c0, s0 = objs[..., 2].clone(), objs[..., 3].clone()          # heading jitter
    objs[..., 2] = c0*torch.cos(ang) - s0*torch.sin(ang); objs[..., 3] = s0*torch.cos(ang) + c0*torch.sin(ang)
    objs[..., 6] += rndn(B, Kk)*sg*0.25; objs[..., 7] += rndn(B, Kk)*sg*0.25               # velocity jitter
    mask &= rnd(B, Kk) >= p_drop.view(B, 1)                                                # missed detections
    free = ~mask; fake = free & (free.long().cumsum(1) <= n_fp.view(B, 1).long())          # false positives
    r = RANGE_M*torch.sqrt(rnd(B, Kk)); th = 2*math.pi*rnd(B, Kk); hd = 2*math.pi*rnd(B, Kk)
    u = rnd(B, Kk); cls = torch.where(u < 0.6, 0, torch.where(u < 0.9, 1, 2))
    ln = torch.tensor([4.5, 0.8, 1.8], device=dev)[cls]; wd = torch.tensor([1.9, 0.7, 0.7], device=dev)[cls]
    sp = rnd(B, Kk)*5.0
    ff = torch.stack([r*torch.cos(th), r*torch.sin(th), torch.cos(hd), torch.sin(hd), ln, wd,
                      sp*torch.cos(hd), sp*torch.sin(hd), (cls == 0).float(), (cls == 1).float(), (cls == 2).float()], -1)
    return torch.where(fake.unsqueeze(-1), ff, objs), mask | fake

# ------------------------------- models -------------------------------
ES = torch.tensor([10.0]*6 + [1.0]*6); OS = torch.tensor([50., 50., 1., 1., 10., 10., 10., 10., 1., 1., 1.])
class ConstVel(nn.Module):               # training-free reference: constant velocity from the last past step
    def forward(self, ego, objs, mask):
        v = -ego[:, 4:6]; k = torch.arange(1, FUT + 1, device=ego.device).float().view(1, FUT, 1)
        return v.unsqueeze(1)*k
class EgoMLP(nn.Module):                 # model A: ego history only
    def __init__(s, d=256):
        super().__init__(); s.register_buffer("es", ES.clone())
        s.net = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, FUT*2))
    def forward(s, ego, objs, mask): return s.net(ego/s.es).view(-1, FUT, 2)*10
class ObjTransformer(nn.Module):         # models B / C: ego token + object tokens
    def __init__(s, d=128, L=4, H=4, drop=0.1):
        super().__init__(); s.register_buffer("es", ES.clone()); s.register_buffer("os_", OS.clone())
        s.ego_emb = nn.Linear(12, d); s.obj_emb = nn.Sequential(nn.Linear(11, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, H, 4*d, drop, activation="gelu", batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, FUT*2))
    def forward(s, ego, objs, mask):
        B = ego.shape[0]
        x = torch.cat([s.ego_emb(ego/s.es).unsqueeze(1), s.obj_emb(objs/s.os_)], 1)
        kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=ego.device), ~mask], 1)
        return s.head(s.enc(x, src_key_padding_mask=kpm)[:, 0]).view(B, FUT, 2)*10
MODEL_SPECS = {
    "CV_baseline":    dict(build=ConstVel,       uses_objs=False, noisy_train=False, trainable=False),
    "A_ego_mlp":      dict(build=EgoMLP,         uses_objs=False, noisy_train=False, trainable=True),
    "B_obj_tf_clean": dict(build=ObjTransformer, uses_objs=True,  noisy_train=False, trainable=True),
    "C_obj_tf_noisy": dict(build=ObjTransformer, uses_objs=True,  noisy_train=True,  trainable=True),
}
def count_params(m): return sum(p.numel() for p in m.parameters())

# ------------------------------- metrics ------------------------------
def traj_metrics(pred, gt):
    e = torch.linalg.norm(pred - gt, dim=-1)                       # (B,6) error at 0.5,1.0,...,3.0 s
    l1, l2, l3 = e[:, 1], e[:, 3], e[:, 5]
    return {"L2_1s": l1, "L2_2s": l2, "L2_3s": l3, "L2_avg": (l1 + l2 + l3)/3,
            "L2_avg_cum": (e[:, :2].mean(1) + e[:, :4].mean(1) + e[:, :6].mean(1))/3,   # ST-P3 style
            "ADE": e.mean(1), "FDE": e[:, 5]}
EGO_L, EGO_W = 4.1, 1.85
def box_corners(cx, cy, yaw, l, w):
    c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
    dx = torch.stack([l/2, l/2, -l/2, -l/2], -1); dy = torch.stack([w/2, -w/2, -w/2, w/2], -1)
    return torch.stack([cx.unsqueeze(-1) + c*dx - s*dy, cy.unsqueeze(-1) + s*dx + c*dy], -1)   # (...,4,2)
def boxes_overlap(c1, c2):               # separating-axis test for oriented rectangles
    c1, c2 = torch.broadcast_tensors(c1, c2)
    ax = torch.stack([c1[..., 1, :] - c1[..., 0, :], c1[..., 3, :] - c1[..., 0, :],
                      c2[..., 1, :] - c2[..., 0, :], c2[..., 3, :] - c2[..., 0, :]], -2)         # (...,4,2)
    p1 = torch.einsum("...cd,...ad->...ac", c1, ax); p2 = torch.einsum("...cd,...ad->...ac", c2, ax)
    sep = (p1.max(-1).values < p2.min(-1).values) | (p2.max(-1).values < p1.min(-1).values)
    return ~sep.any(-1)
def collision_metrics(traj, objf, objv, objs, mask):
    """Predicted ego box vs GROUND-TRUTH future boxes of objects (never the noisy input). Rates in %, cumulative over time."""
    B = traj.shape[0]; prev = torch.cat([torch.zeros(B, 1, 2, device=traj.device), traj[:, :-1]], 1); d = traj - prev
    yaw = torch.atan2(d[..., 1], d[..., 0]); small = d.norm(dim=-1) < 0.05; last = torch.zeros(B, device=traj.device); ys = []
    for k in range(FUT):
        last = torch.where(small[:, k], last, yaw[:, k]); ys.append(last)
    ego_c = box_corners(traj[..., 0], traj[..., 1], torch.stack(ys, 1), torch.tensor(EGO_L, device=traj.device), torch.tensor(EGO_W, device=traj.device))  # (B,6,4,2)
    obj_c = box_corners(objf[..., 0], objf[..., 1], objf[..., 2], objs[..., 4:5].expand(-1, -1, FUT), objs[..., 5:6].expand(-1, -1, FUT))              # (B,K,6,4,2)
    hit = boxes_overlap(ego_c.unsqueeze(1), obj_c) & objv & mask.unsqueeze(-1)                 # (B,K,6)
    cum = torch.cummax(hit.any(1).long(), 1).values.float()*100                                # (B,6)
    c1, c2, c3 = cum[:, 1], cum[:, 3], cum[:, 5]
    return {"CR_1s": c1, "CR_2s": c2, "CR_3s": c3, "CR_avg": (c1 + c2 + c3)/3}

@torch.no_grad()
def evaluate(model, split, kind="clean", li=0, draw=0, bs=1024, collision=True):
    """Mean metrics over a split. Noise (if any) is seeded -> identical across models (paired comparison)."""
    model.eval(); N = split["ego"].shape[0]; acc = defaultdict(float)
    gen = torch.Generator(device=DEVICE); gen.manual_seed(10_000 + 100*(KINDS.index(kind) if kind != "clean" else 0) + 10*li + draw)
    for i in range(0, N, bs):
        ego, objs, mask, fut, objf, objv = (split[k][i:i+bs] for k in ("ego", "objs", "mask", "fut", "objf", "objv"))
        if kind == "clean": on, mn = objs, mask
        else:
            sg, p, n = noise_args(kind, li, ego.shape[0]); on, mn = apply_noise(objs, mask, sg, p, n, gen)
        pred = model(ego, on, mn); m = traj_metrics(pred, fut)
        if collision: m.update(collision_metrics(pred, objf, objv, objs, mask))
        for k, v in m.items(): acc[k] += v.sum().item()
    return {k: v/N for k, v in acc.items()}

log("Cell 1 finished.")

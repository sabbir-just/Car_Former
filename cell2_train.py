# =====================================================================
# CELL 2 — Training (A: ego-MLP, B: object-transformer clean, C: object-transformer noise-aware)
# Every run keeps last.pt (resume) and best.pt (best validation) + history.csv + DONE.json.
# If the 12 h limit is near, it stops cleanly. To resume: re-run with the previous
# output attached as an input and set RESUME_DIR in Cell 1 (completed runs are skipped).
# =====================================================================
TRAIN_MODELS = ["A_ego_mlp", "B_obj_tf_clean", "C_obj_tf_noisy"]

def atomic_save(obj, path):
    tmp = str(path) + ".tmp"; torch.save(obj, tmp); os.replace(tmp, path)

def run_one(name, seed):
    spec = MODEL_SPECS[name]; rd = RUNS/f"{name}_s{seed}"; rd.mkdir(parents=True, exist_ok=True)
    if (rd/"DONE.json").exists():
        log(f"[{name} s{seed}] already finished - skipping"); return "done"
    set_seed(seed)
    model = spec["build"]().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    tr = SPLITS["train"]; N = tr["ego"].shape[0]; spe = math.ceil(N/BATCH_SIZE)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS*spe, pct_start=0.1)
    hist, best, best_ep, start, train_time = [], float("inf"), -1, 0, 0.0
    if (rd/"last.pt").exists():
        ck = torch.load(rd/"last.pt", map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        hist, best, best_ep, start, train_time = ck["hist"], ck["best"], ck["best_ep"], ck["epoch"] + 1, ck["train_time"]
        log(f"[{name} s{seed}] RESUMED from epoch {start}/{EPOCHS} (best val_sel={best:.4f} @ {best_ep})")
    else:
        log(f"[{name} s{seed}] start | params={count_params(model):,} | train N={N}")
    for ep in range(start, EPOCHS):
        if time_left_h() < 0.05:
            log(f"[{name} s{seed}] TIME BUDGET REACHED at epoch {ep} - checkpoint kept, stopping."); return "paused"
        t_ep = time.time(); set_seed(seed*10007 + ep)           # per-epoch seeding -> resume == uninterrupted
        model.train(); perm = torch.randperm(N, device=DEVICE); tot, cnt = 0.0, 0
        for i in range(0, N, BATCH_SIZE):
            b = perm[i:i+BATCH_SIZE]
            ego, objs, mask, fut = tr["ego"][b], tr["objs"][b], tr["mask"][b], tr["fut"][b]
            if spec["noisy_train"]:
                sg, p, n = train_noise_args(len(b)); objs, mask = apply_noise(objs, mask, sg, p, n)
            loss = F.smooth_l1_loss(model(ego, objs, mask)/10, fut/10, beta=0.05)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item()*len(b); cnt += len(b)
        v_clean = evaluate(model, SPLITS["val"], "clean", collision=False)["L2_avg"]
        v_noisy = evaluate(model, SPLITS["val"], "combined", 2, collision=False)["L2_avg"]   # fixed mid-level noise
        v_sel = 0.5*(v_clean + v_noisy)                                                      # same selection rule for all models
        dt = time.time() - t_ep; train_time += dt
        hist.append(dict(epoch=ep, train_loss=tot/cnt, val_L2_clean=v_clean, val_L2_noisy=v_noisy, val_sel=v_sel,
                         lr=sched.get_last_lr()[0], epoch_time_s=dt))
        pd.DataFrame(hist).to_csv(rd/"history.csv", index=False)
        if v_sel < best:
            best, best_ep = v_sel, ep
            atomic_save(dict(model=model.state_dict(), epoch=ep, val_sel=v_sel, name=name, seed=seed), rd/"best.pt")
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), hist=hist, best=best,
                         best_ep=best_ep, epoch=ep, train_time=train_time), rd/"last.pt")
        log(f"[{name} s{seed}] ep {ep+1:3d}/{EPOCHS} loss={tot/cnt:.4f} val_clean={v_clean:.3f} val_noisy={v_noisy:.3f} "
            f"best={best:.3f}@{best_ep+1} ({dt:.1f}s) left={time_left_h():.2f}h")
    json.dump(dict(name=name, seed=seed, epochs=EPOCHS, best_epoch=best_ep, best_val_sel=best,
                   params=count_params(model), train_time_s=train_time), open(rd/"DONE.json", "w"), indent=2)
    log(f"[{name} s{seed}] DONE best_val_sel={best:.4f} @ epoch {best_ep+1}"); return "done"

status, stop = {}, False
for seed in SEEDS:
    for name in TRAIN_MODELS:
        status[f"{name}_s{seed}"] = run_one(name, seed)
        if status[f"{name}_s{seed}"] == "paused": stop = True; break
    if stop: break
json.dump(status, open(RESULTS/"train_status.json", "w"), indent=2)
n_done = sum(v == "done" for v in status.values())
log(f"Training summary: {n_done}/{len(SEEDS)*len(TRAIN_MODELS)} runs finished. "
    + ("PAUSED by time budget: save this notebook version, then re-run with RESUME_DIR set." if stop else "All runs complete."))

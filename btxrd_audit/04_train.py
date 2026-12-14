"""Train one model and save its predictions, with and without Monte Carlo dropout.

    python 04_train.py --task tumor --regime c1 --fold 0 --arch resnet18

task    tumor = tumor vs normal (all images) | malig = malignant vs benign (tumor images only)
regime  random  = image-level folds on all sources (the usual, leaky way)
        grouped = pseudo-patient folds on all sources
        c1      = train on center 1 only; test on the held-out center 1 fold (in-source)
                  and on ALL of centers 2 and 3 (out-of-source)
"""
import argparse
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
import config as C
from common import build_model, device, entropy, load_splits, make_dataset, mc_summary, predict, start_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["tumor", "malig"], required=True)
    ap.add_argument("--regime", choices=["random", "grouped", "c1"], required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "densenet121"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--mc", type=int, default=30, help="number of Monte Carlo dropout passes")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--save_model", action="store_true", help="keep the weights (needed for 07_gradcam.py)")
    args = ap.parse_args()

    tag = f"{args.task}_{args.regime}_{args.arch}_s{args.seed}_f{args.fold}"
    out_dir = C.OUT / "preds"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{tag}.csv"
    if out_file.exists():
        print("Already done:", out_file)
        return

    start_log(f"train_{tag}")
    torch.manual_seed(args.seed + args.fold)
    np.random.seed(args.seed + args.fold)
    df = load_splits()
    if args.task == "malig":
        df = df[df.tumor == 1].reset_index(drop=True)
        df["y"] = df.malignant
    else:
        df["y"] = df.tumor
    fcol = {"random": "random_fold", "grouped": "grouped_fold", "c1": "c1_fold"}[args.regime]
    f = df[fcol].values
    k, kv = args.fold, (args.fold + 1) % C.N_FOLDS
    test = df[(f == k) | (f == -1)].reset_index(drop=True)      # -1 rows exist only in the c1 regime
    val = df[f == kv].reset_index(drop=True)
    train = df[(f != k) & (f != kv) & (f != -1)].reset_index(drop=True)
    test["role"] = np.where(test[fcol] == -1, "out_of_source", "in_source")
    print(f"{tag}: train {len(train)}  val {len(val)}  test {len(test)} "
          f"({(test.role == 'out_of_source').sum()} out-of-source)")

    dev = device()
    print("Device:", dev, "|", torch.cuda.get_device_name(0) if dev.type == "cuda" else "no CUDA GPU in use")
    pin = dev.type == "cuda"
    mk = lambda d, tr: torch.utils.data.DataLoader(
        make_dataset(d, d.y.values, tr), batch_size=args.batch, shuffle=tr, drop_last=tr,
        num_workers=args.workers, pin_memory=pin, persistent_workers=args.workers > 0)
    dl_train, dl_val, dl_test = mk(train, True), mk(val, False), mk(test, False)

    model = build_model(args.arch).to(dev)
    counts = np.bincount(train.y.values, minlength=2).astype(np.float32)
    weight = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * max(1, len(dl_train)))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc, best_state, t0 = -1.0, None, time.time()
    for ep in range(args.epochs):
        model.train()
        total = 0.0
        for x, y, _ in dl_train:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        pv = predict(model, dl_val, dev)[:, 1]
        auc = roc_auc_score(val.y, pv) if val.y.nunique() == 2 else float("nan")
        if auc > best_auc or best_state is None:
            best_auc = auc
            best_state = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}
        print(f"  epoch {ep + 1:2d}  loss {total / max(1, len(dl_train)):.4f}  val AUC {auc:.4f}  "
              f"({time.time() - t0:.0f}s)")
    model.load_state_dict(best_state)
    if args.save_model:
        (C.OUT / "models").mkdir(exist_ok=True)
        torch.save(best_state, C.OUT / "models" / f"{tag}.pt")

    p_det = predict(model, dl_test, dev)
    mc = predict(model, dl_test, dev, mc_passes=args.mc)
    p_mc, total_unc, model_unc = mc_summary(mc)
    res = test[["image_id", "center", "cls3", "y", "role", "group_coarse"]].copy()
    res["p_det"] = p_det[:, 1]
    res["unc_det"] = entropy(p_det)                 # baseline: uncertainty from one ordinary pass
    res["p_mc"] = p_mc[:, 1]
    res["unc_mc"] = total_unc                       # Monte Carlo dropout, total uncertainty
    res["mi_mc"] = model_unc                        # Monte Carlo dropout, model uncertainty
    res["p_mc_std"] = mc[:, :, 1].std(0)
    for col, val_ in dict(task=args.task, regime=args.regime, arch=args.arch, seed=args.seed,
                          fold=k, val_auc=best_auc).items():
        res[col] = val_
    res.to_csv(out_file, index=False)
    for role, g in res.groupby("role"):
        if g.y.nunique() == 2:
            print(f"  test AUC {role:14s} {roc_auc_score(g.y, g.p_det):.4f}  (n={len(g)})")
    print("Wrote", out_file)


if __name__ == "__main__":
    main()

"""Train the PSL sign classifier.

Two modes:

``--mode calib``  Honest evaluation + unknown-sign threshold calibration.
    * 10% of words are held out entirely and play the role of "signs the
      model has never seen" (open-set test).
    * For the remaining words, the LAST repetition in each dictionary video
      is held out as validation (the model never trains on it).
    Writes ``models/calibration.json`` with the measured accuracy and the
    rejection thresholds.

``--mode final``  Train on every segment of every word, store the
    calibrated thresholds in the checkpoint used by the app.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from psl_agent import config  # noqa: E402
from psl_agent.augment import augment, temporal_sample  # noqa: E402
from psl_agent.features import FEATURE_SIZE, compute_features  # noqa: E402
from psl_agent.model import SignTransformer  # noqa: E402

CALIBRATION_FILE = config.MODELS_DIR / "calibration.json"
STATUS_FILE = config.MODELS_DIR / "training_status.json"


def write_status(**info) -> None:
    """Progress file read by the app's "Model & data" tab (written atomically)."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({**info, "updated": time.time()}, indent=1), encoding="utf-8")
    tmp.replace(STATUS_FILE)


def load_data():
    data = np.load(config.SEGMENTS_FILE)
    labels = json.loads(config.LABELS_FILE.read_text(encoding="utf-8"))
    return data["points"], data["mask"].astype(np.float32), labels


def split(labels, mode: str, seed: int):
    segs = labels["segments"]
    n_classes = len(labels["classes"])
    rng = random.Random(seed)
    if mode == "final":
        return list(range(len(segs))), [], [], list(range(n_classes))
    classes = list(range(n_classes))
    rng.shuffle(classes)
    unknown = set(classes[: max(1, n_classes // 10)])
    known = sorted(set(range(n_classes)) - unknown)
    train, val, unk = [], [], []
    for i, s in enumerate(segs):
        if s["class"] in unknown:
            unk.append(i)
        elif s["n_reps"] >= 2 and s["rep"] == s["n_reps"] - 1:
            val.append(i)
        else:
            train.append(i)
    return train, val, unk, known


@torch.no_grad()
def predict(model, pts, mask, idx, device, batch=512):
    """Return (cosine matrix) for segments ``idx`` without augmentation."""
    model.eval()
    out = []
    for k in range(0, len(idx), batch):
        sel = idx[k : k + batch]
        p = torch.from_numpy(pts[sel]).to(device)
        m = torch.from_numpy(mask[sel]).to(device)
        p, m = temporal_sample(p, m, config.MODEL_LEN, train=False)
        out.append(model.cosine(compute_features(p, m)).float().cpu())
    return torch.cat(out) if out else torch.zeros(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["calib", "final"], default="calib")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--views-per-class", type=int, default=24, help="augmented samples per class per epoch")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pts, mask, labels = load_data()
    classes = labels["classes"]
    seg_class = np.array([s["class"] for s in labels["segments"]])
    train_idx, val_idx, unk_idx, known = split(labels, args.mode, args.seed)

    # Model trains only over the classes it is allowed to know.
    known_to_local = {c: i for i, c in enumerate(known)}
    by_class = {}
    for i in train_idx:
        by_class.setdefault(known_to_local[seg_class[i]], []).append(i)
    n_local = len(known)
    print(f"device={device} classes={n_local} train_segments={len(train_idx)} "
          f"val_segments={len(val_idx)} unknown_segments={len(unk_idx)}")

    pts_gpu = torch.from_numpy(pts).to(device)
    mask_gpu = torch.from_numpy(mask).to(device)
    model = SignTransformer(FEATURE_SIZE, n_local, config.MODEL_LEN).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps_per_epoch = max(1, math.ceil(n_local * args.views_per_class / args.batch))
    total = steps_per_epoch * args.epochs
    warm = steps_per_epoch * 3
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))
    )
    local_ids = np.array(sorted(by_class))
    pools = [np.array(by_class[c]) for c in local_ids]

    val_local = torch.tensor([known_to_local[seg_class[i]] for i in val_idx])
    t0 = time.time()
    step = 0
    status = {"mode": args.mode, "state": "training", "epochs": args.epochs, "epoch": 0,
              "classes": n_local, "train_segments": len(train_idx), "started": t0, "history": []}
    write_status(**status)
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for _ in range(steps_per_epoch):
            # Class-balanced sampling: pick a class, then one of its segments.
            ci = np.random.randint(0, len(local_ids), size=args.batch)
            seg = np.array([pools[c][np.random.randint(len(pools[c]))] for c in ci])
            y = torch.from_numpy(local_ids[ci]).to(device)
            sel = torch.from_numpy(seg).to(device)
            p, m = augment(pts_gpu[sel], mask_gpu[sel], config.MODEL_LEN)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(compute_features(p, m), y, margin=args.margin)
            loss = F.cross_entropy(logits.float(), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            loss_sum += loss.item()
        msg = f"epoch {epoch:3d} loss {loss_sum / steps_per_epoch:.3f}"
        if val_idx and (epoch % 10 == 0 or epoch == args.epochs):
            cos = predict(model, pts, mask, val_idx, device)
            top = cos.topk(5, dim=1).indices
            acc1 = (top[:, 0] == val_local).float().mean().item()
            acc5 = (top == val_local[:, None]).any(1).float().mean().item()
            msg += f" | val top1 {acc1:.3f} top5 {acc5:.3f}"
        print(msg + f" | {time.time() - t0:.0f}s", flush=True)
        entry = {"epoch": epoch, "loss": round(loss_sum / steps_per_epoch, 4)}
        if val_idx and (epoch % 10 == 0 or epoch == args.epochs):
            entry.update(val_top1=round(acc1, 4), val_top5=round(acc5, 4))
        status["history"].append(entry)
        status["epoch"] = epoch
        write_status(**status)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "calib":
        val_cats = [classes[seg_class[i]]["category"] for i in val_idx]
        status["state"] = "calibrating"
        write_status(**status)
        calibrate(model, pts, mask, val_idx, unk_idx, val_local, device, val_cats)
    else:
        calib = json.loads(CALIBRATION_FILE.read_text()) if CALIBRATION_FILE.exists() else {}
        tmp = config.CHECKPOINT.with_suffix(".tmp")
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_config": model.config,
                "classes": [classes[c] for c in known],
                "thresholds": calib.get("thresholds", {"prob": 0.5, "cosine": 0.5}),
                "calibration": calib,
            },
            tmp,
        )
        tmp.replace(config.CHECKPOINT)  # atomic: the running app never loads a half-written file
        print(f"saved {config.CHECKPOINT}")


def calibrate(model, pts, mask, val_idx, unk_idx, val_local, device, val_cats=None) -> None:
    """Pick rejection thresholds from held-out known vs. never-seen signs."""
    cos_k = predict(model, pts, mask, val_idx, device)
    cos_u = predict(model, pts, mask, unk_idx, device)
    s = model.scale
    prob_k = F.softmax(cos_k * s, 1)
    prob_u = F.softmax(cos_u * s, 1)
    pk, pred_k = prob_k.max(1)
    pu = prob_u.max(1).values
    ck = cos_k.max(1).values
    cu = cos_u.max(1).values
    correct = pred_k == val_local

    results = []
    for tp in np.linspace(0.1, 0.9, 17):
        for tc in np.linspace(0.3, 0.8, 11):
            acc_k = (pk >= tp) & (ck >= tc)
            acc_u = (pu >= tp) & (cu >= tc)
            accepted = acc_k.float().mean().item()
            precision = (correct & acc_k).float().sum().item() / max(1, acc_k.sum().item())
            far = acc_u.float().mean().item()
            results.append((tp, tc, accepted, precision, far))
    # Choose: unknown signs accepted <= 10%, then keep as many correct known as possible.
    ok = [r for r in results if r[4] <= 0.10] or sorted(results, key=lambda r: r[4])[:1]
    tp, tc, accepted, precision, far = max(ok, key=lambda r: (r[2] * r[3], r[3]))
    top5 = (cos_k.topk(5, 1).indices == val_local[:, None]).any(1).float().mean().item()

    # Robustness probes (still the same signer, so only a rough proxy for new people):
    # mirrored = left-handed signer; perturbed = random speed/framing/hand-shape/noise changes.
    @torch.no_grad()
    def acc_under(mirror_p: float, perturb: bool) -> float:
        model.eval()
        hits = 0
        for k in range(0, len(val_idx), 512):
            sel = val_idx[k : k + 512]
            p = torch.from_numpy(pts[sel]).to(device)
            m = torch.from_numpy(mask[sel]).to(device)
            if perturb:
                p, m = augment(p, m, config.MODEL_LEN, mirror_p=mirror_p)
            else:
                from psl_agent.augment import MIRROR_INDEX
                p, m = temporal_sample(p, m, config.MODEL_LEN, train=False)
                p = p[:, :, MIRROR_INDEX.to(device)].clone()
                p[..., 0] = -p[..., 0]
                m = m[:, :, [0, 1, 3, 2]]
            pred = model.cosine(compute_features(p, m)).argmax(1).cpu()
            hits += (pred == val_local[k : k + 512]).sum().item()
        return hits / max(1, len(val_idx))

    torch.manual_seed(123)
    mirrored = acc_under(1.0, perturb=False)
    perturbed = float(np.mean([acc_under(0.0, perturb=True) for _ in range(3)]))
    report = {
        "evaluation": "same signer, held-out repetition of each word (dictionary videos); "
                      "unknown = 10% of words never trained on",
        "val_segments": len(val_idx),
        "unknown_segments": len(unk_idx),
        "top1_accuracy_no_rejection": correct.float().mean().item(),
        "top5_accuracy_no_rejection": top5,
        "thresholds": {"prob": float(tp), "cosine": float(tc)},
        "known_accepted_rate": accepted,
        "accuracy_of_accepted": precision,
        "unknown_false_accept_rate": far,
        "top1_mirrored_left_handed": mirrored,
        "top1_randomly_perturbed": perturbed,
    }
    if val_cats:
        cats = np.array(val_cats)
        report["top1_by_category"] = {
            c: float(correct[torch.from_numpy(cats == c)].float().mean()) for c in sorted(set(val_cats))
        }
    CALIBRATION_FILE.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
    if STATUS_FILE.exists():
        st = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        write_status(**{**st, "state": "done", "finished": time.time()})

"""Two-stage transfer learning, evaluation and reporting.

    python -m imgcls.train --data-dir data/eurosat --arch resnet18

Stage 1  freeze the pretrained backbone and train only the new head
         (fast, and doesn't wreck pretrained features with large early gradients)
Stage 2  unfreeze everything and fine-tune with a 10x lower learning rate,
         cosine decay and label smoothing; keep the best epoch on validation.
Finally  evaluate the best checkpoint once on the untouched test split.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from imgcls.data import make_loaders  # noqa: E402
from imgcls.model import (build_model, head_module, load_checkpoint, pick_device,  # noqa: E402
                          save_checkpoint, set_backbone_trainable)

ROOT = Path(__file__).resolve().parents[2]


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None):
    train = optimizer is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if scheduler:
                    scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


def make_scheduler(optimizer, max_lr: float, total_steps: int):
    """Warm-up then cosine decay (one-cycle), stepped per batch.

    Very short runs (quick experiments) have too few steps for a warm-up phase,
    so they fall back to a constant learning rate.
    """
    if total_steps < 20:
        return None
    return torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lr, total_steps=total_steps,
                                               pct_start=0.2, anneal_strategy="cos")


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def classification_report(y, p, classes):
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, q in zip(y, p):
        cm[t, q] += 1
    per_class = {}
    for i, c in enumerate(classes):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i].sum() if cm[i].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                        "support": int(cm[i].sum())}
    macro_f1 = float(np.mean([v["f1"] for v in per_class.values()]))
    return cm, per_class, macro_f1


def plot_history(history, out):
    epochs = range(1, len(history) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for key, ax in (("loss", a1), ("acc", a2)):
        ax.plot(epochs, [h[f"train_{key}"] for h in history], "o-", label="train")
        ax.plot(epochs, [h[f"val_{key}"] for h in history], "o-", label="validation")
        ax.set(xlabel="epoch", title=key)
        ax.legend(frameon=False)
    stage2 = next((i for i, h in enumerate(history) if h["stage"] == 2), None)
    if stage2 is not None:
        for ax in (a1, a2):
            ax.axvline(stage2 + 0.5, color="grey", ls="--", lw=0.8)
            ax.text(stage2 + 0.6, ax.get_ylim()[1], " fine-tune", va="top", fontsize=8, color="grey")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_confusion(cm, classes, out):
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(1 + 0.7 * len(classes), 0.6 + 0.6 * len(classes)))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set(xlabel="predicted", ylabel="true", title="Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "eurosat"))
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50", "efficientnet_b0",
                                                           "mobilenet_v3_large"])
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--head-epochs", type=int, default=2)
    ap.add_argument("--finetune-epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3, help="head learning rate; fine-tuning uses lr/10")
    ap.add_argument("--patience", type=int, default=3, help="early stopping on validation accuracy")
    ap.add_argument("--vertical-flip", action="store_true", help="augment with vertical flips (top-down images)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-per-class", type=int, default=None, help="quick runs: cap images per class")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default=str(ROOT))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    ckpt_path = out_dir / "models" / "model.pt"
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)

    loaders, classes = make_loaders(args.data_dir, args.img_size, args.batch_size, args.workers,
                                    args.vertical_flip, args.limit_per_class)
    print(f"device={device} arch={args.arch} classes={len(classes)} "
          f"train={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)} test={len(loaders['test'].dataset)}")

    model = build_model(args.arch, len(classes), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    meta = {"arch": args.arch, "classes": classes, "img_size": args.img_size,
            "dataset": Path(args.data_dir).name}

    history, best_acc, stale, t0 = [], -1.0, 0, time.time()
    stages = [(1, args.head_epochs, args.lr), (2, args.finetune_epochs, args.lr / 10)]
    for stage, epochs, lr in stages:
        if epochs == 0:
            continue
        set_backbone_trainable(model, args.arch, trainable=(stage == 2))
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        scheduler = make_scheduler(optimizer, lr, epochs * len(loaders["train"]))
        n_trainable = sum(p.numel() for p in params)
        print(f"-- stage {stage}: {'head only' if stage == 1 else 'full fine-tune'}, "
              f"{n_trainable:,} trainable params, lr={lr:g}")
        stale = 0
        for epoch in range(1, epochs + 1):
            e0 = time.time()
            tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer, scheduler)
            va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device)
            history.append({"stage": stage, "epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                            "val_loss": va_loss, "val_acc": va_acc})
            improved = va_acc > best_acc
            if improved:
                best_acc, stale = va_acc, 0
                save_checkpoint(ckpt_path, model, meta | {"val_acc": va_acc})
            else:
                stale += 1
            print(f"   epoch {epoch}/{epochs}  train {tr_acc:.3f} (loss {tr_loss:.3f})  "
                  f"val {va_acc:.3f} (loss {va_loss:.3f})  {time.time() - e0:.0f}s{'  *best' if improved else ''}")
            if stale >= args.patience:
                print("   early stopping")
                break

    # final evaluation of the best checkpoint on the test split
    model, meta = load_checkpoint(ckpt_path, device)
    y, p = predict_all(model, loaders["test"], device)
    cm, per_class, macro_f1 = classification_report(y, p, classes)
    test_acc = float((y == p).mean())
    plot_history(history, reports / "training_curves.png")
    plot_confusion(cm, classes, reports / "confusion_matrix.png")

    metrics = {"arch": args.arch, "dataset": meta["dataset"], "device": str(device),
               "img_size": args.img_size, "best_val_acc": round(best_acc, 4),
               "test_acc": round(test_acc, 4), "test_macro_f1": round(macro_f1, 4),
               "train_minutes": round((time.time() - t0) / 60, 1),
               "trainable_params_head": sum(q.numel() for q in head_module(model, args.arch).parameters()),
               "total_params": sum(q.numel() for q in model.parameters()),
               "per_class": per_class, "history": history}
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2))
    meta |= {"test_acc": test_acc, "test_macro_f1": macro_f1}
    save_checkpoint(ckpt_path, model, meta)
    print(f"test accuracy {test_acc:.4f}, macro-F1 {macro_f1:.4f}; checkpoint -> {ckpt_path}")
    return metrics


if __name__ == "__main__":
    main()

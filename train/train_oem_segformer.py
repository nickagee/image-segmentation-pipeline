"""Fine-tune a SegFormer on OpenEarthMap (8 land-cover classes + background).

Saves a standard HuggingFace checkpoint (model + image processor) that loads
directly in ../backends.py:
    python ../cli.py IMG --weights <out-dir> --scheme oem --max-dim 2048 --pretty

Example (T4):
    python train_oem_segformer.py --data-root ~/data/openearthmap \
        --model nvidia/mit-b2 --out ../weights/oem_segformer_b2 \
        --epochs 50 --batch 8 --img-size 512 --device cuda --amp

Smoke test (no real data needed is handled by dry_run_train.py; here --limit/--max-steps
cap a real run):
    python train_oem_segformer.py --data-root DIR --limit 8 --max-steps 2 --device cpu
"""

__version__ = "1"
__build__ = "1"

import argparse
import math
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oem_dataset import OEMDataset, find_pairs, OEM_ID2LABEL, NUM_CLASSES


def pick_device(d):
    if d and d != "auto":
        return d
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_model_and_processor(model_id, img_size):
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    id2label = {str(k): v for k, v in OEM_ID2LABEL.items()}
    label2id = {v: k for k, v in id2label.items()}
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_id,
        num_labels=NUM_CLASSES,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    model.config.semantic_loss_ignore_index = 0  # ignore background in the loss
    processor = SegformerImageProcessor(
        do_resize=True,
        size={"height": img_size, "width": img_size},
        do_rescale=True,
        do_normalize=True,
        do_reduce_labels=False,
    )
    return model, processor


def confusion(preds, gts, n):
    k = (gts >= 0) & (gts < n)
    return np.bincount(n * gts[k].astype(int) + preds[k], minlength=n * n).reshape(n, n)


def miou_from_conf(conf, ignore=(0,)):
    ious = []
    for c in range(conf.shape[0]):
        if c in ignore:
            continue
        tp = conf[c, c]
        denom = conf[c, :].sum() + conf[:, c].sum() - tp
        if denom > 0:
            ious.append(tp / denom)
    return float(np.mean(ious)) if ious else 0.0


@torch.no_grad()
def evaluate(model, loader, device, n):
    model.eval()
    conf = np.zeros((n, n), dtype=np.int64)
    for batch in loader:
        pv = batch["pixel_values"].to(device)
        labels = batch["labels"].numpy()
        logits = model(pixel_values=pv).logits
        logits = torch.nn.functional.interpolate(
            logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
        )
        preds = logits.argmax(1).cpu().numpy()
        conf += confusion(preds.reshape(-1), labels.reshape(-1), n)
    return miou_from_conf(conf)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fine-tune SegFormer on OpenEarthMap")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--train-list", default=None)
    ap.add_argument("--val-list", default=None)
    ap.add_argument("--model", default="nvidia/mit-b2")
    ap.add_argument("--out", default="../weights/oem_segformer_b2")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="mixed precision (cuda only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="cap #pairs (smoke)")
    ap.add_argument("--max-steps", type=int, default=0, help="cap steps/epoch (smoke)")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    print(f"device={device}  model={args.model}")

    model, processor = build_model_and_processor(args.model, args.img_size)
    model.to(device)

    if args.train_list:
        train_pairs = find_pairs(args.data_root, args.train_list)
        val_pairs = find_pairs(args.data_root, args.val_list) if args.val_list else []
    else:
        pairs = find_pairs(args.data_root)
        if not pairs:
            print(f"No (image,label) pairs found under {args.data_root}", file=sys.stderr)
            return 2
        rng = np.random.default_rng(args.seed)
        rng.shuffle(pairs)
        if args.limit:
            pairs = pairs[: args.limit]
        n_val = max(1, int(len(pairs) * args.val_frac)) if len(pairs) > 1 else 0
        val_pairs, train_pairs = pairs[:n_val], pairs[n_val:]
    print(f"train={len(train_pairs)}  val={len(val_pairs)}")

    train_ds = OEMDataset(train_pairs, processor, augment=True)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=args.num_workers,
        pin_memory=(device == "cuda"), drop_last=False,
    )
    val_loader = None
    if val_pairs:
        val_loader = DataLoader(
            OEMDataset(val_pairs, processor), batch_size=args.batch,
            shuffle=False, num_workers=args.num_workers, pin_memory=(device == "cuda"),
        )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = len(train_loader) if not args.max_steps else min(args.max_steps, len(train_loader))
    total_steps = max(1, steps_per_epoch * args.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (1 - s / total_steps) ** 0.9
    )
    use_amp = args.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best = -1.0
    os.makedirs(os.path.expanduser(args.out), exist_ok=True)
    gstep = 0
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for i, batch in enumerate(train_loader):
            if args.max_steps and i >= args.max_steps:
                break
            pv = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                out = model(pixel_values=pv, labels=labels)
                loss = out.loss
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            sched.step()
            running += float(loss.item())
            gstep += 1
            if gstep % 20 == 0:
                print(f"  epoch {epoch} step {i}/{steps_per_epoch} loss {loss.item():.4f}")
        avg = running / max(1, min(steps_per_epoch, i + 1))
        msg = f"epoch {epoch}: train_loss {avg:.4f}"
        if val_loader:
            miou = evaluate(model, val_loader, device, NUM_CLASSES)
            msg += f"  val_mIoU {miou:.4f}"
            if miou >= best:
                best = miou
                model.save_pretrained(os.path.expanduser(args.out))
                processor.save_pretrained(os.path.expanduser(args.out))
                msg += "  [saved best]"
        else:
            model.save_pretrained(os.path.expanduser(args.out))
            processor.save_pretrained(os.path.expanduser(args.out))
        print(msg)

    # always leave a final checkpoint on disk
    if best < 0:
        model.save_pretrained(os.path.expanduser(args.out))
        processor.save_pretrained(os.path.expanduser(args.out))
    print(f"done. checkpoint -> {args.out}  (best val_mIoU {best:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from efficientnet_heatmap_model import (
    EfficientNetB0HeatmapRegressor,
    gaussian_heatmaps_from_points,
    pixel_rmse,
)
from speedplus_heatmap_dataset import (
    SpeedPlusKeypointDataset,
    build_train_transforms,
    build_val_transforms,
    limit_dataset,
)


def parse_args():
    parser = argparse.ArgumentParser("Train EfficientNet-B0 heatmap keypoint regressor")
    parser.add_argument("--data-root", default="/home/roman/VIT/deit_speed_plus/data/synthetic/synthetic")
    parser.add_argument("--output-dir", default="outputs/efficientnet_b0_heatmap")
    parser.add_argument("--image-size", default=224, type=int)
    parser.add_argument("--heatmap-size", default=56, type=int)
    parser.add_argument("--heatmap-sigma", default=1.75, type=float)
    parser.add_argument("--num-keypoints", default=11, type=int)
    parser.add_argument("--coord-loss-weight", default=1.0, type=float)
    parser.add_argument("--softmax-temperature", default=0.1, type=float)
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--min-lr", default=0.0, type=float)
    parser.add_argument("--weight-decay", default=0.05, type=float)
    parser.add_argument("--scheduler", default="cosine", choices=["cosine", "none"])
    parser.add_argument("--crop-mode", default="none", choices=["none", "bbox"])
    parser.add_argument("--train-limit", default=0, type=int)
    parser.add_argument("--val-limit", default=0, type=int)
    parser.add_argument("--resume", default="")
    parser.add_argument("--no-imagenet-pretrained", action="store_true")
    parser.add_argument("--no-overwrite", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", default=0, type=int)
    return parser.parse_args()


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_val_loss, args):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "args": vars(args),
        },
        path,
    )


def run_epoch(model, loader, criterion, device, epoch, phase, heatmap_size, sigma, optimizer=None, scaler=None, coord_loss_weight=1.0):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_heatmap_loss = 0.0
    total_coord_loss = 0.0
    total_rmse = 0.0
    total_original_rmse = 0.0
    total_samples = 0

    progress = tqdm(loader, desc=f"epoch {epoch:03d} {phase}", leave=False, dynamic_ncols=True)
    for batch in progress:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["keypoints"].to(device, non_blocking=True).reshape(images.shape[0], -1, 2)
        sizes = batch["size"].to(device, non_blocking=True)
        metric_sizes = batch["coordinate_scale"].to(device, non_blocking=True)
        target_heatmaps = gaussian_heatmaps_from_points(targets, heatmap_size, sigma)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits, pred_coords = model(images)
                heatmap_loss = criterion(logits, target_heatmaps)
                if coord_loss_weight > 0.0:
                    coord_loss = F.smooth_l1_loss(pred_coords, targets, beta=0.01)
                    loss = heatmap_loss + coord_loss_weight * coord_loss
                else:
                    coord_loss = torch.zeros((), device=device, dtype=heatmap_loss.dtype)
                    loss = heatmap_loss

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        batch_size = images.shape[0]
        rmse = pixel_rmse(pred_coords.detach(), targets.detach(), sizes)
        original_rmse = pixel_rmse(pred_coords.detach(), targets.detach(), metric_sizes)
        total_loss += loss.item() * batch_size
        total_heatmap_loss += heatmap_loss.item() * batch_size
        total_coord_loss += coord_loss.item() * batch_size
        total_rmse += rmse * batch_size
        total_original_rmse += original_rmse * batch_size
        total_samples += batch_size

        postfix = {"loss": f"{total_loss / total_samples:.5f}", "rmse": f"{total_rmse / total_samples:.2f}px"}
        if not is_train:
            postfix["orig_rmse"] = f"{total_original_rmse / total_samples:.2f}px"
        progress.set_postfix(**postfix)

    stats = {
        "loss": total_loss / total_samples,
        "heatmap_loss": total_heatmap_loss / total_samples,
        "coord_loss": total_coord_loss / total_samples,
        "rmse": total_rmse / total_samples,
    }
    if not is_train:
        stats["original_rmse"] = total_original_rmse / total_samples
    return stats


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    if args.no_overwrite and not args.resume and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    train_set = SpeedPlusKeypointDataset(
        args.data_root,
        "train",
        build_train_transforms(args.image_size),
        args.image_size,
        crop_mode=args.crop_mode,
        num_keypoints=args.num_keypoints,
    )
    val_set = SpeedPlusKeypointDataset(
        args.data_root,
        "val",
        build_val_transforms(args.image_size),
        args.image_size,
        crop_mode=args.crop_mode,
        num_keypoints=args.num_keypoints,
    )
    train_set = limit_dataset(train_set, args.train_limit, args.seed)
    val_set = limit_dataset(val_set, args.val_limit, args.seed + 1)
    print(f"train samples: {len(train_set)}")
    print(f"val samples: {len(val_set)}")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    model = EfficientNetB0HeatmapRegressor(
        num_keypoints=args.num_keypoints,
        heatmap_size=args.heatmap_size,
        pretrained=not args.no_imagenet_pretrained,
        softmax_temperature=args.softmax_temperature,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    start_epoch = 0
    best_val_loss = math.inf
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        if scheduler is not None and resume.get("scheduler") is not None:
            scheduler.load_state_dict(resume["scheduler"])
        start_epoch = resume["epoch"] + 1
        best_val_loss = resume.get("best_val_loss", math.inf)
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    log_path = output_dir / "log.jsonl"
    if not args.resume and log_path.exists():
        log_path.unlink()

    for epoch in range(start_epoch, args.epochs):
        start = time.time()
        train_stats = run_epoch(
            model, train_loader, criterion, device, epoch, "train",
            args.heatmap_size, args.heatmap_sigma, optimizer, scaler, args.coord_loss_weight,
        )
        val_stats = run_epoch(
            model, val_loader, criterion, device, epoch, "val",
            args.heatmap_size, args.heatmap_sigma, coord_loss_weight=args.coord_loss_weight,
        )
        if scheduler is not None:
            scheduler.step()

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train": train_stats,
            "val": val_stats,
            "seconds": time.time() - start,
        }
        with log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"epoch={epoch:03d} train_loss={train_stats['loss']:.6f} "
            f"train_rmse={train_stats['rmse']:.2f} val_loss={val_stats['loss']:.6f} "
            f"val_rmse={val_stats['rmse']:.2f} val_rmse_orig={val_stats['original_rmse']:.2f}"
        )

        save_checkpoint(output_dir / "last.pth", model, optimizer, scheduler, epoch, best_val_loss, args)
        if val_stats["loss"] < best_val_loss:
            best_val_loss = val_stats["loss"]
            save_checkpoint(output_dir / "best.pth", model, optimizer, scheduler, epoch, best_val_loss, args)


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from efficientnet_heatmap_model import EfficientNetB0HeatmapRegressor
from speedplus_heatmap_dataset import SpeedPlusKeypointDataset, build_val_transforms, limit_dataset


def parse_args():
    parser = argparse.ArgumentParser("Evaluate EfficientNet-B0 heatmap checkpoint")
    parser.add_argument("--checkpoint", default="outputs/efficientnet_b0_heatmap/best.pth")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--limit", default=0, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", default=0, type=int)
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    train_args = checkpoint["args"]
    data_root = args.data_root or train_args["data_root"]
    device = torch.device(args.device)

    dataset = SpeedPlusKeypointDataset(
        data_root,
        args.split,
        build_val_transforms(train_args["image_size"]),
        train_args["image_size"],
        crop_mode=train_args["crop_mode"],
        num_keypoints=train_args["num_keypoints"],
    )
    dataset = limit_dataset(dataset, args.limit, args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    model = EfficientNetB0HeatmapRegressor(
        num_keypoints=train_args["num_keypoints"],
        heatmap_size=train_args["heatmap_size"],
        pretrained=False,
        softmax_temperature=train_args["softmax_temperature"],
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    predictions = []
    squared_errors = []
    for batch in tqdm(loader, desc=f"evaluate {args.split}", dynamic_ncols=True):
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["keypoints"].to(device, non_blocking=True).reshape(images.shape[0], -1, 2)
        coordinate_scales = batch["coordinate_scale"].to(device, non_blocking=True)
        coordinate_offsets = batch["coordinate_offset"].to(device, non_blocking=True)
        _logits, pred_norm = model(images)

        pred_px = pred_norm * coordinate_scales[:, None, :] + coordinate_offsets[:, None, :]
        target_px = targets * coordinate_scales[:, None, :] + coordinate_offsets[:, None, :]
        squared_errors.append(((pred_px - target_px) ** 2).cpu().reshape(images.shape[0], -1))

        for filename, points in zip(batch["filename"], pred_px.cpu().numpy()):
            predictions.append({"filename": filename, "keypoints_projected2D_pred": points.tolist()})

    rmse = float(np.sqrt(np.mean(torch.cat(squared_errors, dim=0).numpy())))
    output_json = Path(args.output_json) if args.output_json else checkpoint_path.parent / f"{args.split}_predictions.json"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w") as f:
        json.dump({"split": args.split, "checkpoint": str(checkpoint_path), "rmse": rmse, "predictions": predictions}, f, indent=2)

    print(f"split={args.split}")
    print(f"rmse={rmse:.3f}")
    print(f"wrote={output_json}")


if __name__ == "__main__":
    main()

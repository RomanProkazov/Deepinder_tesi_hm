import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from efficientnet_heatmap_model import EfficientNetB0HeatmapRegressor, gaussian_heatmaps_from_points
from speedplus_heatmap_dataset import SpeedPlusKeypointDataset, build_val_transforms, denormalize_image


def parse_args():
    parser = argparse.ArgumentParser("Visualize EfficientNet-B0 heatmap predictions")
    parser.add_argument("--checkpoint", default="outputs/efficientnet_b0_heatmap/best.pth")
    parser.add_argument("--output", default="")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--num-images", default=8, type=int)
    parser.add_argument("--start-index", default=0, type=int)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--heatmap-vmax", default=0.0, type=float)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def select_indices(dataset_len, args):
    count = min(args.num_images, dataset_len)
    if args.random:
        rng = np.random.default_rng(args.seed)
        return rng.choice(dataset_len, size=count, replace=False).tolist()
    return list(range(args.start_index, min(args.start_index + count, dataset_len)))


def normalize_heatmap(heatmap, vmax):
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if vmax > 0:
        return np.clip(heatmap / vmax * 255.0, 0, 255).astype(np.uint8)
    heatmap = heatmap - heatmap.min()
    max_value = heatmap.max()
    if max_value > 1e-8:
        heatmap = heatmap / max_value
    return np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)


def colorize_heatmap(heatmap, image_size, vmax=0.0):
    heatmap = cv2.resize(heatmap, (image_size, image_size), interpolation=cv2.INTER_CUBIC)
    return cv2.applyColorMap(normalize_heatmap(heatmap, vmax), cv2.COLORMAP_TURBO)


def overlay_heatmap(image, heatmap, image_size, vmax=0.0):
    return cv2.addWeighted(image, 0.48, colorize_heatmap(heatmap, image_size, vmax), 0.52, 0.0)


def draw_keypoints(image, keypoints, color, prefix):
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for idx, (x, y) in enumerate(keypoints):
        px = int(round(float(x) * width))
        py = int(round(float(y) * height))
        cv2.circle(canvas, (px, py), 3, color, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"{prefix}{idx}", (px + 4, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    return canvas


def add_title(image, text):
    strip = np.full((28, image.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(strip, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 245, 245), 1, cv2.LINE_AA)
    return np.concatenate([strip, image], axis=0)


def make_grid(tiles, cols):
    rows = int(math.ceil(len(tiles) / cols))
    tile_h, tile_w = tiles[0].shape[:2]
    blank = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    padded = list(tiles)
    while len(padded) < rows * cols:
        padded.append(blank.copy())
    return np.concatenate([np.concatenate(padded[r * cols : (r + 1) * cols], axis=1) for r in range(rows)], axis=0)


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
    model = EfficientNetB0HeatmapRegressor(
        num_keypoints=train_args["num_keypoints"],
        heatmap_size=train_args["heatmap_size"],
        pretrained=False,
        softmax_temperature=train_args["softmax_temperature"],
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tiles = []
    indices = select_indices(len(dataset), args)
    for sample_idx in indices:
        sample = dataset[sample_idx]
        image = denormalize_image(sample["image"])
        target_keypoints = sample["keypoints"].reshape(-1, 2).to(device)
        target_heatmaps = gaussian_heatmaps_from_points(
            target_keypoints.unsqueeze(0),
            train_args["heatmap_size"],
            train_args["heatmap_sigma"],
        )[0].cpu().numpy()

        logits, pred_keypoints = model(sample["image"].unsqueeze(0).to(device))
        pred_heatmaps = torch.sigmoid(logits[0]).cpu().numpy()
        pred_keypoints = pred_keypoints[0].cpu().numpy()
        target_keypoints_np = target_keypoints.cpu().numpy()

        pred_combined = pred_heatmaps.max(axis=0)
        target_combined = target_heatmaps.max(axis=0)
        points = draw_keypoints(image, target_keypoints_np, (0, 255, 0), "g")
        points = draw_keypoints(points, pred_keypoints, (0, 80, 255), "p")
        rmse_px = np.sqrt(np.mean(((pred_keypoints - target_keypoints_np) * train_args["image_size"]) ** 2))

        stem = Path(sample["filename"]).stem
        tiles.append(add_title(points, f"{sample_idx} {stem} pts rmse={rmse_px:.1f}px"))
        tiles.append(add_title(overlay_heatmap(image, target_combined, train_args["image_size"], args.heatmap_vmax), "target max heatmap"))
        tiles.append(add_title(overlay_heatmap(image, pred_combined, train_args["image_size"], args.heatmap_vmax), "pred max heatmap"))
        tiles.append(add_title(colorize_heatmap(np.abs(pred_combined - target_combined), train_args["image_size"], args.heatmap_vmax), "abs diff max heatmap"))

    grid = make_grid(tiles, cols=4)
    output_path = Path(args.output) if args.output else checkpoint_path.parent / f"{checkpoint_path.stem}_heatmap_grid_{args.split}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid)
    print(f"indices={indices}")
    print(f"wrote={output_path}")


if __name__ == "__main__":
    main()

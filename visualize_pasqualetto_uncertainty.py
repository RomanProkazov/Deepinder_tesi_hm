import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from efficientnet_heatmap_model import EfficientNetB0HeatmapRegressor
from speedplus_heatmap_dataset import SpeedPlusKeypointDataset, build_val_transforms, denormalize_image


def parse_args():
    parser = argparse.ArgumentParser("Visualize paper-style heatmap covariance uncertainty")
    parser.add_argument("--checkpoint", default="outputs/efficientnet_b0_heatmap_100ep/best.pth")
    parser.add_argument("--output", default="")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--num-images", default=12, type=int)
    parser.add_argument("--start-index", default=0, type=int)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument(
        "--threshold",
        default=0.25,
        type=float,
        help="Relative threshold as a fraction of each keypoint heatmap peak.",
    )
    parser.add_argument(
        "--ellipse-scale",
        default=2.2173,
        type=float,
        help="Scale applied to covariance ellipse axes. Paper mentions 2.2173 for 68% confidence.",
    )
    parser.add_argument("--heatmap-vmax", default=0.0, type=float)
    parser.add_argument("--per-keypoint", action="store_true", help="Also write per-keypoint heatmap grids with one ellipse per heatmap.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def select_indices(dataset_len, args):
    count = min(args.num_images, dataset_len)
    if args.random:
        rng = np.random.default_rng(args.seed)
        return rng.choice(dataset_len, size=count, replace=False).tolist()
    return list(range(args.start_index, min(args.start_index + count, dataset_len)))


def normalize_heatmap_for_display(heatmap, vmax):
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if vmax > 0.0:
        return np.clip(heatmap / vmax * 255.0, 0, 255).astype(np.uint8)
    heatmap = heatmap - heatmap.min()
    max_value = heatmap.max()
    if max_value > 1e-8:
        heatmap = heatmap / max_value
    return np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)


def add_title(image, text):
    strip = np.full((28, image.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(strip, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 245, 245), 1, cv2.LINE_AA)
    return np.concatenate([strip, image], axis=0)


def make_grid(images, cols):
    rows = int(math.ceil(len(images) / cols))
    tile_h, tile_w = images[0].shape[:2]
    blank = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    padded = list(images)
    while len(padded) < rows * cols:
        padded.append(blank.copy())
    return np.concatenate([np.concatenate(padded[r * cols : (r + 1) * cols], axis=1) for r in range(rows)], axis=0)


def pasqualetto_covariance_ellipse(heatmap, threshold_fraction, axis_scale):
    """Compute covariance around heatmap peak as described in the manuscript.

    Steps:
      1. Find peak p = (px, py).
      2. Threshold heatmap relative to peak.
      3. Use normalized heatmap intensities as weights.
      4. Compute covariance around the peak, not around the weighted mean.
    """
    peak_y, peak_x = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    peak_value = float(heatmap[peak_y, peak_x])
    if peak_value <= 0.0:
        return {
            "center_hm": np.asarray([peak_x, peak_y], dtype=np.float64),
            "axes_hm": np.asarray([1.0, 1.0], dtype=np.float64),
            "angle_deg": 0.0,
            "num_pixels": 1,
        }

    mask = heatmap >= peak_value * float(threshold_fraction)
    ys, xs = np.nonzero(mask)
    if len(xs) < 2:
        return {
            "center_hm": np.asarray([peak_x, peak_y], dtype=np.float64),
            "axes_hm": np.asarray([1.0, 1.0], dtype=np.float64),
            "angle_deg": 0.0,
            "num_pixels": int(len(xs)),
        }

    weights = heatmap[ys, xs].astype(np.float64)
    weights = weights / max(float(weights.sum()), 1e-12)

    dx = xs.astype(np.float64) - float(peak_x)
    dy = ys.astype(np.float64) - float(peak_y)
    cov_xx = float(np.sum(weights * dx * dx))
    cov_yy = float(np.sum(weights * dy * dy))
    cov_xy = float(np.sum(weights * dx * dy))
    cov = np.asarray([[cov_xx, cov_xy], [cov_xy, cov_yy]], dtype=np.float64)
    cov += np.eye(2) * 1e-9

    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 1e-9)
    eigenvectors = eigenvectors[:, order]

    axes = np.sqrt(eigenvalues) * float(axis_scale)
    angle = math.degrees(math.atan2(eigenvectors[1, 0], eigenvectors[0, 0]))

    return {
        "center_hm": np.asarray([peak_x, peak_y], dtype=np.float64),
        "axes_hm": axes,
        "angle_deg": angle,
        "num_pixels": int(len(xs)),
    }


def heatmap_ellipses(heatmaps, output_width, output_height, args):
    num_keypoints, heatmap_h, heatmap_w = heatmaps.shape
    scale_x = output_width / float(heatmap_w)
    scale_y = output_height / float(heatmap_h)
    items = []
    for keypoint_idx in range(num_keypoints):
        ellipse = pasqualetto_covariance_ellipse(heatmaps[keypoint_idx], args.threshold, args.ellipse_scale)
        center_hm = ellipse["center_hm"]
        axes_hm = ellipse["axes_hm"]
        items.append(
            {
                "keypoint_idx": keypoint_idx,
                "center": (int(round(center_hm[0] * scale_x)), int(round(center_hm[1] * scale_y))),
                "axes": (
                    max(1, int(round(axes_hm[0] * scale_x))),
                    max(1, int(round(axes_hm[1] * scale_y))),
                ),
                "angle": ellipse["angle_deg"],
                "num_pixels": ellipse["num_pixels"],
            }
        )
    return items


def draw_image_panel(image, heatmaps, target_keypoints, args):
    canvas = image.copy()
    items = heatmap_ellipses(heatmaps, image.shape[1], image.shape[0], args)
    for item in items:
        center = item["center"]
        cv2.ellipse(canvas, center, item["axes"], item["angle"], 0, 360, (0, 170, 255), 1, cv2.LINE_AA)
        cv2.circle(canvas, center, 3, (0, 80, 255), -1, cv2.LINE_AA)
        gt = target_keypoints[item["keypoint_idx"]]
        gt_px = (int(round(gt[0] * image.shape[1])), int(round(gt[1] * image.shape[0])))
        cv2.circle(canvas, gt_px, 3, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.line(canvas, center, gt_px, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, str(item["keypoint_idx"]), (center[0] + 4, center[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def draw_heatmap_panel(heatmaps, image_size, args):
    combined = heatmaps.max(axis=0)
    # Use nearest-neighbor here so the displayed peak remains aligned with
    # the discrete heatmap argmax used as the covariance center.
    combined = cv2.resize(combined, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
    panel = cv2.applyColorMap(normalize_heatmap_for_display(combined, args.heatmap_vmax), cv2.COLORMAP_TURBO)
    items = heatmap_ellipses(heatmaps, image_size, image_size, args)
    for item in items:
        center = item["center"]
        cv2.ellipse(panel, center, item["axes"], item["angle"], 0, 360, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(panel, center, 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(panel, str(item["keypoint_idx"]), (center[0] + 4, center[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def draw_single_keypoint_heatmap_panel(heatmaps, keypoint_idx, image_size, args):
    heatmap = heatmaps[keypoint_idx]
    resized = cv2.resize(heatmap, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
    panel = cv2.applyColorMap(normalize_heatmap_for_display(resized, args.heatmap_vmax), cv2.COLORMAP_TURBO)
    item = heatmap_ellipses(heatmaps[keypoint_idx : keypoint_idx + 1], image_size, image_size, args)[0]
    center = item["center"]
    cv2.ellipse(panel, center, item["axes"], item["angle"], 0, 360, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(panel, center, 2, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(panel, str(keypoint_idx), (center[0] + 4, center[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def draw_per_keypoint_grid(heatmaps, image_size, args):
    tiles = []
    for keypoint_idx in range(heatmaps.shape[0]):
        panel = draw_single_keypoint_heatmap_panel(heatmaps, keypoint_idx, image_size, args)
        tiles.append(add_title(panel, f"kpt {keypoint_idx}"))
    return make_grid(tiles, cols=4)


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
    per_keypoint_tiles = []
    indices = select_indices(len(dataset), args)
    for sample_idx in indices:
        sample = dataset[sample_idx]
        image = denormalize_image(sample["image"])
        target_keypoints = sample["keypoints"].reshape(-1, 2).cpu().numpy()
        logits, _coords = model(sample["image"].unsqueeze(0).to(device))
        heatmaps = torch.sigmoid(logits[0]).cpu().numpy()

        stem = Path(sample["filename"]).stem
        tiles.append(add_title(draw_image_panel(image, heatmaps, target_keypoints, args), f"{sample_idx} {stem} image paper-cov"))
        tiles.append(add_title(draw_heatmap_panel(heatmaps, train_args["image_size"], args), f"{sample_idx} {stem} heatmap paper-cov"))
        if args.per_keypoint:
            per_keypoint_tiles.append(add_title(draw_per_keypoint_grid(heatmaps, train_args["image_size"], args), f"{sample_idx} {stem} per-keypoint heatmaps"))

    grid = make_grid(tiles, cols=4)
    output_path = Path(args.output) if args.output else checkpoint_path.parent / f"{checkpoint_path.stem}_pasqualetto_uncertainty_{args.split}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid)
    print(f"indices={indices}")
    print(f"wrote={output_path}")
    if args.per_keypoint and per_keypoint_tiles:
        per_keypoint_path = output_path.with_name(output_path.stem + "_per_keypoint.png")
        cv2.imwrite(str(per_keypoint_path), make_grid(per_keypoint_tiles, cols=1))
        print(f"wrote_per_keypoint={per_keypoint_path}")


if __name__ == "__main__":
    main()

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from efficientnet_heatmap_model import EfficientNetB0HeatmapRegressor
from speedplus_heatmap_dataset import SpeedPlusKeypointDataset, build_val_transforms, denormalize_image


def parse_args():
    parser = argparse.ArgumentParser("Visualize heatmap-derived uncertainty ellipses for EfficientNet-B0")
    parser.add_argument("--checkpoint", default="outputs/efficientnet_b0_heatmap_100ep/best.pth")
    parser.add_argument("--output", default="")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--num-images", default=12, type=int)
    parser.add_argument("--start-index", default=0, type=int)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--normalization", default="softmax", choices=["softmax", "sum"])
    parser.add_argument("--window-radius", default=4, type=int)
    parser.add_argument(
        "--ellipse-method",
        default="component-contour",
        choices=["local-cov", "component-cov", "component-contour"],
    )
    parser.add_argument("--component-threshold", default=0.35, type=float)
    parser.add_argument("--ellipse-scale", default=2.45, type=float)
    parser.add_argument("--heatmap-vmax", default=0.0, type=float)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def local_covariance_from_heatmap(heatmap, radius, normalization):
    height, width = heatmap.shape
    peak_y, peak_x = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    y0 = max(0, peak_y - radius)
    y1 = min(height, peak_y + radius + 1)
    x0 = max(0, peak_x - radius)
    x1 = min(width, peak_x + radius + 1)

    patch = heatmap[y0:y1, x0:x1].astype(np.float64)
    weights = np.exp(patch - patch.max()) if normalization == "softmax" else np.maximum(patch, 0.0)
    if weights.sum() <= 1e-12:
        weights = np.ones_like(weights)
    probs = weights / weights.sum()

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    mean_x = float((probs * xx).sum())
    mean_y = float((probs * yy).sum())
    dx = xx - mean_x
    dy = yy - mean_y
    cov = np.asarray(
        [
            [float((probs * dx * dx).sum()), float((probs * dx * dy).sum())],
            [float((probs * dx * dy).sum()), float((probs * dy * dy).sum())],
        ],
        dtype=np.float64,
    )
    cov += np.eye(2) * 1e-6
    return np.asarray([mean_x, mean_y]), cov


def peak_component_mask(heatmap, threshold_fraction):
    height, width = heatmap.shape
    peak_y, peak_x = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    peak_value = float(heatmap[peak_y, peak_x])
    if peak_value <= 0.0:
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[peak_y, peak_x] = 1
        return mask

    binary = (heatmap >= peak_value * float(threshold_fraction)).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(binary, connectivity=8)
    peak_label = labels[peak_y, peak_x]
    if num_labels <= 1 or peak_label == 0:
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[peak_y, peak_x] = 1
        return mask
    return (labels == peak_label).astype(np.uint8)


def component_covariance_from_heatmap(heatmap, threshold_fraction, normalization):
    mask = peak_component_mask(heatmap, threshold_fraction)
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return local_covariance_from_heatmap(heatmap, 1, normalization)

    values = heatmap[ys, xs].astype(np.float64)
    weights = np.exp(values - values.max()) if normalization == "softmax" else np.maximum(values, 0.0)
    if weights.sum() <= 1e-12:
        weights = np.ones_like(weights)
    probs = weights / weights.sum()
    mean_x = float((probs * xs).sum())
    mean_y = float((probs * ys).sum())
    dx = xs - mean_x
    dy = ys - mean_y
    cov = np.asarray(
        [
            [float((probs * dx * dx).sum()), float((probs * dx * dy).sum())],
            [float((probs * dx * dy).sum()), float((probs * dy * dy).sum())],
        ],
        dtype=np.float64,
    )
    cov += np.eye(2) * 1e-6
    return np.asarray([mean_x, mean_y]), cov


def component_contour_ellipse_from_heatmap(heatmap, threshold_fraction):
    mask = peak_component_mask(heatmap, threshold_fraction)
    contours, _ = cv2.findContours((mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return None
    (center_x, center_y), (diameter_a, diameter_b), angle = cv2.fitEllipse(contour)
    axes = np.asarray([diameter_a / 2.0, diameter_b / 2.0], dtype=np.float64)
    if axes[1] > axes[0]:
        axes = axes[::-1]
        angle += 90.0
    return np.asarray([center_x, center_y], dtype=np.float64), axes, angle


def ellipse_from_covariance(cov, scale):
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 1e-9)
    eigenvectors = eigenvectors[:, order]
    axes = np.sqrt(eigenvalues) * scale
    angle = math.degrees(math.atan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    return axes, angle


def heatmap_uncertainty_items(heatmaps, output_width, output_height, args):
    num_keypoints, heatmap_h, heatmap_w = heatmaps.shape
    scale_x = output_width / float(heatmap_w)
    scale_y = output_height / float(heatmap_h)
    scale_matrix = np.asarray([[scale_x, 0.0], [0.0, scale_y]], dtype=np.float64)

    items = []
    for keypoint_idx in range(num_keypoints):
        heatmap = heatmaps[keypoint_idx]
        if args.ellipse_method == "component-contour":
            contour_ellipse = component_contour_ellipse_from_heatmap(heatmap, args.component_threshold)
            if contour_ellipse is not None:
                mean_hm, axes_hm, angle = contour_ellipse
                center = (int(round(mean_hm[0] * scale_x)), int(round(mean_hm[1] * scale_y)))
                axes = (max(1, int(round(axes_hm[0] * scale_x))), max(1, int(round(axes_hm[1] * scale_y))))
            else:
                mean_hm, cov_hm = component_covariance_from_heatmap(heatmap, args.component_threshold, args.normalization)
                cov_px = scale_matrix @ cov_hm @ scale_matrix.T
                axes_float, angle = ellipse_from_covariance(cov_px, args.ellipse_scale)
                center = (int(round(mean_hm[0] * scale_x)), int(round(mean_hm[1] * scale_y)))
                axes = (max(1, int(round(axes_float[0]))), max(1, int(round(axes_float[1]))))
        else:
            if args.ellipse_method == "component-cov":
                mean_hm, cov_hm = component_covariance_from_heatmap(heatmap, args.component_threshold, args.normalization)
            else:
                mean_hm, cov_hm = local_covariance_from_heatmap(heatmap, args.window_radius, args.normalization)
            cov_px = scale_matrix @ cov_hm @ scale_matrix.T
            axes_float, angle = ellipse_from_covariance(cov_px, args.ellipse_scale)
            center = (int(round(mean_hm[0] * scale_x)), int(round(mean_hm[1] * scale_y)))
            axes = (max(1, int(round(axes_float[0]))), max(1, int(round(axes_float[1]))))

        items.append({"keypoint_idx": keypoint_idx, "center": center, "axes": axes, "angle": angle})
    return items


def normalize_heatmap_for_display(heatmap, vmax):
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if vmax > 0.0:
        return np.clip(heatmap / vmax * 255.0, 0, 255).astype(np.uint8)
    heatmap = heatmap - heatmap.min()
    max_value = heatmap.max()
    if max_value > 1e-8:
        heatmap = heatmap / max_value
    return np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)


def draw_image_panel(image, heatmaps, target_keypoints, args):
    canvas = image.copy()
    items = heatmap_uncertainty_items(heatmaps, image.shape[1], image.shape[0], args)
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


def draw_heatmap_panel(heatmaps, args, image_size):
    combined = heatmaps.max(axis=0)
    combined = cv2.resize(combined, (image_size, image_size), interpolation=cv2.INTER_CUBIC)
    panel = cv2.applyColorMap(normalize_heatmap_for_display(combined, args.heatmap_vmax), cv2.COLORMAP_TURBO)
    items = heatmap_uncertainty_items(heatmaps, image_size, image_size, args)
    for item in items:
        center = item["center"]
        cv2.ellipse(panel, center, item["axes"], item["angle"], 0, 360, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(panel, center, 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(panel, str(item["keypoint_idx"]), (center[0] + 4, center[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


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


def select_indices(dataset_len, args):
    count = min(args.num_images, dataset_len)
    if args.random:
        rng = np.random.default_rng(args.seed)
        return rng.choice(dataset_len, size=count, replace=False).tolist()
    return list(range(args.start_index, min(args.start_index + count, dataset_len)))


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
        target_keypoints = sample["keypoints"].reshape(-1, 2).cpu().numpy()
        logits, _coords = model(sample["image"].unsqueeze(0).to(device))
        heatmaps = torch.sigmoid(logits[0]).cpu().numpy()

        stem = Path(sample["filename"]).stem
        tiles.append(add_title(draw_image_panel(image, heatmaps, target_keypoints, args), f"{sample_idx} {stem} image ellipses"))
        tiles.append(add_title(draw_heatmap_panel(heatmaps, args, train_args["image_size"]), f"{sample_idx} {stem} heatmap ellipses"))

    grid = make_grid(tiles, cols=4)
    output_path = Path(args.output) if args.output else checkpoint_path.parent / f"{checkpoint_path.stem}_uncertainty_ellipses_{args.split}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid)
    print(f"indices={indices}")
    print(f"wrote={output_path}")


if __name__ == "__main__":
    main()

import json
import argparse
import math
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset, Subset


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SolarGlare(A.ImageOnlyTransform):
    def __init__(self, radius=(35, 110), intensity=(0.35, 0.9), p=0.35):
        super().__init__(p=p)
        self.radius = radius
        self.intensity = intensity

    def apply(self, image, **params):
        height, width = image.shape[:2]
        cx = np.random.randint(0, width)
        cy = np.random.randint(0, height)
        radius = np.random.uniform(*self.radius)
        intensity = np.random.uniform(*self.intensity) * 255.0

        y, x = np.mgrid[0:height, 0:width].astype(np.float32)
        dx = x - cx
        dy = y - cy
        dist2 = dx * dx + dy * dy

        core = np.exp(-dist2 / (2.0 * (radius * 0.35) ** 2)) * intensity * 1.4
        halo = np.exp(-dist2 / (2.0 * radius ** 2)) * intensity * 0.65
        wide_bloom = np.exp(-dist2 / (2.0 * (radius * 2.2) ** 2)) * intensity * 0.18
        horizontal = np.exp(-(dy ** 2) / (2.0 * (radius * 0.08) ** 2)) * intensity * 0.75
        vertical = np.exp(-(dx ** 2) / (2.0 * (radius * 0.06) ** 2)) * intensity * 0.35
        diagonal_1 = np.exp(-((dy - 0.55 * dx) ** 2) / (2.0 * (radius * 0.08) ** 2)) * intensity * 0.45
        diagonal_2 = np.exp(-((dy + 0.35 * dx) ** 2) / (2.0 * (radius * 0.10) ** 2)) * intensity * 0.3

        glare = core + halo + wide_bloom
        glare = np.maximum(glare, horizontal)
        glare = np.maximum(glare, vertical)
        glare = np.maximum(glare, diagonal_1)
        glare = np.maximum(glare, diagonal_2)

        augmented = image.astype(np.float32) + glare[..., None]
        return np.clip(augmented, 0, 255).astype(np.uint8)


def build_train_transforms(image_size):
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Affine(
                translate_percent=(-0.05, 0.05),
                scale=(0.9, 1.1),
                rotate=(-15, 15),
                border_mode=cv2.BORDER_CONSTANT,
                p=0.7,
            ),
            A.RandomBrightnessContrast(0.2, 0.2, p=0.35),
            A.OneOf(
                [
                    A.MotionBlur(blur_limit=(3, 9), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                    A.GaussNoise(p=1.0),
                ],
                p=0.25,
            ),
            SolarGlare(p=0.35),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
            ToTensorV2(),
        ],
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    )


def build_val_transforms(image_size):
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
            ToTensorV2(),
        ],
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    )


class SpeedPlusKeypointDataset(Dataset):
    """SPEED+ keypoint dataset for heatmap training.

    Expected layout:
      root/
        train.json
        val.json
        test.json
        images/train/*.jpg or *.png
        images/val/*.jpg or *.png
        images/test/*.jpg or *.png

    Each JSON item must contain:
      filename
      keypoints_projected2D: [[x, y], ...]

    Optional:
      bbox_gt: [x1, y1, x2, y2]
    """

    def __init__(self, root, split, transform, image_size=224, crop_mode="none", num_keypoints=11):
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.image_size = image_size
        self.crop_mode = crop_mode
        self.num_keypoints = num_keypoints
        self.image_dir = self.root / "images" / split
        self.annotation_path = self.root / f"{split}.json"

        if crop_mode not in {"none", "bbox"}:
            raise ValueError("crop_mode must be one of: none, bbox")
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be one of: train, val, test")
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Missing image directory: {self.image_dir}")
        if not self.annotation_path.is_file():
            raise FileNotFoundError(f"Missing annotation file: {self.annotation_path}")

        with self.annotation_path.open("r") as f:
            self.items = json.load(f)

    def __len__(self):
        return len(self.items)

    def crop_to_bbox(self, image, keypoints, bbox):
        height, width = image.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox]
        crop_x1 = max(0, int(np.floor(x1)))
        crop_y1 = max(0, int(np.floor(y1)))
        crop_x2 = min(width, int(np.ceil(x2)))
        crop_y2 = min(height, int(np.ceil(y2)))
        if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
            raise ValueError(f"Invalid bbox crop: {bbox}")

        cropped = image[crop_y1:crop_y2, crop_x1:crop_x2]
        cropped_keypoints = keypoints.copy()
        cropped_keypoints[:, 0] -= float(crop_x1)
        cropped_keypoints[:, 1] -= float(crop_y1)
        crop_origin = np.asarray([crop_x1, crop_y1], dtype=np.float32)
        crop_size = np.asarray([crop_x2 - crop_x1, crop_y2 - crop_y1], dtype=np.float32)
        return cropped, cropped_keypoints, crop_origin, crop_size

    def pad_to_square(self, image, keypoints):
        height, width = image.shape[:2]
        square_size = max(height, width)
        pad_left = (square_size - width) // 2
        pad_right = square_size - width - pad_left
        pad_top = (square_size - height) // 2
        pad_bottom = square_size - height - pad_top

        padded = cv2.copyMakeBorder(
            image,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        padded_keypoints = keypoints.copy()
        padded_keypoints[:, 0] += float(pad_left)
        padded_keypoints[:, 1] += float(pad_top)
        coordinate_scale = np.asarray([square_size, square_size], dtype=np.float32)
        coordinate_offset = np.asarray([pad_left, pad_top], dtype=np.float32)
        return padded, padded_keypoints, coordinate_offset, coordinate_scale

    def __getitem__(self, index):
        item = self.items[index]
        image_path = self.image_dir / item["filename"]
        image = np.asarray(Image.open(image_path).convert("RGB"))
        original_height, original_width = image.shape[:2]
        keypoints = np.asarray(item["keypoints_projected2D"], dtype=np.float32)
        if keypoints.shape != (self.num_keypoints, 2):
            raise ValueError(f"Expected {self.num_keypoints}x2 keypoints at index {index}")

        coordinate_scale = np.asarray([original_width, original_height], dtype=np.float32)
        coordinate_offset = np.asarray([0.0, 0.0], dtype=np.float32)
        crop_origin = np.asarray([0.0, 0.0], dtype=np.float32)
        crop_size = coordinate_scale.copy()

        if self.crop_mode == "bbox":
            if "bbox_gt" not in item:
                raise KeyError(f"Missing bbox_gt at index {index}")
            image, keypoints, crop_origin, crop_size = self.crop_to_bbox(image, keypoints, item["bbox_gt"])
            image, keypoints, pad_offset, coordinate_scale = self.pad_to_square(image, keypoints)
            coordinate_offset = crop_origin - pad_offset

        transformed = self.transform(image=image, keypoints=keypoints)
        keypoints = np.asarray(transformed["keypoints"], dtype=np.float32)
        keypoints[:, 0] /= float(self.image_size)
        keypoints[:, 1] /= float(self.image_size)

        return {
            "image": transformed["image"],
            "keypoints": torch.from_numpy(keypoints.reshape(-1)),
            "size": torch.tensor([self.image_size, self.image_size], dtype=torch.float32),
            "original_size": torch.tensor([original_width, original_height], dtype=torch.float32),
            "coordinate_scale": torch.from_numpy(coordinate_scale),
            "coordinate_offset": torch.from_numpy(coordinate_offset),
            "crop_origin": torch.from_numpy(crop_origin),
            "crop_size": torch.from_numpy(crop_size),
            "filename": item["filename"],
        }


def limit_dataset(dataset, limit, seed):
    if limit is None or limit <= 0 or limit >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:limit].tolist()
    return Subset(dataset, indices)


def denormalize_image(image_tensor):
    image = image_tensor.permute(1, 2, 0).cpu().numpy()
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    image = np.clip((image * std + mean) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def draw_keypoints(image, keypoints, color=(0, 255, 0)):
    canvas = image.copy()
    height, width = canvas.shape[:2]
    keypoints = np.asarray(keypoints, dtype=np.float32).reshape(-1, 2)
    for idx, (x, y) in enumerate(keypoints):
        px = int(round(float(x) * width))
        py = int(round(float(y) * height))
        cv2.circle(canvas, (px, py), 4, color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(idx),
            (px + 5, py - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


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
    return np.concatenate(
        [np.concatenate(padded[row * cols : (row + 1) * cols], axis=1) for row in range(rows)],
        axis=0,
    )


def gaussian_heatmaps_from_points_np(keypoints, heatmap_size, sigma):
    keypoints = np.asarray(keypoints, dtype=np.float32).reshape(-1, 2)
    ys = np.linspace(0.0, 1.0, heatmap_size, dtype=np.float32)
    xs = np.linspace(0.0, 1.0, heatmap_size, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    heatmaps = []
    sigma_norm = sigma / max(heatmap_size - 1, 1)
    for x0, y0 in keypoints:
        dist2 = (xx - x0) ** 2 + (yy - y0) ** 2
        heatmaps.append(np.exp(-0.5 * dist2 / max(sigma_norm ** 2, 1e-12)))
    return np.stack(heatmaps, axis=0)


def normalize_to_uint8(array):
    array = np.asarray(array, dtype=np.float32)
    array = array - array.min()
    max_value = array.max()
    if max_value > 1e-8:
        array = array / max_value
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def heatmap_overlay(image, heatmaps):
    combined = heatmaps.max(axis=0)
    combined = cv2.resize(combined, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_CUBIC)
    colored = cv2.applyColorMap(normalize_to_uint8(combined), cv2.COLORMAP_TURBO)
    return cv2.addWeighted(image, 0.48, colored, 0.52, 0.0)


def parse_demo_args():
    parser = argparse.ArgumentParser("Visualize dataset samples from a DataLoader")
    parser.add_argument("--data-root", default="/home/roman/VIT/deit_speed_plus/data/synthetic/synthetic")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--output-dir", default="outputs/dataset_visualization")
    parser.add_argument("--image-size", default=224, type=int)
    parser.add_argument("--num-keypoints", default=11, type=int)
    parser.add_argument("--crop-mode", default="none", choices=["none", "bbox"])
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--workers", default=0, type=int)
    parser.add_argument("--num-batches", default=2, type=int)
    parser.add_argument("--cols", default=4, type=int)
    parser.add_argument("--show-heatmaps", action="store_true")
    parser.add_argument("--heatmap-size", default=56, type=int)
    parser.add_argument("--heatmap-sigma", default=1.75, type=float)
    return parser.parse_args()


def demo_visualize_dataloader():
    args = parse_demo_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    transform = build_train_transforms(args.image_size) if args.split == "train" else build_val_transforms(args.image_size)
    dataset = SpeedPlusKeypointDataset(
        args.data_root,
        args.split,
        transform,
        args.image_size,
        crop_mode=args.crop_mode,
        num_keypoints=args.num_keypoints,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    for batch_idx, batch in enumerate(loader):
        if batch_idx >= args.num_batches:
            break
        tiles = []
        for item_idx in range(batch["image"].shape[0]):
            image = denormalize_image(batch["image"][item_idx])
            keypoints = batch["keypoints"][item_idx].numpy()
            filename = Path(batch["filename"][item_idx]).stem
            drawn = draw_keypoints(image, keypoints)
            tiles.append(add_title(drawn, f"{batch_idx}:{item_idx} {filename}"))
            if args.show_heatmaps:
                heatmaps = gaussian_heatmaps_from_points_np(keypoints, args.heatmap_size, args.heatmap_sigma)
                overlay = heatmap_overlay(image, heatmaps)
                tiles.append(add_title(overlay, f"{batch_idx}:{item_idx} target heatmaps"))
        grid = make_grid(tiles, args.cols)
        output_path = output_dir / f"{args.split}_batch_{batch_idx:03d}.png"
        cv2.imwrite(str(output_path), grid)
        print(f"wrote={output_path}")


if __name__ == "__main__":
    demo_visualize_dataloader()

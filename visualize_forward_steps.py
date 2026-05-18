import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from efficientnet_heatmap_model import EfficientNetB0HeatmapRegressor
from speedplus_heatmap_dataset import SpeedPlusKeypointDataset, build_val_transforms, denormalize_image


def parse_args():
    parser = argparse.ArgumentParser("Visualize EfficientNet-B0 heatmap model forward steps")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--data-root", default="/home/roman/VIT/deit_speed_plus/data/synthetic/synthetic")
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--index", default=0, type=int)
    parser.add_argument("--output-dir", default="outputs/forward_steps")
    parser.add_argument("--image-size", default=224, type=int)
    parser.add_argument("--heatmap-size", default=56, type=int)
    parser.add_argument("--num-keypoints", default=11, type=int)
    parser.add_argument("--crop-mode", default="none", choices=["none", "bbox"])
    parser.add_argument("--softmax-temperature", default=0.1, type=float)
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained weights if no checkpoint is given.")
    parser.add_argument("--max-channels", default=16, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def normalize_to_uint8(array):
    array = np.asarray(array, dtype=np.float32)
    array = array - array.min()
    max_value = array.max()
    if max_value > 1e-8:
        array = array / max_value
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def add_title(image, text):
    strip = np.full((28, image.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(strip, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 245, 245), 1, cv2.LINE_AA)
    return np.concatenate([strip, image], axis=0)


def make_feature_grid(tensor, title, max_channels=16, tile_size=112):
    feature = tensor.detach().float().cpu()[0]
    num_channels = min(feature.shape[0], max_channels)
    tiles = []
    for channel_idx in range(num_channels):
        channel = feature[channel_idx].numpy()
        channel = cv2.resize(normalize_to_uint8(channel), (tile_size, tile_size), interpolation=cv2.INTER_CUBIC)
        channel = cv2.applyColorMap(channel, cv2.COLORMAP_TURBO)
        tiles.append(add_title(channel, f"ch {channel_idx}"))

    cols = min(4, len(tiles))
    rows = int(np.ceil(len(tiles) / cols))
    blank = np.zeros_like(tiles[0])
    while len(tiles) < rows * cols:
        tiles.append(blank.copy())
    grid = np.concatenate(
        [np.concatenate(tiles[row * cols : (row + 1) * cols], axis=1) for row in range(rows)],
        axis=0,
    )
    return add_title(grid, f"{title} shape={tuple(tensor.shape)}")


def make_combined_feature_map(tensor, title, tile_size=224):
    feature = tensor.detach().float().cpu()[0]
    combined = feature.abs().mean(dim=0).numpy()
    combined = cv2.resize(normalize_to_uint8(combined), (tile_size, tile_size), interpolation=cv2.INTER_CUBIC)
    combined = cv2.applyColorMap(combined, cv2.COLORMAP_TURBO)
    return add_title(combined, f"{title} abs-mean shape={tuple(tensor.shape)}")


def save_step(output_dir, name, tensor, max_channels):
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_grid = make_feature_grid(tensor, name, max_channels=max_channels)
    combined = make_combined_feature_map(tensor, name)
    cv2.imwrite(str(output_dir / f"{name}_channels.png"), feature_grid)
    cv2.imwrite(str(output_dir / f"{name}_combined.png"), combined)
    print(f"{name}: shape={tuple(tensor.shape)}")


def save_heatmaps(output_dir, name, logits):
    heatmaps = torch.sigmoid(logits).detach().cpu()[0].numpy()
    tiles = []
    for keypoint_idx, heatmap in enumerate(heatmaps):
        colored = cv2.resize(normalize_to_uint8(heatmap), (112, 112), interpolation=cv2.INTER_CUBIC)
        colored = cv2.applyColorMap(colored, cv2.COLORMAP_TURBO)
        tiles.append(add_title(colored, f"kpt {keypoint_idx}"))
    cols = 4
    rows = int(np.ceil(len(tiles) / cols))
    blank = np.zeros_like(tiles[0])
    while len(tiles) < rows * cols:
        tiles.append(blank.copy())
    grid = np.concatenate(
        [np.concatenate(tiles[row * cols : (row + 1) * cols], axis=1) for row in range(rows)],
        axis=0,
    )
    cv2.imwrite(str(output_dir / f"{name}_keypoint_heatmaps.png"), add_title(grid, f"{name} shape={tuple(logits.shape)}"))
    print(f"{name}: shape={tuple(logits.shape)}")


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        train_args = checkpoint["args"]
        args.image_size = train_args["image_size"]
        args.heatmap_size = train_args["heatmap_size"]
        args.num_keypoints = train_args["num_keypoints"]
        args.crop_mode = train_args["crop_mode"]
        args.softmax_temperature = train_args["softmax_temperature"]
        args.data_root = train_args["data_root"]
        model = EfficientNetB0HeatmapRegressor(
            num_keypoints=args.num_keypoints,
            heatmap_size=args.heatmap_size,
            pretrained=False,
            softmax_temperature=args.softmax_temperature,
        ).to(device)
        model.load_state_dict(checkpoint["model"])
    else:
        model = EfficientNetB0HeatmapRegressor(
            num_keypoints=args.num_keypoints,
            heatmap_size=args.heatmap_size,
            pretrained=args.pretrained,
            softmax_temperature=args.softmax_temperature,
        ).to(device)
    model.eval()

    dataset = SpeedPlusKeypointDataset(
        args.data_root,
        args.split,
        build_val_transforms(args.image_size),
        args.image_size,
        crop_mode=args.crop_mode,
        num_keypoints=args.num_keypoints,
    )
    sample = dataset[args.index]
    image = sample["image"].unsqueeze(0).to(device)
    original = denormalize_image(sample["image"])
    cv2.imwrite(str(output_dir / "00_input_image.png"), original)
    print(f"input: shape={tuple(image.shape)}")

    features = model.backbone(image)
    for idx, feature in enumerate(features):
        save_step(output_dir, f"01_backbone_feature_{idx}", feature, args.max_channels)

    f1, f2, f3 = features[-3], features[-2], features[-1]
    x = model.lateral3(f3)
    save_step(output_dir, "02_lateral3_f3", x, args.max_channels)

    x = F.interpolate(x, size=f2.shape[-2:], mode="bilinear", align_corners=False)
    save_step(output_dir, "03_upsample_to_f2", x, args.max_channels)

    lateral2 = model.lateral2(f2)
    save_step(output_dir, "04_lateral2_f2", lateral2, args.max_channels)
    x = x + lateral2
    save_step(output_dir, "05_add_f2", x, args.max_channels)

    x = F.interpolate(x, size=f1.shape[-2:], mode="bilinear", align_corners=False)
    save_step(output_dir, "06_upsample_to_f1", x, args.max_channels)

    lateral1 = model.lateral1(f1)
    save_step(output_dir, "07_lateral1_f1", lateral1, args.max_channels)
    x = x + lateral1
    save_step(output_dir, "08_add_f1", x, args.max_channels)

    x = F.interpolate(x, size=(model.heatmap_size, model.heatmap_size), mode="bilinear", align_corners=False)
    save_step(output_dir, "09_upsample_to_heatmap_size", x, args.max_channels)

    logits = model.decoder(x)
    save_heatmaps(output_dir, "10_decoder_logits_sigmoid", logits)
    _logits, coords = model(image)
    print(f"coords: shape={tuple(coords.shape)}")
    print(f"wrote={output_dir}")


if __name__ == "__main__":
    main()

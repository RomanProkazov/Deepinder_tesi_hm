import torch
import torch.nn.functional as F
from torch import nn
from timm.models import create_model


def make_conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )


class EfficientNetB0HeatmapRegressor(nn.Module):
    def __init__(self, num_keypoints=11, heatmap_size=56, pretrained=True, softmax_temperature=0.1):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.heatmap_size = heatmap_size
        self.softmax_temperature = softmax_temperature
        self.backbone = create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            features_only=True,
            out_indices=(2, 3, 4),
        )
        channels = self.backbone.feature_info.channels()
        self.lateral3 = nn.Conv2d(channels[-1], 128, kernel_size=1)
        self.lateral2 = nn.Conv2d(channels[-2], 128, kernel_size=1)
        self.lateral1 = nn.Conv2d(channels[-3], 128, kernel_size=1)
        self.decoder = nn.Sequential(
            make_conv_block(128, 128),
            make_conv_block(128, 64),
            nn.Conv2d(64, num_keypoints, kernel_size=1),
        )

    def forward(self, images):
        features = self.backbone(images)
        f1, f2, f3 = features[-3], features[-2], features[-1]
        x = self.lateral3(f3)
        x = F.interpolate(x, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        x = x + self.lateral2(f2)
        x = F.interpolate(x, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        x = x + self.lateral1(f1)
        x = F.interpolate(x, size=(self.heatmap_size, self.heatmap_size), mode="bilinear", align_corners=False)
        logits = self.decoder(x)
        coords = soft_argmax_2d(logits, self.softmax_temperature)
        return logits, coords


def gaussian_heatmaps_from_points(keypoints, heatmap_size, sigma):
    batch_size, num_keypoints, _ = keypoints.shape
    device = keypoints.device
    dtype = keypoints.dtype
    ys = torch.linspace(0.0, 1.0, heatmap_size, device=device, dtype=dtype)
    xs = torch.linspace(0.0, 1.0, heatmap_size, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    yy = yy.view(1, 1, heatmap_size, heatmap_size)
    xx = xx.view(1, 1, heatmap_size, heatmap_size)
    points_x = keypoints[..., 0].view(batch_size, num_keypoints, 1, 1)
    points_y = keypoints[..., 1].view(batch_size, num_keypoints, 1, 1)
    sigma_norm = sigma / max(heatmap_size - 1, 1)
    dist2 = (xx - points_x) ** 2 + (yy - points_y) ** 2
    return torch.exp(-0.5 * dist2 / max(sigma_norm ** 2, 1e-12))


def soft_argmax_2d(logits, temperature=0.1):
    batch_size, num_keypoints, height, width = logits.shape
    scaled_logits = logits.reshape(batch_size, num_keypoints, -1) / max(float(temperature), 1e-6)
    probs = torch.softmax(scaled_logits, dim=-1)
    ys = torch.linspace(0.0, 1.0, height, device=logits.device, dtype=logits.dtype)
    xs = torch.linspace(0.0, 1.0, width, device=logits.device, dtype=logits.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xx = xx.reshape(1, 1, -1)
    yy = yy.reshape(1, 1, -1)
    exp_x = torch.sum(probs * xx, dim=-1)
    exp_y = torch.sum(probs * yy, dim=-1)
    return torch.stack([exp_x, exp_y], dim=-1)


def pixel_rmse(pred, target, size):
    pred = pred.reshape(pred.shape[0], -1, 2)
    target = target.reshape(target.shape[0], -1, 2)
    error = (pred - target) * size[:, None, :]
    return torch.sqrt((error * error).mean()).item()

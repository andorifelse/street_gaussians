#!/usr/bin/env python3
"""Compare the 3-camera and 5-camera 002 checkpoints on shared views."""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.argv = [sys.argv[0], "--config", str(PROJECT / "configs/example/waymo_train_002.yaml")]

from lib.utils.loss_utils import psnr, ssim
from lib.utils.lpipsPyTorch.modules.lpips import LPIPS

EXPERIMENTS = {
    "3-view": PROJECT / "output/waymo_full_exp/waymo_train_002_repro",
    "5-view": PROJECT / "output/waymo_full_exp/waymo_train_002_all_views",
}
CAMERAS = (0, 1, 2)
CAMERA_NAMES = {0: "Front", 1: "Front-left", 2: "Front-right"}
FRAMES = tuple(range(98, 199))
CONTACT_FRAMES = (98, 148, 198)
OUTPUT = PROJECT / "output/waymo_full_exp/view_count_comparison_002"


def read_image(path):
    image = np.array(Image.open(path).convert("RGB"), dtype=np.uint8, copy=True)
    tensor = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)
    return image, tensor


def save_contact_sheet(frame, output_dir):
    panel_width = 640
    panel_height = 426
    header_height = 44
    row_label_height = 30
    columns = ("3-view render", "5-view render", "Ground truth", "3-view vs 5-view | RGB difference x4")
    labels = [f"Camera {camera} - {CAMERA_NAMES[camera]}" for camera in CAMERAS]
    canvas = np.full(
        (header_height + (row_label_height + panel_height) * len(CAMERAS),
         panel_width * len(columns), 3),
        24, dtype=np.uint8,
    )
    for column, title in enumerate(columns):
        cv2.putText(canvas, title, (column * panel_width + 12, 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (242, 242, 242), 1, cv2.LINE_AA)

    for row, camera in enumerate(CAMERAS):
        stem = f"{frame:06d}_{camera}"
        folder3 = EXPERIMENTS["3-view"] / "train/ours_50000"
        folder5 = EXPERIMENTS["5-view"] / "train/ours_50000"
        image3 = cv2.imread(str(folder3 / f"{stem}_rgb.png"))
        image5 = cv2.imread(str(folder5 / f"{stem}_rgb.png"))
        gt = cv2.imread(str(folder3 / f"{stem}_gt.png"))
        if image3 is None or image5 is None or gt is None:
            raise FileNotFoundError(f"Missing contact-sheet input for frame {frame}, camera {camera}")

        difference = np.max(cv2.absdiff(image3, image5), axis=2).astype(np.uint16)
        difference = cv2.applyColorMap(
            np.clip(difference * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO
        )
        images = (image3, image5, gt, difference)
        top = header_height + row * (row_label_height + panel_height) + row_label_height
        cv2.putText(canvas, f"Frame {frame:06d} | {labels[row]}", (12, top - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (210, 215, 220), 1, cv2.LINE_AA)
        for column, image in enumerate(images):
            resized = cv2.resize(image, (panel_width, panel_height), interpolation=cv2.INTER_AREA)
            canvas[top:top + panel_height, column * panel_width:(column + 1) * panel_width] = resized

    output_path = output_dir / f"frame_{frame:06d}_camera_comparison.png"
    if not cv2.imwrite(str(output_path), canvas):
        raise IOError(output_path)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Run this comparison in the street-gaussian CUDA environment.")
    device = torch.device("cuda")
    torch.set_grad_enabled(False)
    lpips_model = LPIPS(net_type="alex", version="0.1").to(device).eval()
    rows = []

    for camera in CAMERAS:
        for frame in tqdm(FRAMES, desc=f"Camera {camera}", mininterval=5):
            stem = f"{frame:06d}_{camera}"
            views = {}
            ground_truth = None
            for model_name, model_path in EXPERIMENTS.items():
                folder = model_path / "train/ours_50000"
                render_rgb, render = read_image(folder / f"{stem}_rgb.png")
                gt_rgb, gt = read_image(folder / f"{stem}_gt.png")
                if ground_truth is None:
                    ground_truth = gt_rgb
                elif not np.array_equal(ground_truth, gt_rgb):
                    raise ValueError(f"Ground truth differs between runs at {stem}")
                views[model_name] = (render_rgb, render.to(device), gt.to(device))

            baseline_rgb, baseline, gt = views["3-view"]
            five_rgb, five, _ = views["5-view"]
            if baseline.shape != five.shape:
                raise ValueError(f"Render resolutions differ at {stem}: {baseline.shape}, {five.shape}")

            lpips3 = lpips_model(baseline.unsqueeze(0), gt.unsqueeze(0)).item()
            lpips5 = lpips_model(five.unsqueeze(0), gt.unsqueeze(0)).item()
            rows.append({
                "frame": frame,
                "camera_id": camera,
                "camera": CAMERA_NAMES[camera],
                "width": int(baseline.shape[2]),
                "height": int(baseline.shape[1]),
                "3view_psnr_db": psnr(baseline, gt).item(),
                "5view_psnr_db": psnr(five, gt).item(),
                "3view_ssim": ssim(baseline.unsqueeze(0), gt.unsqueeze(0)).item(),
                "5view_ssim": ssim(five.unsqueeze(0), gt.unsqueeze(0)).item(),
                "3view_lpips_alex": lpips3,
                "5view_lpips_alex": lpips5,
                "3view_mae": float(np.abs(baseline_rgb.astype(np.float32) - ground_truth).mean() / 255),
                "5view_mae": float(np.abs(five_rgb.astype(np.float32) - ground_truth).mean() / 255),
            })

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "per_view_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def summarize(selection):
        selected = [row for row in rows if selection(row)]
        result = {"images": len(selected)}
        for key in ("psnr_db", "ssim", "lpips_alex", "mae"):
            value3 = float(np.mean([row[f"3view_{key}"] for row in selected]))
            value5 = float(np.mean([row[f"5view_{key}"] for row in selected]))
            result[key] = {"3-view": value3, "5-view": value5, "5v_minus_3v": value5 - value3}
        return result

    report = {
        "comparison": "3-view checkpoint vs 5-view checkpoint",
        "checkpoint_iteration": 50000,
        "shared_frames_inclusive": [FRAMES[0], FRAMES[-1]],
        "num_frames": len(FRAMES),
        "camera_ids": list(CAMERAS),
        "camera_names": CAMERA_NAMES,
        "images_compared": len(rows),
        "lpips_input_range": [0, 1],
        "split": "Training views. Both source configs use split_train=1, so these are in-sample reconstruction metrics.",
        "overall": summarize(lambda row: True),
        "by_camera": {
            CAMERA_NAMES[camera]: summarize(lambda row, camera=camera: row["camera_id"] == camera)
            for camera in CAMERAS
        },
        "metric_direction": {
            "psnr_db": "higher is better",
            "ssim": "higher is better",
            "lpips_alex": "lower is better",
            "mae": "lower is better",
        },
    }
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

    markdown = [
        "# Waymo 002 view-count comparison",
        "",
        "Both checkpoints are evaluated on frames 98-198 from cameras 0, 1, and 2.",
        "These are training views because both source configurations use split_train=1.",
        "",
        "| Scope | Images | Model | PSNR (dB) | SSIM | LPIPS Alex | MAE |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    scopes = [("All shared views", report["overall"])] + list(report["by_camera"].items())
    for scope, summary in scopes:
        for model in ("3-view", "5-view"):
            markdown.append(
                f"| {scope} | {summary['images']} | {model} | "
                f"{summary['psnr_db'][model]:.4f} | {summary['ssim'][model]:.6f} | "
                f"{summary['lpips_alex'][model]:.6f} | {summary['mae'][model]:.6f} |"
            )
    markdown.extend(["", "Per-image values are in per_view_metrics.csv.", ""])
    (OUTPUT / "summary.md").write_text("\n".join(markdown))

    for frame in CONTACT_FRAMES:
        save_contact_sheet(frame, OUTPUT)
    print(json.dumps(report["overall"], indent=2))
    print(f"Saved comparison artifacts to {OUTPUT}")


if __name__ == "__main__":
    main()

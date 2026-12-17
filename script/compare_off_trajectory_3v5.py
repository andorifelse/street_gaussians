#!/usr/bin/env python3
"""Compare 3-view and 5-view checkpoints on matched off-trajectory renders."""
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "output/off_trajectory_3v5"
FRAMES = tuple(range(98, 199))
OFFSETS = (6, 3, 1, 0, -1, -3, -6)
CONTACT_FRAMES = (98, 148, 198)
PANEL = (640, 426)


def label(offset):
    if offset == 0:
        return "0m"
    return f"{abs(offset)}m_{'left' if offset > 0 else 'right'}"


def require(condition, location):
    if not condition:
        raise ValueError(f"Missing or invalid comparison input: {location}")


def offset_records(output, offset):
    path = output / label(offset) / "cameras.json"
    return json.loads(path.read_text())


def verify_matched_views(model_roots):
    keys = ("frame", "camera_id", "offset_m", "width", "height", "timestamp_seconds",
            "front_unix_seconds", "intrinsic", "camera_to_world", "world_to_camera")
    for offset in OFFSETS:
        first, second = [offset_records(root, offset) for root in model_roots.values()]
        require(len(first) == len(second) == len(FRAMES), label(offset))
        for left, right in zip(first, second):
            require(all(left[key] == right[key] for key in keys),
                    (label(offset), left["frame"], "matched camera and timestamp"))


def summarize_proxy(output, offset):
    records = offset_records(output, offset)
    means = []
    coverage_50 = []
    coverage_95 = []
    depth_medians = []
    visible = []
    for frame, record in zip(FRAMES, records):
        require(record["frame"] == frame and record["offset_m"] == offset, (output.name, offset, frame))
        opacity = np.load(output / label(offset) / "opacity" / f"{frame:06d}.npy")
        depth = np.load(output / label(offset) / "depth" / f"{frame:06d}.npy")
        means.append(float(opacity.mean()))
        coverage_50.append(float((opacity > 0.5).mean()))
        coverage_95.append(float((opacity > 0.95).mean()))
        valid = opacity > 0.5
        if valid.any():
            depth_medians.append(float(np.median(depth[valid] / np.maximum(opacity[valid], 1e-6))))
        visible.append(int(record["visible_gaussians"]))
    return {
        "mean_opacity": float(np.mean(means)),
        "pixel_fraction_opacity_gt_0_5": float(np.mean(coverage_50)),
        "pixel_fraction_opacity_gt_0_95": float(np.mean(coverage_95)),
        "median_expected_depth_m": float(np.median(depth_medians)),
        "visible_gaussians_mean": float(np.mean(visible)),
    }


def comparison_sheet(frame, destination):
    columns = ("3-view RGB", "5-view RGB", "Max absolute RGB difference (x4)")
    header = 44
    row_header = 32
    width, height = PANEL
    canvas = np.full(
        (header + len(OFFSETS) * (row_header + height), width * 3, 3),
        24, dtype=np.uint8,
    )
    for col, title in enumerate(columns):
        cv2.putText(canvas, title, (col * width + 12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (242, 242, 242), 1, cv2.LINE_AA)

    for row, offset in enumerate(OFFSETS):
        offset_name = label(offset)
        folder3 = ROOT / "3_view" / offset_name / "rgb"
        folder5 = ROOT / "5_view" / offset_name / "rgb"
        name = f"{frame:06d}.png"
        image3 = cv2.imread(str(folder3 / name))
        image5 = cv2.imread(str(folder5 / name))
        require(image3 is not None and image5 is not None, (offset_name, frame))
        difference = np.max(cv2.absdiff(image3, image5), axis=2).astype(np.uint16)
        difference = np.clip(difference * 4, 0, 255).astype(np.uint8)
        difference = cv2.applyColorMap(difference, cv2.COLORMAP_TURBO)
        images = (image3, image5, difference)
        top = header + row * (row_header + height) + row_header
        cv2.putText(canvas, f"Frame {frame:06d} | offset {offset:+d} m "
                    f"({'left' if offset > 0 else 'right' if offset < 0 else 'center'})",
                    (12, top - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.54,
                    (210, 215, 220), 1, cv2.LINE_AA)
        for col, image in enumerate(images):
            resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            canvas[top:top + height, col * width:(col + 1) * width] = resized
    path = destination / f"frame_{frame:06d}_offset_comparison.png"
    require(cv2.imwrite(str(path), canvas), path)


def main():
    output = ROOT / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    model_roots = {name: ROOT / name for name in ("3_view", "5_view")}
    for model_root in model_roots.values():
        manifest = json.loads((model_root / "frames.json").read_text())
        require(manifest["frames"] == list(FRAMES) and manifest["offsets_m"] == [0, 1, -1, 3, -3, 6, -6],
                manifest)
        require(manifest["positive_direction"] == "ego +Y left", manifest)
    verify_matched_views(model_roots)

    per_frame = []
    for offset in OFFSETS:
        for frame in tqdm(FRAMES, desc=f"Compare {label(offset)}", mininterval=5):
            path3 = model_roots["3_view"] / label(offset) / "rgb" / f"{frame:06d}.png"
            path5 = model_roots["5_view"] / label(offset) / "rgb" / f"{frame:06d}.png"
            image3 = cv2.imread(str(path3))
            image5 = cv2.imread(str(path5))
            require(image3 is not None and image5 is not None and image3.shape == image5.shape,
                    (path3, path5))
            difference = cv2.absdiff(image3, image5).astype(np.float32) / 255.0
            mse = float(np.mean(difference ** 2))
            per_frame.append({
                "frame": frame,
                "offset_m": offset,
                "offset": label(offset),
                "3v_vs_5v_rgb_mae": float(difference.mean()),
                "3v_vs_5v_rgb_psnr_db": 99.0 if mse == 0 else 10 * math.log10(1 / mse),
                "3v_vs_5v_rgb_rmse": math.sqrt(mse),
            })

    with (output / "per_frame_model_difference.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_frame[0]))
        writer.writeheader()
        writer.writerows(per_frame)

    offsets_summary = {}
    for offset in OFFSETS:
        rows = [row for row in per_frame if row["offset_m"] == offset]
        offsets_summary[label(offset)] = {
            "frames": len(rows),
            "3v_vs_5v_rgb_mae_mean": float(np.mean([row["3v_vs_5v_rgb_mae"] for row in rows])),
            "3v_vs_5v_rgb_psnr_db_mean": float(np.mean([row["3v_vs_5v_rgb_psnr_db"] for row in rows])),
            "3v_vs_5v_rgb_rmse_mean": float(np.mean([row["3v_vs_5v_rgb_rmse"] for row in rows])),
            "3_view_render_support": summarize_proxy(model_roots["3_view"], offset),
            "5_view_render_support": summarize_proxy(model_roots["5_view"], offset),
        }
    zero_metrics_path = PROJECT / "output/waymo_full_exp/view_count_comparison_002/summary.json"
    zero_metrics = json.loads(zero_metrics_path.read_text())["by_camera"]["Front"]
    report = {
        "question": "How do the 3-view and 5-view checkpoints behave on matched lateral off-trajectory camera poses?",
        "checkpoint_iteration": 50000,
        "frames_inclusive": [FRAMES[0], FRAMES[-1]],
        "camera": "FRONT",
        "offsets_m": [0, 1, -1, 3, -3, 6, -6],
        "positive_lateral_direction": "ego +Y left",
        "ground_truth_available": "Only at 0 m. Non-zero offsets have no captured GT in this dataset.",
        "zero_offset_front_gt_metrics": zero_metrics,
        "nonzero_metric_interpretation": (
            "RGB MAE, RMSE and PSNR compare the two model predictions to each other. "
            "They measure model disagreement, not accuracy against GT. Opacity coverage, "
            "visible Gaussian count and expected depth are render-support proxies."
        ),
        "per_offset": offsets_summary,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    markdown = [
        "# Waymo 002 off-trajectory comparison",
        "",
        "Matched checkpoints use the same 98-198 frame interval and FRONT camera ego path.",
        "Positive offsets follow vehicle +Y, which is the left side.",
        "Non-zero shifts have no captured GT. RGB MAE/PSNR below compare model outputs to each other,",
        "while opacity and visible-Gaussian values describe renderer support.",
        "",
        "At 0 m, the front-camera training-view GT metrics are linked to the direct view-count comparison.",
        f"PSNR {zero_metrics['psnr_db']['3-view']:.3f} vs {zero_metrics['psnr_db']['5-view']:.3f} dB, "
        f"SSIM {zero_metrics['ssim']['3-view']:.4f} vs {zero_metrics['ssim']['5-view']:.4f}.",
        "",
        "| Lateral offset | Model RGB MAE | Model RGB PSNR (dB) | 3-view opacity >0.5 | 5-view opacity >0.5 | Visible Gaussians 3-view / 5-view |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for offset in OFFSETS:
        item = offsets_summary[label(offset)]
        markdown.append(
            f"| {offset:+d} m | {item['3v_vs_5v_rgb_mae_mean']:.5f} | "
            f"{item['3v_vs_5v_rgb_psnr_db_mean']:.2f} | "
            f"{item['3_view_render_support']['pixel_fraction_opacity_gt_0_5']:.3f} | "
            f"{item['5_view_render_support']['pixel_fraction_opacity_gt_0_5']:.3f} | "
            f"{item['3_view_render_support']['visible_gaussians_mean']:.0f} / "
            f"{item['5_view_render_support']['visible_gaussians_mean']:.0f} |"
        )
    markdown.extend([
        "",
        "RGB disagreement is a model-to-model distance, not a quality score.",
        "Per-frame values are in per_frame_model_difference.csv.",
        "",
    ])
    (output / "summary.md").write_text("\n".join(markdown))
    for frame in CONTACT_FRAMES:
        comparison_sheet(frame, output)
    print(json.dumps(offsets_summary, indent=2))
    print(f"Saved off-trajectory comparison to {output}")


if __name__ == "__main__":
    main()

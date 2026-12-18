#!/usr/bin/env python3
"""Score the 002 supervision ablations and baselines on aligned RGB PNGs."""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "output/waymo_full_exp"
OUTPUT = RUNS / "supervision_comparison_002"
MODELS = {
    "three_50000": ("waymo_train_002_repro", 50000),
    "five_50000": ("waymo_train_002_all_views", 50000),
    "five_83333": ("waymo_train_002_all_views_83333", 83333),
    "five_83333_densify": ("waymo_train_002_all_views_83333_densify", 83333),
}
METRICS = ("psnr_db", "ssim", "lpips_alex", "mae")
FRAMES = range(98, 199)
CAMERA_NAMES = ("正前", "左前", "右前", "左侧", "右侧")


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_view(item):
    camera, frame = item
    name = f"{frame:06d}_{camera}"
    renders = {}
    gt = None
    for key, (run, step) in MODELS.items():
        if key == "three_50000" and camera >= 3:
            continue
        folder = RUNS / run / f"train/ours_{step}"
        truth = read_image(folder / f"{name}_gt.png")
        if gt is None:
            gt = truth
        elif not np.array_equal(gt, truth):
            raise ValueError(f"Ground truth differs for {key}, {name}")
        rgb = read_image(folder / f"{name}_rgb.png")
        if rgb.shape != gt.shape:
            raise ValueError(f"Render size differs for {key}, {name}")
        renders[key] = rgb
    return camera, frame, gt, renders


def check_cameras():
    common = {}
    for key, (run, _) in MODELS.items():
        records = json.loads((RUNS / run / "cameras.json").read_text())
        expected = 303 if key == "three_50000" else 505
        by_name = {entry["img_name"]: entry for entry in records}
        assert len(records) == len(by_name) == expected
        for name, entry in by_name.items():
            pose = {attr: value for attr, value in entry.items() if attr != "id"}
            if name in common and common[name] != pose:
                raise ValueError(f"Camera differs for {key}, {name}")
            common[name] = pose


def to_tensor(image, device):
    return torch.from_numpy(image).to(device).permute(2, 0, 1).contiguous().float().div_(255)


def get_metrics(pred, gt, lpips, device):
    from lib.utils.loss_utils import psnr, ssim

    tensor = to_tensor(pred, device)
    return {
        "psnr_db": psnr(tensor, gt).item(),
        "ssim": ssim(tensor, gt).item(),
        "lpips_alex": lpips(tensor[None], gt[None]).item(),
        "mae": (tensor - gt).abs().mean().item(),
    }


def summarize(rows, model, cameras):
    selected = [row for row in rows if row["model"] == model and row["camera"] in cameras]
    assert len(selected) == len(FRAMES) * len(cameras)
    return {"images": len(selected), **{k: float(np.mean([row[k] for row in selected])) for k in METRICS}}


def checkpoint_point_counts():
    counts = {}
    for key, (run, step) in MODELS.items():
        path = RUNS / run / f"trained_model/iteration_{step}.pth"
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if state["iter"] != step:
            raise ValueError(f"Wrong iteration in {path}")
        counts[key] = {"background": len(state["background"]["xyz"]),
                       "actors": sum(len(value["xyz"]) for name, value in state.items()
                                     if name.startswith("obj_"))}
    return counts


def write_report(rows):
    scopes = {"shared": (0, 1, 2), "side": (3, 4), "all_five": (0, 1, 2, 3, 4)}
    scopes.update({f"camera_{cam}": (cam,) for cam in range(5)})
    results = {}
    for scope, cameras in scopes.items():
        values = results[scope] = {}
        for model in MODELS:
            if model == "three_50000" and max(cameras) >= 3:
                continue
            values[model] = summarize(rows, model, cameras)

    shared = results["shared"]
    delta_pairs = [
        ("仅增加监督 − 原五视角", "five_83333", "five_50000"),
        ("额外延长增密 − 仅增加监督", "five_83333_densify", "five_83333"),
        ("仅增加监督 − 原三视角", "five_83333", "three_50000"),
        ("增加监督并增密 − 原三视角", "five_83333_densify", "three_50000"),
    ]
    changes = {
        title: {k: shared[new][k] - shared[old][k] for k in METRICS}
        for title, new, old in delta_pairs if new in shared and old in shared
    }
    point_counts = checkpoint_point_counts()
    payload = {"frames_inclusive": [98, 198], "models": MODELS, "lpips_input_range": [0, 1],
               "checkpoint_point_counts": point_counts,
               "scores": results, "shared_deltas": changes}
    (OUTPUT / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    names = dict(zip(MODELS, ("原三视角 50k", "原五视角 50k", "五视角 83,333",
                             "五视角 83,333，延长增密")))
    scope_names = {"shared": "共同三路", "side": "两路侧向", "all_five": "全部五路"}
    scope_names.update({f"camera_{cam}": name for cam, name in enumerate(CAMERA_NAMES)})
    report = [
        "# Waymo 002 增加监督次数与延长增密",
        "",
        "第 98–198 帧。共同三路均使用同一份相机位姿和逐像素一致的 GT。",
        "按图平均 PSNR、SSIM、Alex LPIPS 和 [0,1] RGB MAE。所有图片均为训练视角。",
        f"训练步数、增密和学习率设置见[实验记录]({'../' if OUTPUT.name == 'supervision_only' else ''}experiment.md)。",
        "",
        "| 评分范围 | 模型 | 图片 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MAE ↓ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for scope, values in results.items():
        for key, stats in values.items():
            scores = " | ".join(f"{stats[k]:.5f}" for k in METRICS)
            report.append(f"| {scope_names[scope]} | {names[key]} | {stats['images']} | {scores} |")
    report.extend(["", "## 共同三路差值", "",
                   "| 比较 | PSNR | SSIM | LPIPS | MAE |",
                   "|---|---:|---:|---:|---:|"])
    for title, values in changes.items():
        scores = " | ".join(f"{values[k]:+.5f}" for k in METRICS)
        report.append(f"| {title} | {scores} |")
    initial_gap = shared["three_50000"]["psnr_db"] - shared["five_50000"]["psnr_db"]
    gain = shared["five_83333"]["psnr_db"] - shared["five_50000"]["psnr_db"]
    report.extend(["",
                   f"原五视角与原三视角的 PSNR 差距为 {initial_gap:.3f} dB。"
                   f"增加到 83,333 步的变化为 {gain:+.3f} dB。"])
    if initial_gap > 0:
        report.append(f"增加监督后追回原 PSNR 差距的 {gain / initial_gap:.1%}。")
    if "five_83333_densify" in shared:
        effect = shared["five_83333_densify"]["psnr_db"] - shared["five_83333"]["psnr_db"]
        report.append(f"额外延长增密的变化为 {effect:+.3f} dB。")
        if initial_gap > 0:
            report.append(f"同时延长增密后追回原 PSNR 差距的 {(gain + effect) / initial_gap:.1%}。")
    report.extend(["", "## 最终权重中的高斯点数", "", "| 模型 | 背景 | 动态物体 |", "|---|---:|---:|"])
    for key, counts in point_counts.items():
        report.append(f"| {names[key]} | {counts['background']:,} | {counts['actors']:,} |")
    (OUTPUT / "summary.md").write_text("\n".join(report) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--supervision-only", action="store_true",
                        help="Score the completed supervision run with both 50k baselines.")
    args = parser.parse_args()
    global OUTPUT
    if args.supervision_only:
        del MODELS["five_83333_densify"]
        OUTPUT = OUTPUT / "supervision_only"
    sys.path.insert(0, str(ROOT))
    sys.argv = [sys.argv[0], "--config", str(ROOT / "configs/example/waymo_train_002.yaml"),
                "gpus", "[-1]", "mode", "evaluate"]
    from lib.utils.lpipsPyTorch import LPIPS

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    cv2.setNumThreads(1)
    check_cameras()
    device = torch.device(args.device)
    lpips = LPIPS(net_type="alex", version="0.1").to(device).eval()
    rows = []
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for camera in range(5):
            # Read in small batches so decoded full-resolution frames stay bounded in RAM.
            for start in tqdm(range(FRAMES.start, FRAMES.stop, 8), desc=f"Camera {camera}"):
                batch = ((camera, frame) for frame in range(start, min(start + 8, FRAMES.stop)))
                for cam, frame, truth, renders in pool.map(read_view, batch):
                    gt = to_tensor(truth, device)
                    for model, rgb in renders.items():
                        values = get_metrics(rgb, gt, lpips, device)
                        if not all(np.isfinite(list(values.values()))):
                            raise ValueError(f"Nonfinite score for {model}, camera {cam}, frame {frame}")
                        rows.append({"model": model, "camera": cam, "frame": frame, **values})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "per_view_metrics.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_report(rows)
    print(f"Scored {len(rows)} renders. Results in {OUTPUT}")


if __name__ == "__main__":
    main()

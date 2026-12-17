#!/usr/bin/env python3
"""Join the five synchronized camera videos from both 002 experiments."""
import argparse
import os
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
EXPERIMENTS = (
    "waymo_train_002_all_views",
    "waymo_train_002_all_views_050_190",
)
CAMERA_ORDER = (3, 1, 0, 2, 4)
VIDEO_KINDS = (
    "color",
    "color_gt",
    "color_bkgd",
    "color_obj",
    "acc_obj",
    "depth",
)


def inspect(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video {path}")
    details = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": capture.get(cv2.CAP_PROP_FPS),
        "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    return details


def join_kind(source, destination, kind):
    paths = [source / f"{kind}_{camera}.mp4" for camera in CAMERA_ORDER]
    details = [inspect(path) for path in paths]
    fps = details[0]["fps"]
    count = details[0]["frames"]
    if not fps or not count:
        raise RuntimeError(f"Invalid source video metadata for {kind} in {source}")
    if any(item["fps"] != fps or item["frames"] != count for item in details):
        raise RuntimeError(f"Camera videos are not synchronized for {kind} in {source}")

    target_height = details[CAMERA_ORDER.index(0)]["height"]
    panel_widths = [
        int(round(item["width"] * target_height / item["height"]))
        for item in details
    ]
    output_path = destination / f"{kind}.mp4"
    temporary_path = destination / f"{kind}.partial.mp4"
    process = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{sum(panel_widths)}x{target_height}",
            "-r", f"{fps:.12g}",
            "-i", "-",
            "-an",
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-threads", "4",
            "-preset", "veryfast",
            "-crf", "15",
            str(temporary_path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    captures = [cv2.VideoCapture(str(path)) for path in paths]
    try:
        for frame_number in range(count):
            panels = []
            for capture, width in zip(captures, panel_widths):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(
                        f"Unexpected end of {kind} camera video at frame {frame_number}"
                    )
                if frame.shape[1] != width or frame.shape[0] != target_height:
                    frame = cv2.resize(
                        frame, (width, target_height), interpolation=cv2.INTER_AREA
                    )
                panels.append(frame)
            process.stdin.write(np.concatenate(panels, axis=1).tobytes())
    finally:
        for capture in captures:
            capture.release()
        if process.stdin:
            process.stdin.close()
        stderr = process.stderr.read() if process.stderr else b""
        return_code = process.wait()
        if return_code:
            raise RuntimeError(
                f"ffmpeg failed for {output_path}: {stderr.decode(errors='replace')[-2000:]}"
            )

    os.replace(temporary_path, output_path)
    result = inspect(output_path)
    if result["frames"] != count or result["fps"] != fps:
        raise RuntimeError(f"Output video verification failed for {output_path}: {result}")
    print(f"{output_path}: {count} frames, {fps:g} fps, "
          f"{sum(panel_widths)}x{target_height}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", type=Path, default=PROJECT,
        help="Street Gaussians project directory",
    )
    args = parser.parse_args()
    project = args.project.resolve()
    cv2.setNumThreads(2)

    for experiment in EXPERIMENTS:
        source = project / "output/waymo_full_exp" / experiment / "trajectory_5/ours_50000"
        destination = project / "output/waymo_full_exp" / experiment / "trajectory5/ours_50000"
        if not source.is_dir():
            raise FileNotFoundError(source)
        destination.mkdir(parents=True, exist_ok=True)
        for kind in VIDEO_KINDS:
            join_kind(source, destination, kind)


if __name__ == "__main__":
    main()

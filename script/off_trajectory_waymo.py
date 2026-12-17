#!/usr/bin/env python3
"""Render the 002 checkpoint along seven ego-local lateral trajectories."""
import argparse
import copy
import json
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
MODEL = PROJECT / "output/waymo_full_exp/waymo_train_002_repro"
CONFIG = MODEL / "configs/config_000000.yaml"
DATASET = Path("/home/wzc/nas/home/dataset/Waymo_processed/002")
BASELINE = MODEL / "train/ours_50000"
OFFSETS = (0, 1, -1, 3, -3, 6, -6)
FRAMES = list(range(98, 199))


def label(d):
    return f"{abs(d)}m_{'left' if d > 0 else 'right'}" if d else "0m"


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def save_frame(folder, name, rgb, depth, opacity):
    if not cv2.imwrite(str(folder / "rgb" / f"{name}.png"), rgb[:, :, ::-1],
                       [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise IOError(name)
    np.save(folder / "depth" / f"{name}.npy", depth)
    np.save(folder / "opacity" / f"{name}.npy", opacity)


def shifted_camera(source, ego, mount, d):
    # Keep Camera.ego_pose as the actor reference used by parse_camera().
    # Only the observation pose changes. Always start from the original float64 pose.
    shift = np.eye(4)
    shift[1, 3] = d
    observer = ego @ shift
    cam = copy.copy(source)
    cam.set_extrinsic(observer @ mount)
    c2w = cam.get_extrinsic()
    np.testing.assert_allclose(c2w[:3, :3], source.get_extrinsic()[:3, :3], atol=1e-12, rtol=0)
    delta = ego[:3, :3].T @ (c2w[:3, 3] - source.get_extrinsic()[:3, 3])
    np.testing.assert_allclose(delta, [0, d, 0], atol=1e-10, rtol=0)
    return cam, observer, c2w


def actors(model):
    # parse_camera broadcasts each object's rigid transform over all its Gaussians.
    if not model.graph_obj_list:
        return {}
    return {key: tensor.cpu().numpy() for key, tensor in
            (("rotation", model.obj_rots), ("translation", model.obj_trans))}


def render(output, config_path):
    import torch
    sys.path.insert(0, str(PROJECT))
    old_argv = sys.argv
    # lib.config parses arguments on import.
    sys.argv = [old_argv[0], "--config", str(config_path), "mode", "evaluate", "loaded_iter", "50000"]
    try:
        from lib.config import cfg
    finally:
        sys.argv = old_argv
    from lib.datasets.dataset import Dataset
    from lib.models.scene import Scene
    from lib.models.street_gaussian_model import StreetGaussianModel
    from lib.models.street_gaussian_renderer import StreetGaussianRenderer
    from lib.utils.general_utils import safe_state
    from lib.utils.waymo_utils import load_camera_info

    model_path = Path(cfg.model_path).resolve()
    source_path = Path(cfg.source_path).resolve()
    if (source_path != DATASET or cfg.data.selected_frames != [98, 198]
            or 0 not in cfg.data.cameras):
        raise ValueError("Expected the trained Waymo 002 configuration")
    checkpoint = Path(cfg.trained_model_dir) / "iteration_50000.pth"
    colmap_points = model_path / "colmap/triangulated/sparse/model/points3D.bin"
    for path in (checkpoint, colmap_points):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Expected an existing trained model artifact: {path}")
    safe_state(False)
    torch.set_num_threads(4)
    timestamps = json.loads((DATASET / "timestamps.json").read_text())
    _, mounts, _, poses = load_camera_info(str(source_path))
    mount = mounts[0]
    if mount[1, 0] > -0.99 or mount[0, 2] < 0.99:
        raise ValueError("Expected FRONT optical right = ego -Y, forward = ego +X")
    with torch.no_grad(), ThreadPoolExecutor(max_workers=4) as pool:
        # Keep this experiment's full camera metadata, time origin and optimized tracks.
        dataset = Dataset()
        model = StreetGaussianModel(dataset.scene_info.metadata)
        scene = Scene(gaussians=model, dataset=dataset)
        renderer = StreetGaussianRenderer()
        cameras = sorted((c for c in scene.getTrainCameras() + scene.getTestCameras()
                          if c.meta["cam"] == 0), key=lambda c: c.meta["frame"])
        if [c.meta["frame"] for c in cameras] != FRAMES:
            raise ValueError("Missing or duplicated FRONT frames")
        records = {d: [] for d in OFFSETS}
        for d in OFFSETS:
            for kind in ("rgb", "depth", "opacity"):
                (output / label(d) / kind).mkdir(exist_ok=True, parents=True)
        pending = deque()
        for source in tqdm(cameras, desc="FRONT x 7", mininterval=3):
            frame = int(source.meta["frame"])
            name = f"{frame:06d}"
            ego = poses[0, frame]
            np.testing.assert_allclose(source.get_extrinsic(), ego @ mount, atol=1e-10, rtol=0)
            reference = renderer.render(source, model)
            original_actors = actors(model)
            actor_ids = list(model.graph_obj_list)
            for d in OFFSETS:
                cam, observer, c2w = shifted_camera(source, ego, mount, d)
                result = renderer.render(cam, model)
                if actor_ids != model.graph_obj_list or any(
                        not np.array_equal(original_actors[k], v) for k, v in actors(model).items()):
                    raise ValueError(f"Dynamic poses changed at {frame}, {d}")
                if d == 0:
                    for key in ("rgb", "depth", "acc"):
                        torch.testing.assert_close(result[key], reference[key], rtol=0, atol=0)
                # Match torchvision.utils.save_image's round-to-nearest convention.
                rgb = result["rgb"].mul(255).add_(0.5).clamp_(0, 255).byte().permute(1, 2, 0).cpu().numpy()
                if d == 0:
                    baseline = cv2.imread(str(model_path / "train/ours_50000" / f"{name}_0_rgb.png"))
                    if baseline is None or not np.array_equal(baseline, rgb[:, :, ::-1]):
                        raise ValueError(f"RGB differs from archived render at {frame}")
                depth = result["depth"][0].cpu().numpy()
                opacity = result["acc"][0].cpu().numpy()
                pending.append(pool.submit(save_frame, output / label(d), name, rgb, depth, opacity))
                if len(pending) >= 12:
                    pending.popleft().result()
                records[d].append(dict(
                    frame=frame, camera_id=0, offset_m=d, width=cam.image_width, height=cam.image_height,
                    timestamp_seconds=float(cam.meta["timestamp"]),
                    front_unix_seconds=timestamps["FRONT"][name], frame_unix_seconds=timestamps["FRAME"][name],
                    intrinsic=cam.get_intrinsic().tolist(), camera_to_ego=mount.tolist(),
                    original_ego_to_world=ego.tolist(), ego_to_world=observer.tolist(),
                    camera_to_world=c2w.tolist(), world_to_camera=np.linalg.inv(c2w).tolist(),
                    renderer_center=cam.camera_center.cpu().tolist(), actors=actor_ids))
                records[d][-1]["visible_gaussians"] = int(result["visibility_filter"].sum().item())
                records[d][-1]["mean_opacity"] = float(result["acc"].mean().item())
            if frame == FRAMES[0]:
                print("First frame passed original RGB, depth, opacity, actors and all offsets", flush=True)
        for future in pending:
            future.result()
        for d in OFFSETS:
            dump(output / label(d) / "cameras.json", records[d])
        dump(output / "frames.json", dict(
            dataset=str(source_path), config=str(config_path), model=str(model_path),
            checkpoint=str(checkpoint),
            iteration=scene.loaded_iter, frames=FRAMES, camera="FRONT", offsets_m=OFFSETS,
            positive_direction="ego +Y left", zero_exact_float_channels=["rgb", "depth", "acc"],
            actor_world_transforms_equal=True, torch_version=str(torch.__version__),
            gpu=torch.cuda.get_device_name()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "output/off_trajectory_002")
    parser.add_argument("--config", type=Path, default=CONFIG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--render-only", action="store_true")
    mode.add_argument("--media-only", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    os.chdir(PROJECT)
    cv2.setNumThreads(1)
    if not (args.media_only or args.verify_only):
        render(output, args.config.resolve())
    if not args.render_only:
        from off_trajectory_media import process
        process(output, build=not args.verify_only)
    print("Done", output)


if __name__ == "__main__":
    main()

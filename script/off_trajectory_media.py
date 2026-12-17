"""CPU-only output verification, calibrated previews and synchronized comparisons."""
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from tqdm import tqdm

from off_trajectory_waymo import BASELINE, DATASET, FRAMES, OFFSETS, dump, label

ORDER = sorted(OFFSETS, reverse=True)
FPS = 10
DEPTH_MAX = 80.0
SIZE = (1600, 1066)
PANEL = (544, 362)
STRIP = (PANEL[0] * 7, PANEL[1] + 40)
KEYFRAMES = (98, 148, 198)
KINDS = ("rgb", "depth", "opacity")


def require(ok, where):
    if not ok:
        raise ValueError(f"Verification failed at {where}")


def verify_poses(output):
    manifest = json.loads((output / "frames.json").read_text())
    require(manifest["frames"] == FRAMES and manifest["iteration"] == 50000, "manifest")
    stamps = json.loads((DATASET / "timestamps.json").read_text())
    pose_dir = DATASET / "ego_pose"
    center = np.mean([np.loadtxt(p)[:3, 3] for p in sorted(pose_dir.glob("??????.txt"))], axis=0)
    mount = np.loadtxt(DATASET / "extrinsics/0.txt")
    fx, fy, cx, cy = np.loadtxt(DATASET / "intrinsics/0.txt")[:4] * (SIZE[0] / 1920)
    intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    zero = json.loads((output / "0m/cameras.json").read_text())
    poses = [np.loadtxt(pose_dir / f"{f:06d}_0.txt") for f in FRAMES]
    stats = {}
    for d in OFFSETS:
        directory = output / label(d)
        records = json.loads((directory / "cameras.json").read_text())
        require([x["frame"] for x in records] == FRAMES, directory)
        for kind in KINDS:
            ext = ".png" if kind == "rgb" else ".npy"
            require(sorted(p.stem for p in (directory / kind).glob("*" + ext)) ==
                    [f"{f:06d}" for f in FRAMES], directory / kind)
        errors, centers, rotations = [], [], []
        for base, raw, row in zip(zero, poses, records):
            name = f"{row['frame']:06d}"
            ego = raw.copy()
            ego[:3, 3] -= center
            view = np.array(row["camera_to_world"])
            camera = ego @ mount
            delta = ego[:3, :3].T @ (view[:3, 3] - camera[:3, 3])
            errors.append(np.linalg.norm(delta - [0, d, 0]))
            centers.append(np.linalg.norm(view[:3, 3] - row["renderer_center"]))
            rotations.append(np.abs(view[:3, :3] - camera[:3, :3]).max())
            require(row["camera_id"] == 0 and row["offset_m"] == d and
                    (row["width"], row["height"]) == SIZE and row["actors"] == base["actors"]
                    and row["front_unix_seconds"] == stamps["FRONT"][name]
                    and row["frame_unix_seconds"] == stamps["FRAME"][name]
                    and row["timestamp_seconds"] == stamps["FRONT"][name] - stamps["FRAME"]["000098"],
                    (name, d))
            np.testing.assert_array_equal(row["intrinsic"], intrinsic)
            np.testing.assert_array_equal(row["camera_to_ego"], mount)
            np.testing.assert_allclose(row["original_ego_to_world"], ego, atol=1e-10, rtol=0)
            np.testing.assert_allclose(np.array(row["ego_to_world"]) @ mount, view, atol=1e-10, rtol=0)
            np.testing.assert_allclose(row["world_to_camera"] @ view, np.eye(4), atol=1e-10, rtol=0)
        require(max(errors) < 1e-9 and max(centers) < 1e-4 and max(rotations) < 1e-12, d)
        stats[label(d)] = dict(max_local_displacement_error_m=max(errors), max_rotation_error=max(rotations),
                               max_renderer_center_error_m=max(centers), frames=len(records))
    return dict(offsets=stats, world_center_subtracted_m=center.tolist(), K=intrinsic.tolist(),
                actor_world_transforms_equal=manifest["actor_world_transforms_equal"],
                zero_exact_float_channels=manifest["zero_exact_float_channels"])


@contextmanager
def encode(path):
    tmp = path.with_suffix(".partial.mp4")
    with imageio.get_writer(
        str(tmp), fps=FPS, codec="libx264", macro_block_size=1, pixelformat="yuv420p",
        quality=None, output_params=["-threads", "4", "-preset", "veryfast", "-crf", "15"]) as writer:
        yield writer
    tmp.replace(path)


def video(stack, path):
    return stack.enter_context(encode(path))


def png(path, bgr):
    if not cv2.imwrite(str(path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise IOError(path)


def load_view(folder, name):
    rgb = cv2.imread(str(folder / "rgb" / (name + ".png")))
    require(rgb is not None and rgb.shape == (SIZE[1], SIZE[0], 3), (folder, name))
    arrays = [np.load(folder / kind / (name + ".npy")) for kind in KINDS[1:]]
    for a in arrays:
        require(a.shape == rgb.shape[:2] and a.dtype == np.float32 and
                np.isfinite(a).all() and a.min() >= 0, (folder, name))
    depth, opacity = arrays
    require(opacity.max() <= 1.00001, (folder, name, "opacity"))
    return rgb, depth, opacity


def render_previews(output, d, build):
    folder = output / label(d)
    manifest = json.loads((output / "frames.json").read_text())
    baseline_dir = Path(manifest.get("model", BASELINE.parent.parent)) / "train/ours_50000"
    low = [np.inf, np.inf]
    high = [0., 0.]
    baseline = []
    with ExitStack() as stack:
        if build:
            writers = [video(stack, folder / f"{k}.mp4") for k in KINDS]
            for k in KINDS[1:]:
                (folder / f"{k}_visualization").mkdir(exist_ok=True)
        for frame in FRAMES:
            name = f"{frame:06d}"
            rgb, depth, opacity = load_view(folder, name)
            if d == 0:
                original = cv2.imread(str(baseline_dir / f"{name}_0_rgb.png"))
                require(original is not None, baseline_dir / f"{name}_0_rgb.png")
                diff = cv2.absdiff(original, rgb)
                baseline.append(dict(frame=frame, max_abs_rgb_error=int(diff.max()),
                                     mean_abs_rgb_error=float(diff.mean()),
                                     different_channel_values=int(np.count_nonzero(diff))))
                require(not diff.any(), name)
            for i, a in enumerate((depth, opacity)):
                low[i] = min(low[i], float(a.min()))
                high[i] = max(high[i], float(a.max()))
            dep = cv2.applyColorMap((np.clip(depth / DEPTH_MAX, 0, 1) * 255).astype(np.uint8),
                                        cv2.COLORMAP_TURBO)
            op = cv2.applyColorMap((np.clip(opacity, 0, 1) * 255).astype(np.uint8),
                                       cv2.COLORMAP_VIRIDIS)
            for kind, im in zip(KINDS[1:], (dep, op)):
                path = folder / f"{kind}_visualization" / f"{name}.png"
                if build:
                    png(path, im)
                else:
                    require(np.array_equal(im, cv2.imread(str(path))), path)
            if build:
                for w, im in zip(writers, (rgb, dep, op)):
                    w.append_data(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    if d == 0:
        dump(output / "zero_offset_verification.json", dict(
            baseline=str(baseline_dir), frames_compared=len(baseline),
            max_abs_rgb_error=max(row["max_abs_rgb_error"] for row in baseline),
            mean_abs_rgb_error=float(np.mean([
                row["mean_abs_rgb_error"] for row in baseline
            ])),
            pixel_identical=all(row["max_abs_rgb_error"] == 0 for row in baseline),
            per_frame=baseline))
    print(f"{folder.name} validated {len(FRAMES)} RGB/depth/opacity sets", flush=True)
    return dict(depth_range=[low[0], high[0]], opacity_range=[low[1], high[1]])


def titled(im, d, frame, size=PANEL):
    panel = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
    header = np.full((40, size[0], 3), (33, 26, 20), np.uint8)
    title = f"{d:+d} m   {'LEFT' if d > 0 else 'RIGHT'}" if d else "0 m   ORIGINAL"
    color = (203, 218, 102) if d > 0 else (103, 179, 255) if d < 0 else (245, 245, 245)
    cv2.putText(header, title, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)
    cv2.putText(header, f"{frame:06d}", (size[0]-93, 26), cv2.FONT_HERSHEY_SIMPLEX, .55,
                (198, 190, 180), 1, cv2.LINE_AA)
    return np.vstack([header, panel])


def compare(output, build):
    folder = output / "comparisons"
    if build:
        folder.mkdir(exist_ok=True)
        (folder / "rgb").mkdir(exist_ok=True)
    with ExitStack() as stack, ThreadPoolExecutor(7) as pool:
        if build:
            rgb_writer = video(stack, folder / "all_offsets.mp4")
            joint = video(stack, folder / "rgb_depth_opacity.mp4")
        for frame in tqdm(FRAMES, desc="Compare", mininterval=5):
            name = f"{frame:06d}"
            def read(d):
                images = []
                for sub in ("rgb", "depth_visualization", "opacity_visualization"):
                    path = output / label(d) / sub / f"{name}.png"
                    im = cv2.imread(str(path))
                    require(im is not None and im.shape == (SIZE[1], SIZE[0], 3), path)
                    images.append(im)
                return images
            views = dict(zip(ORDER, pool.map(read, ORDER)))
            path = folder / "rgb" / f"{name}.png"
            if build:
                rgb = np.hstack([titled(views[d][0], d, frame) for d in ORDER])
                rows = [rgb] + [np.hstack([cv2.resize(views[d][k], PANEL, interpolation=cv2.INTER_AREA)
                                            for d in ORDER]) for k in (1, 2)]
                combined = np.vstack(rows)
                png(path, rgb)
                rgb_writer.append_data(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
                joint.append_data(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
                if frame in KEYFRAMES:
                    large = {d: titled(views[d][0], d, frame, (960, 640)) for d in ORDER}
                    png(folder / f"{name}_all_offsets.png", np.hstack(list(large.values())))
                    png(folder / f"{name}_rgb_depth_opacity.png", combined)
                    for d in ORDER:
                        if d:
                            png(folder / f"{name}_{label(d)}_vs_0m.png", np.hstack([large[0], large[d]]))
            require(cv2.imread(str(path)).shape[:2] == STRIP[::-1], path)


def check_video(item):
    path, size = item
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
    try:
        require(cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == FPS, path)
        count = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            require(image.shape[:2] == size[::-1], path)
            count += 1
        require(count == len(FRAMES), path)
        return dict(frames=count, size=size, fps=FPS)
    finally:
        cap.release()


def process(output, build=True):
    report = verify_poses(output)
    with ThreadPoolExecutor(3) as pool:
        for d, stats in zip(OFFSETS, pool.map(lambda d: render_previews(output, d, build), OFFSETS)):
            report["offsets"][label(d)].update(stats)
    compare(output, build)
    files = {output / label(d) / f"{k}.mp4": SIZE for d in OFFSETS for k in KINDS}
    files[output / "comparisons/all_offsets.mp4"] = STRIP
    files[output / "comparisons/rgb_depth_opacity.mp4"] = (STRIP[0], STRIP[1] + 2 * PANEL[1])
    with ThreadPoolExecutor(3) as pool:
        report["videos"] = dict(zip([str(p.relative_to(output)) for p in files],
                                     pool.map(check_video, files.items())))
    report.update(visualization_depth_max_m=DEPTH_MAX, comparison_order_m=ORDER,
                  frame_sets=len(FRAMES) * len(OFFSETS), passed=True)
    dump(output / "verification.json", report)
    print(f"Verified all {report['frame_sets']} views and {len(files)} videos")

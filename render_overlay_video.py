#!/usr/bin/env python3
"""
Render per-frame hand + object meshes overlaid on the ORIGINAL frame
(full image resolution — no crop), and write an mp4.

Companion to render_mesh_video.py: same camera-space convention and
mesh inputs, but rendered at the source-frame size and alpha-composited
onto the source image. Optionally also writes per-frame full-image
silhouette masks.

Expected layout:
    <batch_dir>/
        000398/
            hand_0_optimized.obj
            object_0_optimized.obj
        000399/
            ...
    <frames_dir>/
        000398.jpg
        000399.jpg
        ...

Usage:
    python render_overlay_video.py \\
        --batch-dir  final/outputs/batch_398-463_forceps17 \\
        --frames-dir frames_398-463 \\
        [--output    overlay.mp4] \\
        [--focal-length 1430] \\
        [--fps 10] \\
        [--mesh-alpha 0.7] \\
        [--no-save-masks] \\
        [--debug-frame]
"""

import argparse
import os
import sys
from pathlib import Path

# Offscreen backend: honour env var if set, otherwise default to osmesa
if "PYOPENGL_PLATFORM" not in os.environ:
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"

# Patch OpenGL.osmesa for PyOpenGL versions missing symbols pyrender needs.
try:
    import OpenGL.osmesa as _osmesa
    _missing_constants = {
        "OSMESA_DEPTH_BITS":   0x30,
        "OSMESA_STENCIL_BITS": 0x31,
        "OSMESA_ACCUM_BITS":   0x32,
        "OSMESA_PROFILE":      0x33,
        "OSMESA_CORE_PROFILE": 0x34,
        "OSMESA_COMPAT_PROFILE": 0x35,
        "OSMESA_CONTEXT_MAJOR_VERSION": 0x36,
        "OSMESA_CONTEXT_MINOR_VERSION": 0x37,
    }
    for name, value in _missing_constants.items():
        if not hasattr(_osmesa, name):
            setattr(_osmesa, name, value)
    if not hasattr(_osmesa, "OSMesaCreateContextAttribs"):
        _osmesa.OSMesaCreateContextAttribs = _osmesa.OSMesaCreateContextExt
except Exception:
    pass

import numpy as np

try:
    import trimesh
    import pyrender
except ImportError:
    sys.exit("ERROR: run:  pip install trimesh pyrender")

try:
    import cv2
except ImportError:
    sys.exit("ERROR: run:  pip install opencv-python-headless")

# Pull in helpers shared with render_mesh_video.py (same directory).
sys.path.insert(0, str(Path(__file__).parent.resolve()))
from render_mesh_video import (  # noqa: E402
    read_frame_losses,
    draw_loss_overlay,
    get_camera_pose_topdown,
    blur_center,
)


HAND_COLOR   = np.array([0.78, 0.52, 0.26, 1.0])   # warm skin
OBJECT_COLOR = np.array([0.69, 0.72, 0.76, 1.0])   # brushed surgical steel
IMAGE_EXTS   = (".jpg", ".jpeg", ".png", ".bmp")
GRID_BG_RGBA = [0.10, 0.10, 0.14, 1.0]             # dark navy for canonical view


def collect_frame_dirs(batch_dir: Path):
    return sorted(
        d for d in batch_dir.iterdir()
        if d.is_dir() and (
            (d / "hand_0_optimized.obj").exists() or
            (d / "object_0_optimized.obj").exists()
        )
    )


def find_source_frame(stem: str, frames_dir: Path):
    for ext in IMAGE_EXTS:
        candidate = frames_dir / (stem + ext)
        if candidate.exists():
            return candidate
    return None


def load_trimesh(path: Path):
    m = trimesh.load(str(path), force="mesh")
    if not isinstance(m, trimesh.Trimesh) or len(m.vertices) == 0:
        return None
    return m


def make_pyrender_mesh(tm, base_color, metallic, roughness):
    _ = tm.vertex_normals  # ensure normals are computed
    mat = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=base_color.tolist(),
        metallicFactor=metallic,
        roughnessFactor=roughness,
        alphaMode="OPAQUE",
        doubleSided=True,
    )
    return pyrender.Mesh.from_trimesh(tm, material=mat)


def add_point_lights(scene, centroid, radius):
    r = max(radius * 3.0, 0.3)
    lights = [
        (np.array([-0.6,  0.8,  0.0]) * r + centroid, [1.00, 0.96, 0.88], 6.0),
        (np.array([ 0.8,  0.3,  0.4]) * r + centroid, [0.85, 0.90, 1.00], 2.5),
        (np.array([ 0.0, -0.4, -0.8]) * r + centroid, [1.00, 1.00, 1.00], 1.5),
    ]
    for pos, color, intensity in lights:
        pose = np.eye(4)
        pose[:3, 3] = pos
        scene.add(pyrender.PointLight(color=color, intensity=intensity), pose=pose)


# Camera-space mode: meshes are already in camera coordinates.
# Pyrender uses OpenGL convention (camera looks down -Z), so we flip XYZ.
CAM_POSE_CAMSPACE = np.diag([-1.0, -1.0, -1.0, 1.0]).astype(np.float64)


def render_meshes(trimeshes_with_mat, focal_length, width, height):
    """Render meshes in camera space at the given image size.

    Returns (rgb uint8 HxWx3, mask bool HxW). The mask is the projected
    mesh silhouette in the FULL image — no crop, no resize. We use the
    depth buffer rather than RGBA flags because some pyrender builds
    don't emit a 4-channel image.
    """
    scene = pyrender.Scene(
        bg_color=[0.0, 0.0, 0.0],
        ambient_light=[0.25, 0.25, 0.25],
    )

    all_verts = np.concatenate(
        [tm.vertices for tm, *_ in trimeshes_with_mat], axis=0)
    centroid = np.mean(all_verts, axis=0)
    radius = float(np.max(np.linalg.norm(all_verts - centroid, axis=1)))

    for tm, color, metallic, roughness in trimeshes_with_mat:
        scene.add(make_pyrender_mesh(tm, color, metallic, roughness))

    add_point_lights(scene, centroid, radius)

    camera = pyrender.IntrinsicsCamera(
        fx=focal_length, fy=focal_length,
        cx=width / 2.0, cy=height / 2.0,
        znear=0.001, zfar=100.0,
    )
    scene.add(camera, pose=CAM_POSE_CAMSPACE)

    r = pyrender.OffscreenRenderer(width, height)
    try:
        rgb, depth = r.render(scene)
    finally:
        r.delete()

    return rgb, depth > 0


def fit_ortho_camera(verts, direction, cell_w, cell_h, fill_frac):
    """Orthographic camera framed on ``verts`` so they span ~``fill_frac`` of
    the cell, centred on their centroid.

    direction:
        "front"  -> camera looks along +Z (same orientation as the overlay /
                    original frame); on-screen axes are world X (horiz), Y (vert).
        "top"    -> looks DOWN from above (-Y); axes world X (horiz), Z (vert).
        "bottom" -> looks UP from below (+Y); axes world X (horiz), Z (vert).

    Aspect is preserved (xmag/ymag == cell_w/cell_h) to avoid distortion.
    Returns (cam_pose, ortho_camera, centroid, radius).
    """
    centroid = np.mean(verts, axis=0)
    radius = float(np.max(np.linalg.norm(verts - centroid, axis=1)))
    cx, cy, cz = float(centroid[0]), float(centroid[1]), float(centroid[2])
    distance = max(1.0, radius * 3.0)

    if direction == "front":
        # Reuses the camera-space orientation of the overlay (CAM_POSE_CAMSPACE),
        # translated so the centroid is centred and the camera sits in front.
        cam_T = np.array([
            [-1.0,  0.0,  0.0, cx],
            [ 0.0, -1.0,  0.0, cy],
            [ 0.0,  0.0, -1.0, cz - distance],
            [ 0.0,  0.0,  0.0, 1.0],
        ])
        horiz_span = float(verts[:, 0].max() - verts[:, 0].min())  # X
        vert_span  = float(verts[:, 1].max() - verts[:, 1].min())  # Y
    elif direction == "top":
        cam_T = np.array([
            [-1.0, 0.0, 0.0, cx],
            [ 0.0, 0.0, 1.0, cy + distance],
            [ 0.0, 1.0, 0.0, cz],
            [ 0.0, 0.0, 0.0, 1.0],
        ])
        horiz_span = float(verts[:, 0].max() - verts[:, 0].min())  # X
        vert_span  = float(verts[:, 2].max() - verts[:, 2].min())  # Z
    else:  # "bottom"
        cam_T = np.array([
            [-1.0,  0.0,  0.0, cx],
            [ 0.0,  0.0, -1.0, cy - distance],
            [ 0.0, -1.0,  0.0, cz],
            [ 0.0,  0.0,  0.0, 1.0],
        ])
        horiz_span = float(verts[:, 0].max() - verts[:, 0].min())  # X
        vert_span  = float(verts[:, 2].max() - verts[:, 2].min())  # Z

    fill_frac = max(fill_frac, 1e-3)
    aspect = cell_w / cell_h
    need_xmag = (horiz_span / 2.0) / fill_frac
    need_ymag = (vert_span / 2.0) / fill_frac
    # Pick the smaller zoom that satisfies both axes while keeping aspect.
    ymag = max(need_ymag, need_xmag / aspect, 1e-6)
    xmag = ymag * aspect

    camera = pyrender.OrthographicCamera(
        xmag=xmag, ymag=ymag, znear=0.001, zfar=100.0)
    return cam_T, camera, centroid, radius


def _directional_light_pose(direction):
    """4x4 pose for a pyrender light that emits along world `direction`.

    pyrender lights shine along their local -Z, so we orient -Z to `direction`.
    """
    d = np.asarray(direction, dtype=float)
    n = np.linalg.norm(d)
    if n < 1e-9:
        return np.eye(4)
    z = -d / n
    up = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.99 else np.array([1.0, 0.0, 0.0])
    x = np.cross(up, z); x /= np.linalg.norm(x) + 1e-9
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = x, y, z
    return M


def render_canonical(trimeshes_with_mat, cam_pose, camera, width, height, bg_color):
    """Render the canonical (top-right) view with camera-relative 3-point
    directional lighting.

    Unlike the world-fixed point lights in render_mesh_video (which were tuned
    for the top/bottom view and flatten the hand when seen from the front), the
    lights here are derived from the camera axes, so they rake the surface and
    keep geometric detail (knuckles, finger ridges) visible from any view
    direction. Ambient is kept low so diffuse shading carries the form.
    """
    scene = pyrender.Scene(bg_color=bg_color, ambient_light=[0.12, 0.12, 0.12])
    for tm, color, metallic, roughness in trimeshes_with_mat:
        scene.add(make_pyrender_mesh(tm, color, metallic, roughness))
    scene.add(camera, pose=cam_pose)

    R = np.asarray(cam_pose)[:3, :3]
    right, up, forward = R[:, 0], R[:, 1], -R[:, 2]  # forward = viewing direction

    # (shining direction toward subject, color, intensity) built from camera axes
    setups = [
        (forward * 0.4 - up * 0.9 + right * 0.5, [1.00, 0.96, 0.88], 3.4),  # key: upper-left rake
        (forward * 0.6 - right * 0.7 - up * 0.1, [0.80, 0.86, 1.00], 1.5),  # fill: opposite side
        (-forward * 0.8 - up * 0.2,              [1.00, 1.00, 1.00], 1.1),  # rim / back
    ]
    for direction, color, intensity in setups:
        scene.add(pyrender.DirectionalLight(color=color, intensity=intensity),
                  pose=_directional_light_pose(direction))

    r = pyrender.OffscreenRenderer(width, height)
    try:
        color, _ = r.render(scene)
    finally:
        r.delete()
    return color


def composite_overlay(frame_bgr, rgb, mask, mesh_alpha):
    """Alpha-blend the rendered mesh RGB over the BGR source frame, using
    the silhouette mask as the alpha source."""
    overlay_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype(np.float32)
    a = (mask.astype(np.float32) * mesh_alpha)[..., None]
    base = frame_bgr.astype(np.float32)
    out = base * (1.0 - a) + overlay_bgr * a
    return out.clip(0, 255).astype(np.uint8)


def draw_corner_label(img, text, corner="tl"):
    """Stamp a small white-on-black label in one corner of img (in-place)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = img.shape[0] / 1100.0
    thickness = max(1, int(font_scale * 2))
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 10
    if corner == "tl":
        x, y = pad, th + pad
    elif corner == "tr":
        x, y = img.shape[1] - tw - pad, th + pad
    elif corner == "bl":
        x, y = pad, img.shape[0] - pad
    else:  # br
        x, y = img.shape[1] - tw - pad, img.shape[0] - pad
    cv2.putText(img, text, (x, y), font, font_scale,
                (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, font_scale,
                (255, 255, 255), thickness, cv2.LINE_AA)


# Subtitle text shown by --language (phase / step / step description).
SUBTITLE_PHASE = "Execution of Surgical Objectives"
SUBTITLE_STEP  = "Dissection of cord structures and preservation of nerves"
SUBTITLE_DESC  = (
    "The surgeon identifies and preserves the ilioinguinal nerve while "
    "dissecting around the spermatic cord. A Penrose drain is placed around "
    "the cord to maintain control and visibility during the procedure"
)


def _wrap_text(text, font, scale, thickness, max_width):
    """Greedy word-wrap `text` to lines no wider than `max_width` pixels."""
    lines, cur = [], ""
    for word in text.split():
        test = f"{cur} {word}".strip()
        (tw, _), _ = cv2.getTextSize(test, font, scale, thickness)
        if tw <= max_width or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def draw_subtitles(img, phase=SUBTITLE_PHASE, step=SUBTITLE_STEP,
                   description=SUBTITLE_DESC):
    """Overlay phase / step / step-description subtitles in a translucent band
    at the bottom of `img` (in-place), wrapping long lines to the image width."""
    H, W = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs   = float(np.clip(W / 1600.0, 0.5, 1.2))
    th   = max(1, int(round(fs * 2)))
    pad  = int(round(18 * fs))
    gap  = int(round(10 * fs))
    max_w = W - 2 * pad

    # (text, scale, color) prototypes; wrapped to width below.
    protos = [
        (f"Phase: {phase}",                  fs * 1.08, (120, 220, 255)),
        (f"Step: {step}",                    fs,        (255, 255, 255)),
        (f"Step description: {description}", fs * 0.92, (225, 225, 225)),
    ]
    lines = []  # (text, scale, color, height_above_baseline, baseline_drop)
    for text, scale, color in protos:
        for wl in _wrap_text(text, font, scale, th, max_w):
            (_, h), base = cv2.getTextSize(wl, font, scale, th)
            lines.append((wl, scale, color, h, base))

    total_h = (sum(h + base for *_, h, base in lines)
               + gap * max(len(lines) - 1, 0) + 2 * pad)
    band_top = max(0, H - total_h)

    overlay = img.copy()
    cv2.rectangle(overlay, (0, band_top), (W, H), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, dst=img)

    y = band_top + pad
    for text, scale, color, h, base in lines:
        baseline = y + h
        cv2.putText(img, text, (pad, baseline), font, scale,
                    (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(img, text, (pad, baseline), font, scale,
                    color, th, cv2.LINE_AA)
        y = baseline + base + gap
    return img


def load_sam_mask_full(fd: Path, width: int, height: int):
    """Extract the rank-1 SAM mask from vis_top3_masks_obj0.png and resize
    it to (width, height) so it has full source-frame dimensions.

    The matplotlib composite has 3 panels (rank 1 | 2 | 3) side by side.
    We take the left third, crop to its non-white content (removing
    matplotlib's whitespace borders), and resize to (width, height).
    """
    mask_path = fd / "vis_top3_masks_obj0.png"
    if not mask_path.exists():
        return None
    composite = cv2.imread(str(mask_path))
    if composite is None:
        return None
    panel_w = composite.shape[1] // 3
    rank1 = composite[:, :panel_w]

    gray = cv2.cvtColor(rank1, cv2.COLOR_BGR2GRAY)
    not_white = gray < 250
    if not not_white.any():
        return cv2.resize(rank1, (width, height))
    ys, xs = np.where(not_white)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    cropped = rank1[y1:y2, x1:x2]
    return cv2.resize(cropped, (width, height))


def make_grid(top_view_bgr, sam_mask_bgr, frame_bgr, overlay_bgr,
              br_label="Mesh + Frame"):
    """Build the 2x2 grid:
        top-left  = SAM segmentation mask (full image dimensions)
        top-right = canonical-space top/bottom view (hand + object)
        bot-left  = original frame
        bot-right = overlay_bgr (label controlled by br_label)
    All cells share the source frame size; grid is 2W x 2H.
    """
    draw_corner_label(sam_mask_bgr, "SAM mask",       corner="tl")
    draw_corner_label(top_view_bgr, "Canonical view", corner="tl")
    draw_corner_label(frame_bgr,    "Original",       corner="tl")
    draw_corner_label(overlay_bgr,  br_label,         corner="tl")

    top_row    = np.hstack([sam_mask_bgr, top_view_bgr])
    bottom_row = np.hstack([frame_bgr,    overlay_bgr])
    return np.vstack([top_row, bottom_row])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-dir", required=True,
                        help="Directory with per-frame fitting outputs "
                             "(hand_0_optimized.obj / object_0_optimized.obj)")
    parser.add_argument("--frames-dir", required=True,
                        help="Directory with the original frame images")
    parser.add_argument("--output", default=None,
                        help="Output mp4 path "
                             "(default: <batch-dir>/overlay_animation.mp4)")
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--focal-length", type=float, default=1430.0,
                        help="Focal length used during fitting (default: 1430)")
    parser.add_argument("--mesh-alpha", type=float, default=0.7,
                        help="Mesh overlay opacity 0..1 (default: 0.7)")
    parser.add_argument("--save-masks", dest="save_masks",
                        action="store_true", default=True,
                        help="Save per-frame full-image silhouette masks "
                             "(default: on)")
    parser.add_argument("--no-save-masks", dest="save_masks",
                        action="store_false")
    parser.add_argument("--save-overlays", action="store_true",
                        help="Also save per-frame composite PNGs alongside the mp4")
    parser.add_argument("--grid", action="store_true",
                        help="Write a 2x2 grid per frame: top-left=SAM mask, "
                             "top-right=canonical-space view, "
                             "bot-left=original frame, bot-right=mesh overlay")
    parser.add_argument("--top-view", action="store_true",
                        help="In grid mode, look DOWN on the scene from above "
                             "(default: look up from below)")
    parser.add_argument("--canonical-hand-fit", action="store_true",
                        help="Frame the top-right canonical view per-frame on the "
                             "hand mesh only, so the hand always spans ~1/3 of the "
                             "view (object distance is disregarded; far objects clip "
                             "out of frame). Overrides the stable global framing.")
    parser.add_argument("--hand-view-frac", type=float, default=1.0 / 3.0,
                        help="Target fraction of the canonical view the hand should "
                             "span when --canonical-hand-fit is set (default: 0.333)")
    parser.add_argument("--render-front", action="store_true",
                        help="Render the top-right canonical view from the FRONT "
                             "(camera looking along the Z axis) so the hand and "
                             "object are seen head-on, instead of the top/bottom view.")
    parser.add_argument("--language", action="store_true",
                        help="Overlay phase / step / step-description subtitles in "
                             "a band at the bottom of each output frame.")
    parser.add_argument("--exclude-outliers", action="store_true",
                        help="Exclude frames whose bbox diagonal exceeds the 95th "
                             "percentile when framing the canonical-view camera")
    parser.add_argument("--blur-center", action="store_true",
                        help="Gaussian-blur the central 25%% region of the "
                             "source frame before compositing")
    parser.add_argument("--use-rendered", action="store_true",
                        help="In grid mode, use render.png from each frame folder "
                             "as the bottom-right cell instead of the live composite")
    parser.add_argument("--show-losses", dest="show_losses",
                        action="store_true", default=True,
                        help="Overlay per-frame losses on the mesh+frame cell "
                             "(default: on)")
    parser.add_argument("--no-show-losses", dest="show_losses",
                        action="store_false")
    parser.add_argument("--debug-frame", action="store_true",
                        help="Save the first composited frame as first_frame.png and exit")
    args = parser.parse_args()

    batch_dir = Path(args.batch_dir).resolve()
    frames_dir = Path(args.frames_dir).resolve()
    if not batch_dir.is_dir():
        sys.exit(f"ERROR: not found: {batch_dir}")
    if not frames_dir.is_dir():
        sys.exit(f"ERROR: not found: {frames_dir}")

    frame_dirs = collect_frame_dirs(batch_dir)
    if not frame_dirs:
        sys.exit(f"ERROR: no frame folders found in {batch_dir}")

    output_path = args.output or str(batch_dir / "overlay_animation.mp4")
    masks_dir = batch_dir / "full_image_masks"
    overlays_dir = batch_dir / "full_image_overlays"
    if args.save_masks:
        masks_dir.mkdir(parents=True, exist_ok=True)
    if args.save_overlays:
        overlays_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(frame_dirs)} fitted frames")
    print(f"Frames dir: {frames_dir}")
    print(f"Output:     {output_path} @ {args.fps} fps")

    # Pre-load per-frame losses (for the optional overlay)
    frame_losses_list = [read_frame_losses(fd) for fd in frame_dirs]
    n_with_losses = sum(1 for d in frame_losses_list if d)
    if args.show_losses and n_with_losses > 0:
        print(f"Loss data available for {n_with_losses}/{len(frame_dirs)} frames")

    # Pre-compute the orthographic canonical-space camera once across all
    # frames so the view stays stable through the video.
    top_pose = top_camera = top_centroid = top_radius = None
    if args.grid:
        # Gather all mesh verts once (used for the global front camera and/or
        # the light-placement radius).
        all_verts = []
        for fd in frame_dirs:
            for name in ("hand_0_optimized.obj", "object_0_optimized.obj"):
                p = fd / name
                if p.exists():
                    tm = load_trimesh(p)
                    if tm is not None:
                        all_verts.append(tm.vertices)
        stacked = np.concatenate(all_verts, axis=0) if all_verts else None

        if args.render_front:
            # Stable global FRONT camera framed on all meshes. Use a frame's size
            # for aspect; assume frames share dimensions (resized otherwise).
            sample = next((find_source_frame(fd.name, frames_dir)
                           for fd in frame_dirs
                           if find_source_frame(fd.name, frames_dir)), None)
            if sample is not None and stacked is not None:
                _img = cv2.imread(str(sample))
                cw, ch = _img.shape[1], _img.shape[0]
                top_pose, top_camera, top_centroid, top_radius = fit_ortho_camera(
                    stacked, "front", cw, ch, fill_frac=1.0 / 1.2)
        else:
            top_pose, top_centroid, xmag, ymag = get_camera_pose_topdown(
                frame_dirs, from_above=args.top_view,
                exclude_outliers=args.exclude_outliers)
            top_camera = pyrender.OrthographicCamera(
                xmag=xmag, ymag=ymag, znear=0.001, zfar=100.0)
            if stacked is not None:
                top_radius = float(
                    np.max(np.linalg.norm(stacked - top_centroid, axis=1)))
            else:
                top_radius = 0.1

    writer = None
    written_size = None
    skipped = 0

    for frame_idx, fd in enumerate(frame_dirs):
        stem = fd.name
        src_path = find_source_frame(stem, frames_dir)
        if src_path is None:
            print(f"[SKIP] {stem}: no original frame in {frames_dir}")
            skipped += 1
            continue

        frame_bgr = cv2.imread(str(src_path))
        if frame_bgr is None:
            print(f"[SKIP] {stem}: failed to read {src_path}")
            skipped += 1
            continue
        if args.blur_center:
            frame_bgr = blur_center(frame_bgr)
        H, W = frame_bgr.shape[:2]

        meshes_for_frame = []
        hand_tm = None
        hand_path = fd / "hand_0_optimized.obj"
        obj_path  = fd / "object_0_optimized.obj"
        if hand_path.exists():
            tm = load_trimesh(hand_path)
            if tm is not None:
                hand_tm = tm
                meshes_for_frame.append((tm, HAND_COLOR, 0.05, 0.60))
        if obj_path.exists():
            tm = load_trimesh(obj_path)
            if tm is not None:
                meshes_for_frame.append((tm, OBJECT_COLOR, 0.88, 0.18))

        if not meshes_for_frame:
            print(f"[SKIP] {stem}: no meshes")
            skipped += 1
            continue

        try:
            rgb, mask = render_meshes(
                meshes_for_frame, args.focal_length, W, H)
        except Exception as e:
            print(f"[WARN] {stem}: render failed: {e}")
            skipped += 1
            continue

        composite_bgr = composite_overlay(frame_bgr, rgb, mask, args.mesh_alpha)

        if args.save_masks:
            mask_u8 = (mask.astype(np.uint8)) * 255
            cv2.imwrite(str(masks_dir / f"{stem}.png"), mask_u8)

        if args.save_overlays:
            cv2.imwrite(str(overlays_dir / f"{stem}.png"), composite_bgr)

        # Loss overlay (drawn on the mesh+frame cell so it travels with
        # both grid and non-grid output paths)
        if args.show_losses and frame_losses_list[frame_idx]:
            loss_fs = H / 1000.0 * 1.2
            loss_th = max(1, int(loss_fs * 2))
            draw_loss_overlay(composite_bgr,
                              frame_losses_list[frame_idx],
                              loss_fs, loss_th)

        if args.grid:
            # Top-right cell: canonical-space view.
            # Direction: front (--render-front), else top/bottom (--top-view).
            direction = ("front" if args.render_front
                         else "top" if args.top_view else "bottom")
            # Per-frame hand-fit (object distance disregarded) when requested
            # and a hand mesh exists; otherwise the stable global framing.
            if args.canonical_hand_fit and hand_tm is not None:
                cam_pose_c, camera_c, _, _ = fit_ortho_camera(
                    hand_tm.vertices, direction, W, H, args.hand_view_frac)
            else:
                cam_pose_c, camera_c = top_pose, top_camera
            try:
                top_rgb = render_canonical(
                    meshes_for_frame, cam_pose_c, camera_c,
                    W, H, GRID_BG_RGBA)
                top_bgr = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR)
            except Exception as e:
                print(f"  [WARN] {stem}: canonical view failed: {e}")
                top_bgr = np.full((H, W, 3), 64, dtype=np.uint8)

            # Top-right: SAM segmentation mask in full image dimensions
            sam_bgr = load_sam_mask_full(fd, W, H)
            if sam_bgr is None:
                sam_bgr = np.full((H, W, 3), 64, dtype=np.uint8)

            # Bottom-right: render.png (--use-rendered) or live composite
            if args.use_rendered:
                rendered_path = fd / "render.png"
                rendered_img = cv2.imread(str(rendered_path)) if rendered_path.exists() else None
                if rendered_img is not None:
                    rendered_img = cv2.resize(rendered_img, (W, H))
                    if args.blur_center:
                        rendered_img = blur_center(rendered_img)
                    br_cell = rendered_img
                else:
                    print(f"  [WARN] {stem}: render.png not found, falling back to composite")
                    br_cell = composite_bgr
                br_label = "render.png"
            else:
                br_cell = composite_bgr
                br_label = "Mesh + Frame"

            video_frame = make_grid(top_bgr, sam_bgr,
                                    frame_bgr.copy(), br_cell,
                                    br_label=br_label)
        else:
            video_frame = composite_bgr.copy()

        # Frame-number label in top-right of the final video frame
        Hf, Wf = video_frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = Hf / 1000.0
        thickness = max(1, int(font_scale * 2))
        label = f"Frame {stem}"
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
        tx, ty = Wf - tw - 10, th + 10
        cv2.putText(video_frame, label, (tx, ty), font, font_scale,
                    (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(video_frame, label, (tx, ty), font, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)

        if args.language:
            draw_subtitles(video_frame)

        if args.debug_frame and frame_idx == 0:
            debug_path = str(batch_dir / "first_frame.png")
            cv2.imwrite(debug_path, video_frame)
            print(f"Debug frame saved to: {debug_path}")
            return

        if writer is None:
            written_size = (Wf, Hf)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, args.fps, written_size)
            if not writer.isOpened():
                sys.exit(f"ERROR: could not open VideoWriter for {output_path}")
        elif (Wf, Hf) != written_size:
            # Frames must share dimensions for the mp4 stream; resize if not.
            video_frame = cv2.resize(video_frame, written_size)

        writer.write(video_frame)

        if (frame_idx + 1) % 10 == 0 or (frame_idx + 1) == len(frame_dirs):
            print(f"  Rendered {frame_idx + 1}/{len(frame_dirs)} frames")

    if writer is not None:
        writer.release()
    print(f"\nDone — skipped {skipped} frames")
    print(f"Video saved to: {output_path}")
    if args.save_masks:
        print(f"Masks saved to: {masks_dir}")
    if args.save_overlays:
        print(f"Overlays saved to: {overlays_dir}")


if __name__ == "__main__":
    main()

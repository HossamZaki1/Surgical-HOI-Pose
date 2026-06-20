#!/usr/bin/env python3
"""
Batch runner for hand_object_fitting.py using YOLO annotations.

Reads per-frame annotation .txt files (YOLO format):
  class 0 = hand
  class 1 = object

Converts normalized bboxes to absolute pixel coords and calls
hand_object_fitting.py for each annotated frame.

Rotation and translation search is performed only on the first frame.
For subsequent frames the optimised 6D rotation and translation from
the previous frame are used as initialisation (via --init-rot-6d +
--no-search-rot, and --init-trans + --no-search-trans).

Each frame gets its own output folder:
    <output_dir>/<stem>/
        render.png
        hand_0_optimized.obj
        object_0_optimized.obj
        rot_6d_obj0.txt
        trans_obj0.txt

Usage:
    python run_fitting_batch.py \\
        --annotations-dir yolo/398-463/obj_train_data/frames_398-463 \\
        --frames-dir     <path/to/frames> \\
        --object         Forceps \\
        [--hand-is-left] \\
        [--num-iters 400] \\
        [--focal-length 1430.0] \\
        [--init-rot 0 90 0] \\
        [--step-rot 90] \\
        [--dry-run]
"""

import argparse
import json
import os
import subprocess
import sys
import cv2
from pathlib import Path


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def yolo_to_abs(cx, cy, w, h, img_w, img_h):
    """Convert normalized YOLO bbox to absolute (x1, y1, x2, y2)."""
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h
    return x1, y1, x2, y2


def parse_annotation(ann_path, img_w, img_h):
    """
    Returns (object_bbox, hand_bbox) as absolute pixel tuples, or None if absent.
    class 0 = hand, class 1 = object
    """
    object_bbox = None
    hand_bbox = None

    if not os.path.exists(ann_path):
        return None, None

    with open(ann_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            bbox = yolo_to_abs(cx, cy, bw, bh, img_w, img_h)
            if cls_id == 1:
                object_bbox = bbox
            elif cls_id == 0:
                hand_bbox = bbox

    return object_bbox, hand_bbox


def find_frame(frames_dir, stem):
    """Find the image file matching the annotation stem."""
    for ext in IMAGE_EXTS:
        candidate = Path(frames_dir) / (stem + ext)
        if candidate.exists():
            return candidate
    return None


def read_rot_6d(frame_dir):
    """Read the 6D rotation saved by hand_object_fitting.py (6 floats)."""
    rot_path = frame_dir / "rot_6d_obj0.txt"
    if not rot_path.exists():
        return None
    with open(rot_path) as f:
        vals = f.read().strip().split()
    if len(vals) != 6:
        return None
    return [float(v) for v in vals]


def read_losses(frame_dir):
    """Read per-frame losses saved by hand_object_fitting.py."""
    losses_path = frame_dir / "losses.json"
    if not losses_path.exists():
        return None
    with open(losses_path) as f:
        return json.load(f)


def read_trans(frame_dir):
    """Read the translation saved by hand_object_fitting.py (3 floats)."""
    trans_path = frame_dir / "trans_obj0.txt"
    if not trans_path.exists():
        return None
    with open(trans_path) as f:
        vals = f.read().strip().split()
    if len(vals) != 3:
        return None
    return [float(v) for v in vals]


def build_command(fitting_script, args, frame_path, object_bbox, hand_bbox,
                  frame_out_dir, init_rot_6d=None, init_trans=None):
    output_path = frame_out_dir / "render.png"
    vis_path = frame_out_dir / "vis.png"

    cmd = [
        sys.executable, str(fitting_script),
        "--image", str(frame_path),
        "--output", str(output_path),
        "--out-visualization", str(vis_path),
        "--object", args.object,
        "--object-bbox", *[f"{v:.4f}" for v in object_bbox],
        "--hand-bbox", *[f"{v:.4f}" for v in hand_bbox],
        "--num-iters", str(args.num_iters),
        "--focal-length", str(args.focal_length),
        "--step-rot", str(args.step_rot),
    ]
    if init_rot_6d is not None:
        cmd += ["--init-rot-6d", *[f"{v:.8f}" for v in init_rot_6d]]
        cmd.append("--no-search-rot")
    elif args.init_rot is not None:
        cmd += ["--init-rot", *[f"{v:.4f}" for v in args.init_rot]]
        cmd.append("--no-search-rot")
    elif args.no_search_rot:
        cmd.append("--no-search-rot")
    if init_trans is not None:
        cmd += ["--init-trans", *[f"{v:.8f}" for v in init_trans]]
        cmd.append("--no-search-trans")
    elif args.no_search_trans:
        cmd.append("--no-search-trans")
    if args.hand_is_left:
        cmd.append("--hand-is-left")
    if args.palmar_only:
        cmd.append("--palmar-only")
    if args.no_contact:
        cmd.append("--no-contact")
    if args.simple:
        cmd.append("--simple")
    if args.hamer_checkpoint:
        cmd += ["--hamer-checkpoint", args.hamer_checkpoint]
    if args.haco_checkpoint:
        cmd += ["--haco-checkpoint", args.haco_checkpoint]
    if args.w_chamfer != 1.0:
        cmd += ["--w-chamfer", str(args.w_chamfer)]
    if args.w_contact != 10.0:
        cmd += ["--w-contact", str(args.w_contact)]
    if args.w_iou != 10.0:
        cmd += ["--w-iou", str(args.w_iou)]
    if args.mask != 1:
        cmd += ["--mask", str(args.mask)]
    return cmd


def main():
    parser = argparse.ArgumentParser(description="Batch runner for hand_object_fitting.py")

    # Required
    parser.add_argument("--annotations-dir", required=True,
                        help="Directory with per-frame YOLO .txt annotation files")
    parser.add_argument("--frames-dir", required=True,
                        help="Directory containing the frame images")
    parser.add_argument("--output-dir", default=None,
                        help="Directory to write per-frame fitting outputs "
                             "(default: outputs/<first>-<last> next to this script)")
    parser.add_argument("--object", required=True,
                        choices=["Forceps", "Tweezers", "TweezersDeBakey", "Kornzange"],
                        help="Object type (determines mesh and articulation axis)")

    # Hand
    parser.add_argument("--hand-is-left", action="store_true", default=False,
                        help="Treat annotated hand as left hand (default: right)")

    # Pass-through fitting args
    parser.add_argument("--num-iters", type=int, default=400)
    parser.add_argument("--focal-length", type=float, default=1430.0)
    parser.add_argument("--step-rot", type=int, default=90, choices=[45, 90, 180])
    parser.add_argument("--palmar-only", action="store_true", default=False)
    parser.add_argument("--no-contact", action="store_true", default=False)
    parser.add_argument("--w-chamfer", type=float, default=1.0,
                        help="Weight for Chamfer loss (default: 1.0)")
    parser.add_argument("--w-contact", type=float, default=10.0,
                        help="Weight for contact loss (default: 10.0)")
    parser.add_argument("--w-iou", type=float, default=10.0,
                        help="Weight for IoU loss (default: 10.0)")
    parser.add_argument("--propagate-trans", action="store_true", default=False,
                        help="Propagate translation from previous frame as init for next frame")
    parser.add_argument("--init-rot", type=float, nargs=3, default=None,
                        metavar=("RX", "RY", "RZ"),
                        help="Initial rotation as Euler angles in degrees (e.g. 0 90 0); "
                             "disables rotation search")
    parser.add_argument("--no-search-rot", action="store_true", default=False)
    parser.add_argument("--no-search-trans", action="store_true", default=False)
    parser.add_argument("--simple", action="store_true", default=False,
                        help="Simplify the mesh before optimization (fewer faces for speed)")
    parser.add_argument("--hamer-checkpoint", type=str, default="")
    parser.add_argument("--haco-checkpoint", type=str, default="")
    parser.add_argument("--mask", type=int, default=1, choices=[1, 2, 3],
                        help="Which SAM3 mask to use (1=best, 2=second, 3=third)")

    # Control
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing them")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip frames whose output already exists")
    parser.add_argument("--first-five", action="store_true",
                        help="Process only the first 5 annotation files (useful for quick testing)")

    args = parser.parse_args()

    fitting_script = Path(__file__).resolve().parent / "hand_object_fitting.py"
    if not fitting_script.exists():
        sys.exit(f"ERROR: hand_object_fitting.py not found at {fitting_script}")

    ann_dir = Path(args.annotations_dir)
    frames_dir = Path(args.frames_dir)

    ann_files = sorted(ann_dir.glob("*.txt"))
    if not ann_files:
        sys.exit(f"ERROR: No .txt annotation files found in {ann_dir}")

    if args.first_five:
        ann_files = ann_files[:5]

    # Derive range name from the first and last annotation file stems
    stems = [f.stem for f in ann_files]
    range_name = f"{stems[0]}-{stems[-1]}"

    if args.output_dir:
        out_dir = Path(args.output_dir).resolve()
    else:
        out_dir = Path(__file__).resolve().parent / "outputs" / range_name

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(ann_files)} annotation files"
          + (" (first-five mode)" if args.first_five else ""))
    print(f"Object type: {args.object}")
    print(f"Output dir:  {out_dir}")
    print()

    ok = skipped = failed = missing = 0
    prev_rot_6d = None
    prev_trans = None
    all_losses = {}  # stem -> {obj_0_loss_refine: float, ...}

    for frame_idx, ann_path in enumerate(ann_files):
        stem = ann_path.stem
        frame_path = find_frame(frames_dir, stem)

        if frame_path is None:
            print(f"[SKIP]    {stem} — no matching frame image")
            missing += 1
            continue

        # Read image dimensions
        img = cv2.imread(str(frame_path))
        if img is None:
            print(f"[SKIP]    {stem} — could not read image")
            missing += 1
            continue
        img_h, img_w = img.shape[:2]

        object_bbox, hand_bbox = parse_annotation(str(ann_path), img_w, img_h)

        if object_bbox is None:
            print(f"[SKIP]    {stem} — no object (class 1) annotation")
            missing += 1
            continue
        if hand_bbox is None:
            print(f"[SKIP]    {stem} — no hand (class 0) annotation")
            missing += 1
            continue

        # Per-frame output folder
        frame_out_dir = out_dir / stem
        frame_out_dir.mkdir(parents=True, exist_ok=True)

        if args.skip_existing and (frame_out_dir / "render.png").exists():
            # Still read rotation and translation for propagation to next frame
            saved = read_rot_6d(frame_out_dir)
            if saved is not None:
                prev_rot_6d = saved
            saved_t = read_trans(frame_out_dir)
            if saved_t is not None:
                prev_trans = saved_t
            # Collect existing losses into the summary
            saved_losses = read_losses(frame_out_dir)
            if saved_losses is not None:
                all_losses[stem] = saved_losses
            print(f"[EXISTS]  {stem}")
            skipped += 1
            continue

        # First frame: full rotation/translation search; subsequent: propagate
        init_rot_6d = prev_rot_6d  # None for first frame
        init_trans = prev_trans if args.propagate_trans else None

        cmd = build_command(fitting_script, args, frame_path, object_bbox, hand_bbox,
                            frame_out_dir, init_rot_6d=init_rot_6d, init_trans=init_trans)

        rot_label = "search" if init_rot_6d is None else "propagate"
        trans_label = "search" if init_trans is None else "propagate"
        print(f"[RUN]     {stem}  obj={[f'{v:.1f}' for v in object_bbox]}  "
              f"hand={[f'{v:.1f}' for v in hand_bbox]}  rot={rot_label}  trans={trans_label}")

        if args.dry_run:
            print("  CMD:", " ".join(cmd))
            ok += 1
            continue

        result = subprocess.run(cmd)
        if result.returncode == 0:
            ok += 1
            # Read the rotation saved by this frame for propagation
            saved = read_rot_6d(frame_out_dir)
            if saved is not None:
                prev_rot_6d = saved
                print(f"  rot_6d propagated: [{', '.join(f'{v:.4f}' for v in prev_rot_6d)}]")
            else:
                print(f"  WARNING: rot_6d_obj0.txt not found in {frame_out_dir}; "
                      f"next frame will do full rotation search")
                prev_rot_6d = None
            # Read the translation saved by this frame for propagation
            saved_t = read_trans(frame_out_dir)
            if saved_t is not None:
                prev_trans = saved_t
                print(f"  trans propagated: [{', '.join(f'{v:.4f}' for v in prev_trans)}]")
            else:
                print(f"  WARNING: trans_obj0.txt not found in {frame_out_dir}; "
                      f"next frame will do full translation search")
                prev_trans = None
            # Collect per-frame losses
            saved_losses = read_losses(frame_out_dir)
            if saved_losses is not None:
                all_losses[stem] = saved_losses
                loss_str = "  ".join(f"{k}={v:.6f}" for k, v in saved_losses.items())
                print(f"  losses: {loss_str}")
        else:
            print(f"  WARNING: fitting failed for {stem} (exit code {result.returncode})")
            failed += 1
            # Don't propagate rotation/translation from a failed frame

    # Save aggregated losses summary
    if all_losses:
        summary_path = out_dir / "losses_summary.json"
        with open(summary_path, "w") as f:
            json.dump(all_losses, f, indent=2)
        print(f"Losses summary saved to: {summary_path}")

    print()
    print(f"Done — ok: {ok}  skipped: {skipped}  failed: {failed}  missing: {missing}")


if __name__ == "__main__":
    main()

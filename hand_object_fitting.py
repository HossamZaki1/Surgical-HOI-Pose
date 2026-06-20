#!/usr/bin/env python3
"""
Hand-Object Fitting Script
==========================
Given a frame, this script:
1. Detects hands using YOLO + ViTPose + HaMeR (2D/3D keypoints, MANO mesh)
2. Aligns hand 3D keypoints to match 2D projections
3. Segments object using SAM3 with bbox prompt
4. Fits object mesh to segmentation mask
5. Renders both hand and object meshes in the original frame
"""

# Set OpenGL environment BEFORE any imports
import os

if 'PYOPENGL_PLATFORM' not in os.environ:
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
if 'PYRENDER_EGL_DEVICE_ID' not in os.environ:
    os.environ['PYRENDER_EGL_DEVICE_ID'] = '0'

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Force fully deterministic behaviour across all runs.
# CUDA floating-point reductions are non-deterministic by default; over 400
# gradient steps the accumulated differences can push optimisation into a
# completely different local minimum, producing large loss/rotation variance.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # required by torch deterministic mode

import argparse
import json
import random
import numpy as np
import torch

_SEED = 42
random.seed(_SEED)
np.random.seed(_SEED)
torch.manual_seed(_SEED)
torch.cuda.manual_seed_all(_SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# Raises an error if a non-deterministic CUDA kernel is called.
# Set warn_only=True to log warnings instead of crashing, in case
# any upstream library (PyTorch3D, HaMeR, …) uses such a kernel.
torch.use_deterministic_algorithms(True, warn_only=True)
import cv2
from pathlib import Path
from PIL import Image
import sys

sys.path.append('./hamer')

from hamer.configs import CACHE_DIR_HAMER
from hamer.models import download_models, load_hamer, DEFAULT_CHECKPOINT
from ultralytics import YOLO
from vitpose_model import ViTPoseModel
from pytorch3d_renderer import MeshPyTorch3DRenderer, project_3D_points

from hand_object_utils import (
    HAND_CLASS_IDS, OBJECT_MESH_MAPPING, CONTACT_TARGET_INDICES,
    project_points, compute_palmar_mask, optimize_hand_translation, save_mesh_obj,
    detect_objects_with_yolo, load_obj, find_delimiter,
    run_haco_on_hands, detect_hands_with_hamer, run_hamer_on_bbox,
    segment_object_with_sam3, fit_object_mesh,
    run_refinement_optimizer, apply_object_transform,
    visualize_object_on_image, visualize_and_save_points,
    render_hand_and_object, transform_translation,
)

def main():
    parser = argparse.ArgumentParser(
        description="Hand-Object Pose Estimation and Rendering"
    )
    
    # Input/Output
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--output", type=str, default="outputs/hand_object_result.png",
                        help="Output visualization path")
    
    # Object detection
    parser.add_argument("--object-detection-model", type=str, default=None,
                        help="Path to YOLO object detection model (for automatic object detection)")
    
    # Hand detection
    parser.add_argument("--hand-bbox", type=float, nargs=4, default=None,
                        metavar=("X1", "Y1", "X2", "Y2"),
                        help="Manual hand bounding box; when provided, YOLO hand detection is skipped")
    parser.add_argument("--hand-is-left", action="store_true", default=False,
                        help="Mark the manually specified hand as left (default: right)")
    parser.add_argument("--yolo-model", type=str, default=None,
                        help="Path to YOLO hand detection model (required when --hand-bbox is not given)")
    parser.add_argument("--hamer-checkpoint", type=str, default=DEFAULT_CHECKPOINT,
                        help="Path to HaMeR checkpoint")
    parser.add_argument("--haco-checkpoint", type=str, default="",
                        help="Path to HACO checkpoint")
    parser.add_argument("--use-vitpose", action="store_true", default=True,
                        help="Use ViTPose for hand side determination")
    parser.add_argument("--no-vitpose", dest="use_vitpose", action="store_false")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="YOLO confidence threshold")
    parser.add_argument("--own-hands-only", action="store_true", default=False)
    
    # Object fitting
    parser.add_argument("--object", type=str, default=None,
                        choices=["Forceps", "Tweezers", "TweezersDeBakey", "Kornzange"],
                        help="Object class: determines mesh path and articulation axis automatically")
    parser.add_argument("--object-mesh", type=str, default=None,
                        help="Path to object mesh OBJ file (overrides --object; optional if using object detection)")
    parser.add_argument("--object-bbox", type=float, nargs=4, default=None,
                        metavar=("X1", "Y1", "X2", "Y2"),
                        help="Object bounding box for SAM3 segmentation (optional if using object detection)")
    parser.add_argument("--axis", type=float, nargs=3, default=None,
                        help="Articulation axis (overrides the axis inferred from --object)")
    parser.add_argument("--init-rot", type=float, nargs=3, default=None,
                        help="Initial rotation (Euler angles in degrees)")
    parser.add_argument("--init-rot-6d", type=float, nargs=6, default=None,
                        help="Initial rotation as 6D representation (6 floats); takes precedence over --init-rot")
    parser.add_argument("--init-trans", type=float, nargs=3, default=None,
                        metavar=("TX", "TY", "TZ"),
                        help="Initial translation (full-image coords) from previous frame; "
                             "used as init for the refinement step")
    parser.add_argument("--no-search-rot", action="store_true", default=False)
    parser.add_argument("--no-search-trans", action="store_true", default=False)
    parser.add_argument("--step-rot", type=int, default=90, choices=[45, 90, 180],
                        help="Rotation grid-search step size in degrees (45, 90, or 180)")
    parser.add_argument("--palmar-only", action="store_true", default=False,
                        help="Discard dorsal HACO contact points; keep only palmar-side vertices")
    parser.add_argument("--w-chamfer", type=float, default=1.0,
                        help="Weight for Chamfer loss (default: 1.0)")
    parser.add_argument("--w-contact", type=float, default=10.0,
                        help="Weight for contact loss (default: 10.0)")
    parser.add_argument("--w-iou", type=float, default=10.0,
                        help="Weight for IoU loss (default: 10.0)")
    parser.add_argument("--no-contact", action="store_true", default=False,
                        help="Do not pass hand contact points to fit_object_mesh; ")
    
    # Camera
    parser.add_argument("--focal-length", type=float, default=1430.0,
                        help="Camera focal length in pixels")
    
    # Optimization
    parser.add_argument("--num-iters", type=int, default=400,
                        help="Number of optimization iterations")
    
    # Device
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    
    parser.add_argument("--out-visualization", type=str, default="outputs/fit_result.png",
                    help="Output visualization comparing mask and fitted mesh")

    parser.add_argument("--mask", type=int, default=1, choices=[1, 2, 3],
                        help="Which SAM3 mask to use (1=best, 2=second, 3=third)")

    parser.add_argument("--simple", action="store_true", default=False,
                        help="Simplify the mesh before optimization (fewer faces for speed)")

    parser.add_argument("--denoise", action="store_true", default=True,
                        help="Apply denoising to the input image")

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Resolve object mesh path and articulation axis from --object
    # ------------------------------------------------------------------
    _script_dir_early = Path(__file__).resolve().parent
    _OBJECT_CONFIG = {
        "Forceps":        {"mesh": str(_script_dir_early / "objects" / "KlemmeOverholt.obj"),         "axis": [0.0, -1.0, 0.0]},
        "Tweezers":       {"mesh": str(_script_dir_early / "objects" / "PinzetteMittelbreit_Split.obj"), "axis": [-1.0, 0.0, 0.0]},
        "TweezersDeBakey":{"mesh": str(_script_dir_early / "objects" / "PinzetteDeBakey_Split.obj"),  "axis": [-1.0, 0.0, 0.0]},
        "Kornzange":      {"mesh": str(_script_dir_early / "objects" / "Kornzange.obj"),         "axis": [0.0, -1.0, 0.0]},

    }

    if args.object is not None:
        cfg = _OBJECT_CONFIG[args.object]
        if args.object_mesh is None:
            args.object_mesh = cfg["mesh"]
        if args.axis is None:
            args.axis = cfg["axis"]
        print(f"Object '{args.object}': mesh={args.object_mesh}, axis={args.axis}")

    if args.axis is None:
        args.axis = [0.0, -1.0, 0.0]

    # Pick contact-target vertex indices for the chosen object class
    _contact_indices = CONTACT_TARGET_INDICES.get(
        args.object, CONTACT_TARGET_INDICES["default"]
    )

    # Ensure all outputs go into the outputs/ folder next to this script
    _script_dir = Path(__file__).resolve().parent
    outputs_dir = _script_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Create timestamped log file in outputs/logs/
    import datetime
    logs_dir = outputs_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    _timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _log_path = logs_dir / f"fit_object_mesh_{_timestamp}.log"
    _log_file = open(_log_path, "w")
    _log_file.write(f"# hand_object_fitting.py run at {_timestamp}\n")
    _log_file.write(f"# image: {args.image}\n")
    _log_file.write("#\n")
    _log_file.write("# Columns: run, rot_init, iter, loss, loss_tgt, loss_iou, loss_contact, rot_aa_deg (x,y,z), trans (x,y,z), arti_deg\n")
    _log_file.write("#\n")
    _log_file.flush()
    print(f"Logging fit_object_mesh progress to: {_log_path}")

    # Redirect default-relative output paths into outputs_dir
    if not Path(args.output).is_absolute():
        args.output = str(outputs_dir / Path(args.output).name)
    if not Path(args.out_visualization).is_absolute():
        args.out_visualization = str(outputs_dir / Path(args.out_visualization).name)

    device = torch.device(args.device)
    
    # =========================================================================
    # STEP 0: Object Detection (if model provided)
    # =========================================================================
    object_detections = []
    
    if args.object_detection_model:
        print("=" * 70)
        print("STEP 0: Object Detection")
        print("=" * 70)
        
        object_yolo_model = YOLO(args.object_detection_model)
        print(f"Loaded object detection model: {args.object_detection_model}")
        
        object_detections = detect_objects_with_yolo(
            args.image,
            object_yolo_model,
            conf=args.conf,
        )
        
        print(f"Detected {len(object_detections)} objects:")
        for i, obj_det in enumerate(object_detections):
            bbox = obj_det['bbox']
            bbox_w = bbox[2] - bbox[0]
            bbox_h = bbox[3] - bbox[1]
            print(f"  Object {i}: {obj_det['class_name']} "
                  f"(conf: {obj_det['confidence']:.3f}, "
                  f"bbox: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}], "
                  f"dims: {bbox_w:.1f}x{bbox_h:.1f})")
            
            # Map to mesh path
            if obj_det['class_name'] in OBJECT_MESH_MAPPING:
                mesh_path = OBJECT_MESH_MAPPING[obj_det['class_name']]
                obj_det['mesh_path'] = mesh_path
                print(f"    -> Mapped to mesh: {mesh_path}")
            else:
                print(f"    -> Warning: No mesh mapping for {obj_det['class_name']}")
    
    # If no object detection model, use manual bbox if provided
    elif args.object_bbox is not None:
        if args.object_mesh is None:
            print("ERROR: --object-mesh required when using manual --object-bbox")
            return
        
        object_detections = [{
            'class_name': 'Manual',
            'bbox': list(args.object_bbox),
            'confidence': 1.0,
            'mesh_path': args.object_mesh,
        }]
        print("Using manually specified object bbox and mesh")
    else:
        print("Warning: No object detection model or manual bbox provided. Skipping object fitting.")
    
    print("=" * 70)
    print("STEP 1: Hand Detection and MANO Estimation")
    print("=" * 70)
    
    # Load models
    print("Loading HaMeR model...")
    download_models(CACHE_DIR_HAMER)
    hamer_model, model_cfg = load_hamer(args.hamer_checkpoint)
    hamer_model = hamer_model.to(device)
    hamer_model.eval()
    print("HaMeR model loaded successfully")
    
    # Extract MANO faces
    mano_faces = hamer_model.mano.faces

    valid_contact_vertices = []

    if args.hand_bbox is not None:
        print("Manual hand bbox provided — skipping YOLO hand detection.")
        hand_results = run_hamer_on_bbox(
            args.image,
            args.hand_bbox,
            is_right=not args.hand_is_left,
            hamer_model=hamer_model,
            model_cfg=model_cfg,
            device=device,
        )
    else:
        if args.yolo_model is None:
            print("ERROR: --yolo-model is required when --hand-bbox is not provided.")
            return
        yolo_model = YOLO(args.yolo_model)
        print(f"Loaded YOLO model: {args.yolo_model}")

        cpm = None
        if args.use_vitpose:
            cpm = ViTPoseModel(device)
            print("Loaded ViTPose model")

        hand_results = detect_hands_with_hamer(
            args.image,
            yolo_model,
            hamer_model,
            model_cfg,
            cpm,
            device,
            conf=args.conf,
            own_hands_only=args.own_hands_only,
        )

    if args.haco_checkpoint:
        print("Running HACO contact estimation...")
        hand_results = run_haco_on_hands(args.image, hand_results, args.haco_checkpoint, device)
    else:
        print("HACO checkpoint not provided. Skipping contact point estimation.")
        for hand in hand_results:
            hand['contact_mask'] = np.zeros(778, dtype=bool)

    print(f"Detected {len(hand_results)} hands")
    for i, hand in enumerate(hand_results):
        print(f"  Hand {i}: {'Right' if hand['is_right'] else 'Left'} "
              f"({hand['hand_type']})")
    
    img = Image.open(args.image)
    image_size = (img.height, img.width)

    # =========================================================================
    # STEP 1.5: Optimize Hand Translation and Save Meshes
    # =========================================================================
    if len(hand_results) > 0:
        print("\n" + "=" * 70)
        print("STEP 1.5: Optimize Hand Translation and Save Meshes")
        print("=" * 70)

        img_bgr = cv2.imread(str(args.image))
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image for visualization: {args.image}")
        vis_all = img_bgr.copy()
        out_dir = Path(args.output).parent
        
        for i, hand in enumerate(hand_results):
            verts = torch.tensor(hand['vertices'], device=device)
            joints_3d = torch.tensor(hand['keypoints_3d'], device=device)
            cam_t = torch.tensor(hand['camera_translation'], device=device)
            scaled_focal_length = float(hand.get('scaled_focal_length'))
            renderer = MeshPyTorch3DRenderer(model_cfg, mano_faces, device, render_res=(image_size[1], image_size[0]), focal_length=scaled_focal_length)
            if not hand['is_right']:
                verts[:, 0] *= -1.0
                joints_3d[:, 0] *= -1.0
                # X-flip mirrors the mesh, reversing face winding; swap columns 1 & 2 to restore outward normals
                hand_faces = mano_faces[:, [0, 2, 1]]
            else:
                hand_faces = mano_faces

            joints_3d_copy_cam_t = joints_3d.clone()
            joints_3d_copy_cam_t += cam_t
            joints_3d_copy_cam_t[:, :2] *= -1.0
            joints_3d_projected = project_3D_points(
                renderer.cam_int,
                joints_3d_copy_cam_t.detach().cpu().reshape(1, -1, 3).numpy(),
            )
            # Apply initial translation
            verts_3d = verts + cam_t
            verts_3d[:, :2] *= -1.0
            joints_2d = torch.tensor(hand['keypoints_2d'], device=device)
            out_path_vis_proj_verts = out_dir / f"hand_{i}_object_proj_verts.png"
            opt_joints, opt_verts = optimize_hand_translation(
                joints_3d_copy_cam_t,
                verts_3d,
                torch.tensor(joints_3d_projected, device=device),
                args.focal_length,
                image_size,
            )
            if i == 1:
                print(f"####opt_joints_palm_0: {opt_joints[0]}")
                print(f"####opt_joints_finger_20: {opt_joints[20]}")

            # Save pre-optimisation projected joints
            visualize_and_save_points(
                img_bgr, joints_3d_projected[0], i, bool(hand.get("is_right", True)),
                out_dir / f"hand_{i}_joints3d_projected.png",
                vis_all=vis_all,
            )

            projected_joints = project_points(
                opt_joints,
                args.focal_length,
                torch.tensor([image_size[1]/2, image_size[0]/2], device=device),
            )
            # Save post-optimisation projected joints
            visualize_and_save_points(
                img_bgr,
                projected_joints.detach().cpu().numpy() if isinstance(projected_joints, torch.Tensor) else projected_joints,
                i, bool(hand.get("is_right", True)),
                out_dir / f"hand_{i}_joints3d_projected_optimized.png",
                vis_all=vis_all,
            )

            # Filter HACO contact points using the corrected hand translation
            if 'contact_mask' in hand and hand['contact_mask'].any():
                # Extract valid contact points matching object BBox (after hand optimization)
                obj_x1, obj_y1, obj_x2, obj_y2 = args.object_bbox
                
                verts_3d_cv_opt = opt_verts.clone()
                # opt_verts is natively generated using the PyTorch3D framework coordinate systems during hand optimizing. 
                # Reverse the coordinate spaces locally here before computing the visual intersection 
                #verts_3d_cv_opt[:, :2] *= -1.0
                
                verts_3d_projected_opt = project_points(
                    verts_3d_cv_opt,
                    args.focal_length,
                    torch.tensor([image_size[1]/2, image_size[0]/2], device=device)
                )
                visualize_and_save_points(
                    img_bgr, verts_3d_projected_opt.detach().cpu().numpy(), i, bool(hand.get("is_right", True)),
                    out_dir / f"hand_{i}_verts_3d_projected_opt.png",
                    vis_all=vis_all,
                )
                inside_box_mask = (
                    (verts_3d_projected_opt[:, 0] >= obj_x1) &
                    (verts_3d_projected_opt[:, 0] <= obj_x2) &
                    (verts_3d_projected_opt[:, 1] >= obj_y1) &
                    (verts_3d_projected_opt[:, 1] <= obj_y2)
                )
                
                contact_mask_t = torch.tensor(hand['contact_mask'], device=device)
                valid_contact_mask = contact_mask_t & inside_box_mask

                if args.palmar_only:
                    palmar_mask = compute_palmar_mask(opt_verts, hand_faces, opt_joints)
                    n_before = valid_contact_mask.sum().item()
                    valid_contact_mask = valid_contact_mask & palmar_mask
                    print(f"  Palmar filter: {n_before} → {valid_contact_mask.sum().item()} contact vertices")

                hand['valid_contact_mask'] = valid_contact_mask.cpu().numpy()

                v0_z = opt_verts[0, 2].clone()
                opt_verts[:, 2] += (-2.0 * v0_z)


                valid_contact_points = verts_3d_projected_opt[valid_contact_mask]
                if i == 0:
                    print(f"i: {i}, valid_contact_points: {valid_contact_points}")
                    # Save valid points for the object refinement optimizer (STEP 3)
                    # It expects the PyTorch3D format, so we use original opt_verts
                    valid_contact_vertices.append(opt_verts[valid_contact_mask])

                contact_pts = (
                    valid_contact_points.detach().cpu().numpy()
                    if isinstance(valid_contact_points, torch.Tensor)
                    else valid_contact_points
                )
                visualize_and_save_points(
                    img_bgr, contact_pts, i, bool(hand.get("is_right", True)),
                    out_dir / f"hand_{i}_contact_points_projected_optimized.png",
                )
            else:   
                print(f"#########no contact points for hand {i}")
                print(f"#########contact_mask: {hand['contact_mask']}")

            new_cam_t = (opt_verts - verts).mean(dim=0)
            #v0_z = opt_verts[0, 2].clone()
            #opt_verts[:, 2] += (-2.0 * v0_z)

            # Keep HaMeR's original camera_translation for rendering (STEP 4 feeds
            # the native HaMeR vertices + camera_translation into HaMeR's pyrender
            # Renderer, which expects them in HaMeR's own frame). The reconstructed
            # new_cam_t mixes the PyTorch3D world frame of opt_verts with the
            # HaMeR-local verts, so overwriting camera_translation with it placed the
            # mesh in an inconsistent frame and produced clipped silver-polygon
            # artifacts. Store it under a separate key instead of overwriting.
            hand['camera_translation_opt'] = new_cam_t.cpu().numpy()
            #hand['opt_verts'] = opt_verts.cpu().numpy()
                        
            # Save OBJ (opt_verts is already in world space)
            out_path_obj = Path(args.output).parent / f"hand_{i}_optimized.obj"
            save_mesh_obj(str(out_path_obj), opt_verts.cpu().numpy(), hand_faces)

        out_path_vis_all = out_dir / "hands_joints3d_projected_all.png"
        cv2.imwrite(str(out_path_vis_all), vis_all)

    hand_contact_points_3d_full = (
        torch.cat(valid_contact_vertices, dim=0)
        if valid_contact_vertices else None
    )

    # =========================================================================
    # STEP 2: Object Segmentation and Mesh Fitting
    # =========================================================================
    
    # List to store results for all objects
    object_results = []
    frame_losses = {}  # keyed by "obj_<idx>_loss_{total,chamfer,iou,contact}"
    
    # Process each detected object
    if len(object_detections) == 0:
        print("\nNo objects to process. Skipping object fitting.")
    else:
        print("\n" + "=" * 70)
        print(f"STEP 2: Object Segmentation and Mesh Fitting ({len(object_detections)} objects)")
        print("=" * 70)
        
        for obj_idx, obj_det in enumerate(object_detections):
            if 'mesh_path' not in obj_det:
                print(f"ERROR: No mesh path available for object {obj_idx+1}: {obj_det['class_name']}")
                continue
            
            print(f"\nProcessing object {obj_idx + 1}/{len(object_detections)}: {obj_det['class_name']}")
            print(f"  BBox: {obj_det['bbox']}")
            print(f"  Mesh: {obj_det['mesh_path']}")
            
            # Segment object
            print("Segmenting object with SAM3...")
            object_mask, top_masks = segment_object_with_sam3(
                args.image,
                obj_det['bbox'],
                device,
            )

            # Visualize top 3 masks
            try:
                import matplotlib.pyplot as plt
                
                # Create top3 visualization path
                out_vis_path = Path(args.out_visualization)
                top3_vis_path = out_vis_path.parent / f"{out_vis_path.stem}_top3_masks_obj{obj_idx}.png"
                
                n_masks = len(top_masks)
                fig_top, axes_top = plt.subplots(1, n_masks, figsize=(5 * n_masks, 5))
                if n_masks == 1:
                    axes_top = [axes_top]
                    
                for i, m in enumerate(top_masks):
                    axes_top[i].imshow(m, cmap='gray')
                    axes_top[i].set_title(f'Rank {i+1} Mask')
                    axes_top[i].axis('off')
                    
                plt.tight_layout()
                plt.savefig(top3_vis_path)
                plt.close(fig_top)
                print(f"Saved top 3 masks visualization to: {top3_vis_path}")
            except Exception as e:
                print(f"Failed to visualize top 3 masks: {e}")
            
            mask_idx = args.mask - 1  # convert 1-based to 0-based
            if mask_idx >= len(top_masks):
                print(f"WARNING: --mask {args.mask} requested but only {len(top_masks)} masks available. Using mask 1.")
                mask_idx = 0
            object_mask = top_masks[mask_idx]
            if object_mask is None:
                continue

            # Crop mask to object region
            # (Adding check for empty mask)
            if object_mask.max() <= 0.5:
                print(f"ERROR: Object mask is empty for object {obj_idx+1}!")
                continue

            mask_binary = (object_mask > 0.5).astype(np.uint8)
            ys, xs = np.where(mask_binary)
            
            # Add padding
            pad = 50
            ymin, ymax = max(0, ys.min() - pad), min(mask_binary.shape[0], ys.max() + pad)
            xmin, xmax = max(0, xs.min() - pad), min(mask_binary.shape[1], xs.max() + pad)
            
            mask_cropped = object_mask[ymin:ymax, xmin:xmax]
            img_cropped = img.crop((xmin, ymin, xmax, ymax))
            
            # Global crop offsets (initial)
            crop_x_global = xmin
            crop_y_global = ymin
            crop_size = (mask_cropped.shape[0], mask_cropped.shape[1])

            # ------------------------------------------------------------------
            # Denoise cropped mask
            # ------------------------------------------------------------------
            if not(True):
                try:
                    from scipy import ndimage as ndi

                    labeled, num = ndi.label(mask_cropped > 0.5)
                    if num > 0:
                        sizes = ndi.sum(mask_cropped, labeled, index=range(1, num + 1))
                        largest_label = int(np.argmax(sizes)) + 1
                        mask_main = (labeled == largest_label).astype(np.float32)
                    else:
                        mask_main = mask_cropped.astype(np.float32)

                    mask_main = ndi.binary_closing(mask_main, iterations=2).astype(np.float32)

                    # Recompute tight crop
                    ys2, xs2 = np.where(mask_main > 0.5)
                    if len(ys2) > 0 and len(xs2) > 0:
                        # Dynamic padding
                        bbox_h2 = ys2.max() - ys2.min()
                        bbox_w2 = xs2.max() - xs2.min()
                        pad2 = int(max(30, max(bbox_h2, bbox_w2) * 0.1))

                        y_rel_min, y_rel_max = ys2.min(), ys2.max()
                        x_rel_min, x_rel_max = xs2.min(), xs2.max()
                        
                        y_rel_min = max(0, y_rel_min - pad2)
                        y_rel_max = min(mask_main.shape[0], y_rel_max + pad2)
                        x_rel_min = max(0, x_rel_min - pad2)
                        x_rel_max = min(mask_main.shape[1], x_rel_max + pad2)

                        mask_main = mask_main[y_rel_min:y_rel_max, x_rel_min:x_rel_max]
                        img_cropped = img_cropped.crop((x_rel_min, y_rel_min, x_rel_max, y_rel_max))
                        
                        # Update global offsets
                        crop_x_global += x_rel_min
                        crop_y_global += y_rel_min

                    mask_cropped = mask_main
                    print("Mask denoising applied.")
                except ImportError:
                    print("SciPy not available; skipping mask denoising.")

            crop_size = (mask_cropped.shape[0], mask_cropped.shape[1])
            print(f"Cropped mask size: {crop_size}")
            
            # Load object mesh
            print(f"Loading object mesh: {obj_det['mesh_path']}")
            object_verts, object_faces = load_obj(obj_det['mesh_path'])
            object_verts = object_verts.to(device)
            object_faces = object_faces.to(device)
            
            # Extract delimiter from OBJ file
            delimiter = find_delimiter(obj_det['mesh_path'])
            print(f"Delimiter: {delimiter} (vertices {delimiter}+ will articulate)")
            # Fit mesh
            axis = torch.tensor(args.axis, dtype=torch.float32).float().view(1, 3).to(device)
            #axis = axis / axis.norm()
            #########################################FIX HERE, AXIS SHOULD BE LIKE FIT MESH CHAMFER
            _log_file.write(f"\n## STEP 2 — Object {obj_idx}: {obj_det['class_name']}  mesh={obj_det['mesh_path']}\n")
            _log_file.flush()
            _has_init = args.init_rot is not None or args.init_rot_6d is not None
            object_rotation, object_translation, object_articulation, fitted_silhouette, object_rot_6d = fit_object_mesh(
                object_verts,
                object_faces,
                mask_cropped,
                args.focal_length,
                crop_size,
                axis,
                delimiter,
                device,
                num_iters=args.num_iters,
                init_rot=args.init_rot,
                search_rot=not _has_init and not args.no_search_rot,
                search_trans=not args.no_search_trans,
                #hand_contact_points_3d=hand_contact_points_3d_full if not(args.no_contact) else None,
                #w_contact=10.0,
                step_rot=args.step_rot,
                #contact_target_indices=_contact_indices if not(args.no_contact) else None,
                log_file=_log_file,
                init_rot_6d_raw=args.init_rot_6d,
                simplify=args.simple,
                w_chamfer=args.w_chamfer,
                w_iou=args.w_iou,
            )

            # Create visualization
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            axes[0].imshow(img_cropped)
            axes[0].set_title('Cropped Image')
            axes[0].axis('off')

            axes[1].imshow(mask_cropped, cmap='gray')
            axes[1].set_title('Target Mask (SAM3)')
            axes[1].axis('off')

            fitted_np = fitted_silhouette.cpu().numpy()
            axes[2].imshow(fitted_np, cmap='gray')
            axes[2].set_title(f'Fitted Mesh')
            axes[2].axis('off')

            plt.tight_layout()

            # Save visualization
            out_vis_path = Path(args.out_visualization)
            stem = out_vis_path.stem
            ext = out_vis_path.suffix
            current_vis_path = out_vis_path.parent / f"{stem}_{obj_idx}{ext}"
            current_vis_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(current_vis_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to: {current_vis_path}")
            plt.close(fig)

            # Also create overlay comparison (Crop)
            try:
                fig, ax = plt.subplots(1, 1, figsize=(8, 8))
                ax.imshow(img_cropped, alpha=0.5)
                ax.imshow(mask_cropped, cmap='Reds', alpha=0.3)
                ax.imshow(fitted_np, cmap='Greens', alpha=0.3)
                ax.set_title('Overlay: Image + Target (Red) + Fitted (Green)')
                ax.axis('off')

                overlay_crop_path = outputs_dir / f"{stem}_{obj_idx}_overlay_crop.png"
                
                plt.savefig(overlay_crop_path, dpi=150, bbox_inches='tight')
                print(f"Saved crop overlay to: {overlay_crop_path}")
                plt.close(fig)
            except Exception as e:
                print(f"Failed to generate crop overlay: {e}")
            
            # Adjust translation back to full image coordinates
            crop_w, crop_h = crop_size[1], crop_size[0]
            
            if object_translation.ndim == 1:
                object_translation_2d = object_translation.view(1, 3)
            else:
                object_translation_2d = object_translation
            
            object_translation_final = transform_translation(
                object_translation_2d[:,0],
                object_translation_2d[:,1],
                object_translation_2d[:,2],
                args.focal_length,
                crop_x_global,
                crop_y_global,
                crop_w,
                crop_h,
                image_size[1]/2,
                image_size[0]/2
            )
            
            # Refinement Step
            print("\n" + "=" * 70)
            print(f"STEP 3: Refine Object {obj_idx+1} Translation/Pose in Full Image")
            print("=" * 70)

            # Use propagated translation from previous frame if available,
            # otherwise fall back to the crop→full-image transformed result.
            if args.init_trans is not None:
                t_init = torch.tensor(args.init_trans, dtype=torch.float32).unsqueeze(0)
                print(f"Using propagated translation as refinement init: {args.init_trans}")
            elif object_translation_final.ndim == 1:
                t_init = object_translation_final.unsqueeze(0)
            else:
                t_init = object_translation_final

            print(f"Refining pose in full image context...")
            (object_translation_final, object_rotation_final, object_rot_6d,
             rot_axis_angle, loss_refine, loss_chamfer, loss_iou, loss_contact) = run_refinement_optimizer(
                device=device,
                verts=object_verts,
                faces=object_faces,
                mask=object_mask,
                focal_length=args.focal_length,
                image_size=image_size,
                axis=axis,
                delimiter=delimiter,
                num_iters=args.num_iters,
                lr=1e-3,
                rot_6d=object_rot_6d,
                trans=t_init,
                arti=object_articulation,
                hand_contact_points_3d=hand_contact_points_3d_full if not(args.no_contact) else None,
                w_chamfer=args.w_chamfer,
                w_contact=args.w_contact,
                w_iou=args.w_iou,
                contact_target_indices=_contact_indices if not(args.no_contact) else None,
                simplify=args.simple,
            )
            print(f"Refinement Complete! Final Loss: {loss_refine:.6f} "
                  f"(Chamfer={loss_chamfer:.6f}, IoU={loss_iou:.6f}, Contact={loss_contact:.6f})")
            frame_losses[f"obj_{obj_idx}_loss_total"]   = float(loss_refine)
            frame_losses[f"obj_{obj_idx}_loss_chamfer"] = float(loss_chamfer)
            frame_losses[f"obj_{obj_idx}_loss_iou"]     = float(loss_iou)
            frame_losses[f"obj_{obj_idx}_loss_contact"] = float(loss_contact)

            # Compute world-space vertices (used for both OBJ export and overlay)
            if object_rotation_final.ndim == 3:
                object_rotation_final = object_rotation_final[0]
            v_world = apply_object_transform(
                object_verts, delimiter, axis, object_articulation,
                object_rotation_final, object_translation_final.to(device),
            )

            out_path_obj_save = Path(args.output).parent / f"object_{obj_idx}_optimized.obj"
            save_mesh_obj(str(out_path_obj_save), v_world.detach().cpu().numpy(),
                          object_faces.detach().cpu().numpy())

            # Save final 6D rotation for batch propagation to next frame
            rot_6d_path = Path(args.output).parent / f"rot_6d_obj{obj_idx}.txt"
            rot_6d_vals = object_rot_6d.detach().cpu().view(-1).tolist()
            with open(rot_6d_path, "w") as f:
                f.write(" ".join(f"{v:.8f}" for v in rot_6d_vals) + "\n")
            print(f"Saved rot_6d to: {rot_6d_path}")

            # Save final translation for batch propagation to next frame
            trans_path = Path(args.output).parent / f"trans_obj{obj_idx}.txt"
            trans_vals = object_translation_final.detach().cpu().view(-1).tolist()
            with open(trans_path, "w") as f:
                f.write(" ".join(f"{v:.8f}" for v in trans_vals) + "\n")
            print(f"Saved trans to: {trans_path}")

            try:
                print("Generating post-refinement overlay...")
                out_vis_overlay_path = outputs_dir / f"{Path(args.out_visualization).stem}_overlay_refine_obj{obj_idx}.png"
                visualize_object_on_image(
                    img, object_mask, v_world, object_faces,
                    args.focal_length, image_size, device, str(out_vis_overlay_path),
                )
            except Exception as e:
                print(f"Error generating visualization: {e}")

            v_world_vis = v_world.detach().cpu().numpy()
            v_world_vis[:, 2] *= -1.0
            object_results.append({
                'verts': object_verts,
                'faces': object_faces,
                'rotation': rot_axis_angle,
                'translation': object_translation_final,
                'articulation': object_articulation,
                'delimiter': delimiter,
                'v_world': v_world_vis,
                'mask': object_mask,
                'rot_6d': object_rot_6d,
            })

    # Save per-frame losses so batch runner and video renderer can use them
    if frame_losses:
        losses_path = Path(args.output).parent / "losses.json"
        with open(losses_path, "w") as f:
            json.dump(frame_losses, f, indent=2)
        print(f"Saved losses to: {losses_path}")

    # =========================================================================
    # STEP 4: Render Hand and Object Meshes
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 4: Render Hand and Object Meshes")
    print("=" * 70)

    render_hand_and_object(
        args.image,
        object_results,
        args.focal_length,
        model_cfg,
        device,
        args.output,
        mano_faces=mano_faces,
        axis=torch.tensor(args.axis, dtype=torch.float32).to(device),
        hand_results=hand_results)
    
    _log_file.write("\n# Run complete.\n")
    _log_file.close()
    print(f"Log saved to: {_log_path}")

    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70)


if __name__ == "__main__":
    main()

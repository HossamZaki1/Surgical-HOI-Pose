"""
Hand-Object Fitting Utilities
==============================
Reusable functions and helpers for the hand-object fitting pipeline,
extracted from hand_object_fitting.py.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import cv2
from pathlib import Path
from PIL import Image
from typing import Optional, Tuple, Dict, List

sys.path.append('./hamer')

from transformers import Sam3TrackerProcessor, Sam3TrackerModel
from hamer.configs import CACHE_DIR_HAMER
from hamer.models import HAMER, download_models, load_hamer, DEFAULT_CHECKPOINT
from hamer.datasets.vitdet_dataset import ViTDetDataset, DEFAULT_MEAN, DEFAULT_STD
from hamer.utils import recursive_to
from hamer.utils.renderer import cam_crop_to_full as hamer_cam_crop_to_full, Renderer
from ultralytics import YOLO
from vitpose_model import ViTPoseModel
from pytorch3d.structures import Meshes, join_meshes_as_scene
from pytorch3d.renderer import (
    PerspectiveCameras, MeshRasterizer, MeshRenderer,
    RasterizationSettings, HardPhongShader, PointLights, TexturesVertex,
)
from pytorch3d.transforms import (
    euler_angles_to_matrix, matrix_to_rotation_6d, axis_angle_to_matrix,
)
from fit_mesh_chamfer import MonoSilhouetteOptimizer
from refine_pose import RefinementSilhouetteOptimizer


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HAND_CLASS_IDS = {
    31: ('right', 'own'),
    32: ('right', 'own'),
    33: ('right', 'other'),
    34: ('left', 'other'),
}

OBJECT_MESH_MAPPING = {
    'Forceps': 'sam3/objects/KlemmeOverholt.obj',
    #'Tweezers': 'sam3/objects/PinzetteDeBakey.obj',
}

# Per-object vertex indices used as contact targets in the contact loss.
CONTACT_TARGET_INDICES = {
    "Forceps":         [6822, 1948, 10206, 2620, 7714, 3035],
    "Tweezers":        [1318, 20199, 35335, 18796],
    "TweezersDeBakey": [45359, 45495, 7821, 537, 10147, 10090],
    "default":         [6822, 1948, 10206, 2620, 7714, 3035],
}


# ---------------------------------------------------------------------------
# Basic geometry
# ---------------------------------------------------------------------------

def calculate_iou(box1, box2) -> float:
    """IoU of two ultralytics Box objects."""
    b1 = box1.xyxy[0].cpu().numpy()
    b2 = box2.xyxy[0].cpu().numpy()
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def compute_palmar_mask(
    verts: torch.Tensor,
    faces,
    joints: torch.Tensor,
) -> torch.Tensor:
    """
    Return a boolean mask (V,) that is True for vertices on the palmar side.

    Strategy:
      1. Compute a palm normal from MANO joints:
             n = cross(index_MCP − wrist, pinky_MCP − wrist)
         MANO joint indices: 0 = wrist, 1 = index MCP, 13 = pinky MCP.
         Left hands must already be X-flipped before calling this function
         (the pipeline does this earlier, so the same formula works for both sides).
      2. Accumulate face normals into per-vertex normals.
      3. A vertex is palmar when dot(vertex_normal, palm_normal) > 0.
    """
    device = verts.device
    faces_t = torch.as_tensor(faces, dtype=torch.long, device=device)

    # --- per-vertex normals ---
    v0 = verts[faces_t[:, 0]]
    v1 = verts[faces_t[:, 1]]
    v2 = verts[faces_t[:, 2]]
    face_normals = torch.cross(v1 - v0, v2 - v0, dim=1)   # (F, 3)

    vnormals = torch.zeros_like(verts)
    vnormals.scatter_add_(0, faces_t[:, 0:1].expand_as(face_normals), face_normals)
    vnormals.scatter_add_(0, faces_t[:, 1:2].expand_as(face_normals), face_normals)
    vnormals.scatter_add_(0, faces_t[:, 2:3].expand_as(face_normals), face_normals)
    vnormals = vnormals / vnormals.norm(dim=1, keepdim=True).clamp(min=1e-8)

    # --- palm normal from joints ---
    palm_normal = torch.cross(
        joints[1]  - joints[0],   # wrist → index MCP
        joints[13] - joints[0],   # wrist → pinky MCP
        dim=0,
    )
    palm_normal = palm_normal / palm_normal.norm().clamp(min=1e-8)

    return (vnormals @ palm_normal) > 0


def project_points(
    points_3d: torch.Tensor,
    focal_length: float,
    img_center: torch.Tensor,
) -> torch.Tensor:
    """Project (N,3) 3-D points to (N,2) 2-D using a pinhole camera."""
    x = points_3d[:, 0] / points_3d[:, 2]
    y = points_3d[:, 1] / points_3d[:, 2]
    return torch.stack([x, y], dim=-1) * focal_length + img_center


def cam_crop_to_full(cam_bbox, box_center, box_x, box_y, img_size, focal_length=5000.):
    """Convert crop camera parameters to a full-image camera translation."""
    img_w, img_h = img_size[:, 0], img_size[:, 1]
    cx, cy, bx, by = box_center[:, 0], box_center[:, 1], box_x, box_y
    b = (bx + by) / 2.
    w_2, h_2 = img_w / 2., img_h / 2.
    bs  = b  * cam_bbox[:, 0] + 1e-9
    bsx = bx * cam_bbox[:, 0] + 1e-9
    bsy = by * cam_bbox[:, 0] + 1e-9
    tz = 2 * focal_length / bs
    tx = (2 * (cx - w_2) / bsx) + cam_bbox[:, 1]
    ty = (2 * (cy - h_2) / bsy) + cam_bbox[:, 2]
    return torch.stack([tx, ty, tz], dim=-1)


def transform_translation(x, y, z, f, u, v, W, H, cx, cy):
    """
    Transform a translation found in a crop to full-image coordinates.

    Args:
        x, y, z : translation in crop coordinates.
        f       : focal length (fx = fy = f).
        u, v    : top-left corner of the crop inside the full image.
        W, H    : width and height of the crop.
        cx, cy  : principal point of the full image.
    """
    crop_center_x_pixel = u + (W / 2.0)
    crop_center_y_pixel = v + (H / 2.0)
    delta_pix_x = crop_center_x_pixel - cx
    delta_pix_y = crop_center_y_pixel - cy
    offset_x = z * (delta_pix_x / f)
    offset_y = z * (delta_pix_y / f)
    print("offset_x:", offset_x)
    print("offset_y:", offset_y)
    print("x:", x)
    print("y:", y)
    x_full = x - offset_x
    y_full = y - offset_y
    z_full = z
    return torch.tensor([x_full, y_full, z_full])


# ---------------------------------------------------------------------------
# Mesh / OBJ helpers
# ---------------------------------------------------------------------------

def save_mesh_obj(path: str, verts, faces) -> None:
    """Save vertices and faces to an OBJ file (1-indexed faces)."""
    with open(path, 'w') as f:
        for v in verts:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
    print(f"Saved mesh to {path}")


def load_obj(obj_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load vertices and faces from an OBJ file."""
    verts, faces = [], []
    with open(obj_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('v '):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith('f '):
                parts = line.split()
                faces.append([int(p.split('/')[0]) - 1 for p in parts[1:4]])
                faces.append([int(parts[k].split('/')[0]) - 1 for k in (1, 3, 4)])
    verts = torch.tensor(verts, dtype=torch.float32)
    faces = torch.tensor(faces, dtype=torch.long)
    print(f"####faces shape: {faces.shape}")
    return verts, faces


def find_delimiter(path: str) -> int:
    """
    Return the vertex index where the articulated part of the mesh starts.
    Scans OBJ 'o' lines for names containing 'Right', 'right', or '001'.
    """
    with open(path) as f:
        lines = f.readlines()
    count = 0
    for line in lines:
        token = line.split(' ')[0]
        if token == 'v':
            count += 1
        elif token == 'o' and ('Right' in line or 'right' in line or '001' in line):
            break
    return count


def apply_object_transform(
    verts: torch.Tensor,
    delimiter: int,
    axis: torch.Tensor,
    articulation: torch.Tensor,
    rotation_matrix: torch.Tensor,
    translation: torch.Tensor,
) -> torch.Tensor:
    """
    Apply articulation, global rotation and translation to object vertices.

    Vertices [0 : delimiter] are the fixed part; vertices [delimiter :] are
    rotated by the articulation angle around ``axis``.  Both parts are then
    rotated by ``rotation_matrix`` and shifted by ``translation``.

    Returns:
        v_world : (V, 3) world-space vertices.
    """
    max_arti_rad = 90.0 * torch.pi / 180.0
    angle = articulation * max_arti_rad
    R_arti = axis_angle_to_matrix(axis * angle)[0]

    v_bottom = verts[:delimiter]
    v_top    = verts[delimiter:]
    v_arti   = torch.cat([v_bottom, (R_arti @ v_top.T).T], dim=0)

    if rotation_matrix.ndim == 3:
        rotation_matrix = rotation_matrix[0]
    if translation.ndim == 1:
        translation = translation.unsqueeze(0)

    return (rotation_matrix @ v_arti.T).T + translation


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------

def filter_boxes(boxes, iou_threshold: float = 0.8):
    """
    Keep the highest-confidence box when two boxes overlap by more than
    ``iou_threshold``.  Remaining boxes are returned in confidence order.
    """
    if not boxes:
        return []
    sorted_boxes = sorted(boxes, key=lambda x: x.conf[0], reverse=True)
    kept = []
    for box in sorted_boxes:
        if all(calculate_iou(box, k) <= iou_threshold for k in kept):
            kept.append(box)
    return kept


def detect_objects_with_yolo(
    image_path: str,
    yolo_model: YOLO,
    conf: float = 0.5,
) -> List[Dict]:
    """
    Detect surgical objects using YOLO.

    Returns:
        List of dicts: {class_name, bbox [x1,y1,x2,y2], confidence, class_id}.
    """
    results = yolo_model(str(image_path), conf=conf, verbose=False)
    result  = results[0]
    if len(result.boxes) == 0:
        return []
    boxes = filter_boxes(list(result.boxes), iou_threshold=0.8)
    detections = []
    for box in boxes:
        cls_id = int(box.cls[0])
        detections.append({
            'class_name': result.names[cls_id],
            'bbox':       box.xyxy[0].cpu().numpy().tolist(),
            'confidence': float(box.conf[0]),
            'class_id':   cls_id,
        })
    return detections


def run_hamer_on_bbox(
    image_path: str,
    bbox_xyxy: List[float],
    is_right: bool,
    hamer_model,
    model_cfg,
    device: torch.device,
    hand_type: str = 'own',
    rescale_factor: float = 2.0,
) -> List[Dict]:
    """
    Run HaMeR on a single hand given a manually provided bounding box.

    ``bbox_xyxy`` is [x1, y1, x2, y2] in pixel coordinates.
    Returns a one-element list in the same format as detect_hands_with_hamer.
    """
    img_cv2 = cv2.imread(str(image_path))
    if img_cv2 is None:
        raise ValueError(f"Failed to load image: {image_path}")

    boxes_np = np.array([bbox_xyxy], dtype=np.float32)
    right_np  = np.array([1 if is_right else 0], dtype=np.int32)

    dataset    = ViTDetDataset(model_cfg, img_cv2, boxes_np, right_np, rescale_factor=rescale_factor)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    hand_results = []
    for batch in dataloader:
        batch = recursive_to(batch, device)
        with torch.no_grad():
            out = hamer_model(batch)

        n = 0
        mano_params = {
            key: out['pred_mano_params'][key][n].detach().cpu().numpy()
            for key in out['pred_mano_params']
        }

        multiplier = (2 * batch['right'][n] - 1)
        pred_cam   = out['pred_cam'][n].detach().cpu().numpy()
        pred_cam[1] = multiplier * pred_cam[1]

        box_center = batch["box_center"][n].float().cpu().numpy()
        box_size   = batch["box_size"][n].float().cpu().numpy()
        img_size   = batch["img_size"][n].float().cpu().numpy()

        scaled_focal_length = (
            model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
        )

        pred_cam_t_full = hamer_cam_crop_to_full(
            torch.tensor(pred_cam).unsqueeze(0),
            torch.tensor(box_center).unsqueeze(0),
            torch.tensor(box_size).unsqueeze(0),
            torch.tensor(img_size).unsqueeze(0),
            scaled_focal_length,
        ).detach().cpu().numpy()[0]

        hand_results.append({
            'is_right':            bool(batch['right'][n].cpu().numpy()),
            'hand_type':           hand_type,
            'keypoints_2d':        out['pred_keypoints_2d'][n].detach().cpu().numpy(),
            'keypoints_3d':        out['pred_keypoints_3d'][n].detach().cpu().numpy(),
            'vertices':            out['pred_vertices'][n].detach().cpu().numpy(),
            'camera_translation':  pred_cam_t_full,
            'camera_params':       pred_cam,
            'mano_params':         mano_params,
            'bbox':                np.concatenate([box_center, [box_size]]),
            'yolo_bbox':           bbox_xyxy,
            'scaled_focal_length': scaled_focal_length,
        })

    return hand_results


def detect_hands_with_hamer(
    image_path: str,
    yolo_model: YOLO,
    hamer_model,
    model_cfg,
    cpm: Optional[ViTPoseModel],
    device: torch.device,
    conf: float = 0.5,
    own_hands_only: bool = False,
    rescale_factor: float = 2.0,
) -> List[Dict]:
    """
    Detect hands and extract MANO parameters via YOLO + HaMeR.

    Returns list of hand dicts with keys: is_right, hand_type, keypoints_2d,
    keypoints_3d, vertices, camera_translation, camera_params, mano_params,
    bbox [cx,cy,size], yolo_bbox, scaled_focal_length.
    """
    img_cv2 = cv2.imread(str(image_path))
    if img_cv2 is None:
        raise ValueError(f"Failed to load image: {image_path}")

    classes_to_detect = [31, 32] if own_hands_only else list(HAND_CLASS_IDS.keys())
    results = yolo_model(str(image_path), conf=conf, verbose=False, classes=classes_to_detect)
    result  = results[0]
    if len(result.boxes) == 0:
        return []

    boxes = filter_boxes(list(result.boxes), iou_threshold=0.8)

    yolo_detections = []
    for box in boxes:
        cls_id = int(box.cls[0])
        if cls_id in HAND_CLASS_IDS:
            xyxy = box.xyxy[0].cpu().numpy()
            hand_side_yolo, hand_type = HAND_CLASS_IDS[cls_id]
            print(f"xyxy: {xyxy}")
            yolo_detections.append({
                'bbox': xyxy,
                'score': float(box.conf[0]),
                'hand_side_yolo': hand_side_yolo,
                'hand_type': hand_type,
                'cls_id': cls_id,
            })

    if len(yolo_detections) == 0:
        return []

    # Fallback: use YOLO boxes directly (ViTPose branch disabled)
    bboxes, is_right, hand_types = [], [], []
    for det in yolo_detections:
        bboxes.append(det['bbox'].tolist())
        is_right.append(1 if det['hand_side_yolo'] == 'right' else 0)
        hand_types.append(det['hand_type'])

    boxes_np = np.stack(bboxes)
    right_np = np.stack(is_right)

    dataset    = ViTDetDataset(model_cfg, img_cv2, boxes_np, right_np, rescale_factor=rescale_factor)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)

    hand_results = []
    hand_idx     = 0

    for batch in dataloader:
        batch = recursive_to(batch, device)
        with torch.no_grad():
            out = hamer_model(batch)

        for n in range(batch['img'].shape[0]):
            mano_params = {
                key: out['pred_mano_params'][key][n].detach().cpu().numpy()
                for key in out['pred_mano_params']
            }

            multiplier = (2 * batch['right'][n] - 1)
            pred_cam   = out['pred_cam'][n].detach().cpu().numpy()
            pred_cam[1] = multiplier * pred_cam[1]

            box_center = batch["box_center"][n].float().cpu().numpy()
            box_size   = batch["box_size"][n].float().cpu().numpy()
            img_size   = batch["img_size"][n].float().cpu().numpy()
            print("img_size:", img_size)
            scaled_focal_length = (
                model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
            )
            print("pred_cam:", pred_cam)
            print("focal length (original):", model_cfg.EXTRA.FOCAL_LENGTH)
            print("image size:", model_cfg.MODEL.IMAGE_SIZE)
            print("focal_length:", scaled_focal_length)

            pred_cam_t_full = hamer_cam_crop_to_full(
                torch.tensor(pred_cam).unsqueeze(0),
                torch.tensor(box_center).unsqueeze(0),
                torch.tensor(box_size).unsqueeze(0),
                torch.tensor(img_size).unsqueeze(0),
                scaled_focal_length,
            ).detach().cpu().numpy()[0]

            hand_results.append({
                'is_right':           bool(batch['right'][n].cpu().numpy()),
                'hand_type':          hand_types[hand_idx],
                'keypoints_2d':       out['pred_keypoints_2d'][n].detach().cpu().numpy(),
                'keypoints_3d':       out['pred_keypoints_3d'][n].detach().cpu().numpy(),
                'vertices':           out['pred_vertices'][n].detach().cpu().numpy(),
                'camera_translation': pred_cam_t_full,
                'camera_params':      pred_cam,
                'mano_params':        mano_params,
                'bbox':               np.concatenate([box_center, [box_size]]),
                'yolo_bbox':          boxes_np[hand_idx].tolist(),
                'scaled_focal_length': scaled_focal_length,
            })
            hand_idx += 1

    return hand_results


def run_haco_on_hands(
    image_path: str,
    hand_results: List[Dict],
    haco_checkpoint: str,
    device: torch.device,
) -> List[Dict]:
    """Run HACO contact estimation; adds 'contact_mask' to each hand dict."""
    if len(hand_results) == 0:
        return hand_results

    haco_path = './HACO_RELEASE'
    if haco_path not in sys.path:
        sys.path.append(haco_path)

    from lib.core.config import cfg as haco_cfg, update_config as haco_update_config
    haco_update_config(backbone_type='hamer', exp_dir='experiments_demo_image')

    base = os.path.abspath(os.path.join(haco_path, 'data/base_data'))
    haco_cfg.MODEL.human_model_path              = os.path.join(base, 'human_models')
    haco_cfg.MODEL.contact_data_path             = os.path.join(base, 'contact_data/all/contact_data_all.npy')
    haco_cfg.MODEL.contact_means_path            = os.path.join(base, 'contact_data/all/contact_means_all.npy')
    haco_cfg.MODEL.hamer_backbone_pretrained_path= os.path.join(base, 'pretrained_models/hamer/hamer.ckpt')
    haco_cfg.MODEL.V_regressor_336_path          = os.path.join(base, 'human_models/mano/V_regressor_336.npy')
    haco_cfg.MODEL.V_regressor_84_path           = os.path.join(base, 'human_models/mano/V_regressor_84.npy')
    haco_cfg.MODEL.hand_landmarker_path          = os.path.join(base, 'demo_data/hand_landmarker.task')

    from lib.models.model import HACO
    from lib.utils.contact_utils import get_contact_thres
    from lib.utils.preprocessing import augmentation_contact
    from lib.utils.human_models import mano
    from lib.utils.demo_utils import remove_small_contact_components
    from torchvision.transforms import Normalize

    haco_model = HACO().to(device)
    haco_model.eval()
    if haco_checkpoint:
        ckpt = torch.load(haco_checkpoint, map_location=device)
        haco_model.load_state_dict(ckpt['state_dict'])

    orig_img = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)

    for hand in hand_results:
        if 'yolo_bbox' in hand:
            yolo_box = hand['yolo_bbox']
            x_min, x_max = yolo_box[0], yolo_box[2]
            y_min, y_max = yolo_box[1], yolo_box[3]
            bb_c_x = (x_min + x_max) / 2.0
            bb_c_y = (y_min + y_max) / 2.0
            expand_ratio   = haco_cfg.DATASET.ho_big_bbox_expand_ratio
            bb_width_exp   = expand_ratio * (x_max - x_min)
            bb_height_exp  = expand_ratio * (y_max - y_min)
            expanded_bbox  = [bb_c_x - 0.5*bb_width_exp, bb_c_y - 0.5*bb_height_exp,
                              bb_width_exp, bb_height_exp]
        else:
            box_center    = hand['bbox'][:2]
            box_size      = hand['bbox'][2]
            expand_ratio  = haco_cfg.DATASET.ho_big_bbox_expand_ratio
            bb_width_exp  = expand_ratio * box_size
            bb_height_exp = expand_ratio * box_size
            expanded_bbox = [box_center[0] - 0.5*bb_width_exp,
                             box_center[1] - 0.5*bb_height_exp,
                             bb_width_exp, bb_height_exp]

        if not hand['is_right']:
            img_for_haco  = orig_img[:, ::-1].copy()
            bbox_for_haco = expanded_bbox.copy()
            bbox_for_haco[0] = orig_img.shape[1] - expanded_bbox[0] - expanded_bbox[2]
        else:
            img_for_haco  = orig_img.copy()
            bbox_for_haco = expanded_bbox.copy()

        crop_img, *_ = augmentation_contact(img_for_haco, bbox_for_haco, 'test', enforce_flip=False)

        normalize  = Normalize(mean=haco_cfg.MODEL.img_mean, std=haco_cfg.MODEL.img_std)
        img_tensor = normalize(
            torch.from_numpy(crop_img.transpose(2, 0, 1) / 255.0)
        ).float()

        with torch.no_grad():
            outputs = haco_model({'input': {'image': img_tensor[None].to(device)}}, mode="test")

        eval_thres   = get_contact_thres('hamer')
        contact_mask = (outputs['contact_out'].sigmoid()[0] > eval_thres).detach().cpu().numpy()
        contact_mask = remove_small_contact_components(
            contact_mask, faces=mano.watertight_face['right'], min_size=20
        )
        hand['contact_mask'] = contact_mask

    return hand_results


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

def segment_object_with_sam3(
    image_path: str,
    bbox: List[float],
    device: torch.device,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Segment an object using SAM3 with a bounding box prompt.

    Returns:
        best_mask : (H, W) float32 array in [0, 1].
        top_masks : list of up to 3 masks sorted best-first by IoU score.
    """
    image = Image.open(image_path).convert("RGB")
    print("Loading SAM3 Tracker model...")
    model     = Sam3TrackerModel.from_pretrained("facebook/sam3").to(device)
    processor = Sam3TrackerProcessor.from_pretrained("facebook/sam3")

    inputs = processor(images=image, input_boxes=[[bbox]], return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    all_masks = processor.post_process_masks(
        outputs.pred_masks.cpu(), inputs["original_sizes"]
    )
    masks  = all_masks[0]
    scores = outputs.iou_scores.squeeze().cpu().numpy()

    if scores.ndim == 0:
        best_idx       = 0
        sorted_indices = [0]
    else:
        best_idx       = int(scores.argmax())
        sorted_indices = np.argsort(scores)[::-1].copy()

    if masks.ndim == 3:
        best_mask     = masks[best_idx]
        sorted_masks  = masks[sorted_indices]
    elif masks.ndim == 4:
        best_mask     = masks[0, best_idx]
        sorted_masks  = masks[0, sorted_indices]
    else:
        raise RuntimeError(f"Unexpected mask shape: {masks.shape}")

    mask      = best_mask.numpy().astype(np.float32)
    top_masks = [m.numpy().astype(np.float32) for m in sorted_masks[:3]]
    return mask, top_masks


# ---------------------------------------------------------------------------
# Optimisation helpers
# ---------------------------------------------------------------------------

def optimize_hand_translation(
    joints_3d: torch.Tensor,
    verts_3d: torch.Tensor,
    joints_2d: torch.Tensor,
    focal_length: float,
    img_dim: tuple,
    num_iters: int = 1000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Optimise a translation T to minimise hand keypoint reprojection error.

    Returns:
        final_joints : (21, 3)
        final_verts  : (778, 3)
    """
    device     = joints_3d.device
    img_center = torch.tensor([img_dim[1] / 2.0, img_dim[0] / 2.0], device=device)

    # Initialize so that mean of translated joints is ~ (0, 0, 0.6)
    joints_mean = joints_3d.mean(dim=0)
    target_center = torch.tensor([0.0, 0.0, -0.6], device=device, dtype=joints_3d.dtype)
    #print("##########target_center:", target_center)
    #print("##########joints_mean:", joints_mean)
    translation_init = target_center - joints_mean
    translation = nn.Parameter(translation_init.clone())
    #print("##########verts_translated:", verts_3d + translation)

    # Log initial projection
    translated_joints = joints_3d + translation #obj_mean - joints_mean
    proj_2d = project_points(translated_joints, focal_length, img_center).detach().cpu().numpy()

    optimizer = torch.optim.Adam([translation], lr=0.01)
    for i in range(num_iters):
        optimizer.zero_grad()
        proj_2d = project_points(joints_3d + translation, focal_length, img_center)
        loss    = torch.mean((proj_2d - joints_2d) ** 2)
        if i % 100 == 0:
            print(f"Iteration {i}: Loss = {loss.item()}")
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_joints = joints_3d + translation
        final_verts  = verts_3d  + translation

    return final_joints, final_verts


def fit_object_mesh(
    verts: torch.Tensor,
    faces: torch.Tensor,
    mask: np.ndarray,
    focal_length: float,
    image_size: Tuple[int, int],
    axis: torch.Tensor,
    delimiter: int,
    device: torch.device,
    num_iters: int = 100,
    init_rot: Optional[List[float]] = None,
    search_rot: bool = True,
    search_trans: bool = True,
    hand_contact_points_3d: Optional[torch.Tensor] = None,
    w_contact: float = 1.0,
    step_rot: int = 90,
    contact_target_indices: Optional[List[int]] = None,
    log_file=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fit an object mesh to a segmentation mask.

    Returns:
        rot_axis3d, trans, arti, fitted_silhouette, rot_6d
    """
    init_rot_6d = None
    if init_rot is not None:
        euler       = torch.tensor(init_rot, dtype=torch.float32) * np.pi / 180.0
        R           = euler_angles_to_matrix(euler.unsqueeze(0), "XYZ")
        init_rot_6d = matrix_to_rotation_6d(R)

    optimizer = MonoSilhouetteOptimizer(
        device=device, verts=verts, faces=faces, mask=mask,
        focal_length=focal_length, image_size=image_size,
        axis=axis, delimiter=delimiter,
        num_iters=num_iters, lr=1e-2, max_arti_deg=90.0,
        lr_rot=1e-1, lr_trans=2e-3, lr_arti=1e-2,
        init_rot_6d=init_rot_6d,
        hand_contact_points_3d=hand_contact_points_3d,
        w_contact=1.0,
        contact_target_indices=contact_target_indices,
    )

    print(f"Optimizing object mesh for {num_iters} iterations...")
    rot_axis3d, trans, arti, final_loss, fitted_silhouette, rot_6d = optimizer.optimize(
        search_rot=search_rot, search_trans=search_trans, log_file=log_file, step_rot=step_rot,
    )
    with torch.no_grad():
        fitted_silhouette = optimizer.forward(render=True)[0]

    print(f"Object fitting complete! Loss: {final_loss:.6f}")
    return rot_axis3d, trans, arti, fitted_silhouette, rot_6d


def run_refinement_optimizer(
    device: torch.device,
    verts: torch.Tensor,
    faces: torch.Tensor,
    mask: np.ndarray,
    focal_length: float,
    image_size: Tuple[int, int],
    axis: torch.Tensor,
    delimiter: int,
    num_iters: int,
    lr: float,
    rot_6d: torch.Tensor,
    trans: torch.Tensor,
    arti: torch.Tensor,
    hand_contact_points_3d: Optional[torch.Tensor] = None,
    w_contact: float = 2.0,
    contact_target_indices: Optional[List[int]] = None,
):
    """
    Wrap RefinementSilhouetteOptimizer for a single optimise() call.

    Returns:
        (translation_final, rotation_matrix_final, rot_6d, rot_axis_angle, loss)
    """
    optimizer = RefinementSilhouetteOptimizer(
        device=device, verts=verts, faces=faces, mask=mask,
        focal_length=focal_length, image_size=image_size,
        axis=axis, delimiter=delimiter,
        num_iters=num_iters, lr=lr,
        init_rot=rot_6d, init_trans=trans, init_arti=arti,
        hand_contact_points_3d=hand_contact_points_3d,
        w_contact=w_contact,
        contact_target_indices=contact_target_indices,
    )
    return optimizer.optimize()


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def make_pytorch3d_renderer(
    focal_length: float,
    image_size: Tuple[int, int],
    device: torch.device,
    blur_radius: float = 0.0,
    faces_per_pixel: int = 1,
) -> Tuple[PerspectiveCameras, MeshRenderer]:
    """
    Build a PyTorch3D PerspectiveCameras + MeshRenderer for the given image.

    Returns:
        (cameras, renderer)
    """
    H, W    = image_size
    cameras = PerspectiveCameras(
        focal_length=((focal_length, focal_length),),
        principal_point=((W / 2.0, H / 2.0),),
        image_size=((H, W),),
        in_ndc=False,
        device=device,
    )
    lights          = PointLights(device=device, location=[[0.0, 0.0, 2.0]])
    raster_settings = RasterizationSettings(
        image_size=(H, W),
        blur_radius=blur_radius,
        faces_per_pixel=faces_per_pixel,
        bin_size=0,
    )
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
        shader=HardPhongShader(device=device, cameras=cameras, lights=lights),
    )
    return cameras, renderer


def visualize_object_on_image(
    img: Image.Image,
    object_mask: np.ndarray,
    v_world: torch.Tensor,
    faces: torch.Tensor,
    focal_length: float,
    image_size: Tuple[int, int],
    device: torch.device,
    out_path: str,
    mask_color: Optional[List[float]] = None,
    mesh_color: Optional[List[float]] = None,
    mask_opacity: float = 0.7,
    mesh_opacity: float = 0.7,
) -> None:
    """
    Render the object mesh and overlay it (and the SAM mask) on the source image.

    Red mask by default; cyan mesh by default.
    """
    if mask_color is None:
        mask_color = [1.0, 0.0, 0.0]
    if mesh_color is None:
        mesh_color = [0.0, 1.0, 1.0]

    _, renderer = make_pytorch3d_renderer(
        focal_length, image_size, device, blur_radius=0.0, faces_per_pixel=1
    )

    verts_rgb = torch.ones_like(v_world) * torch.tensor(mesh_color, device=device)
    textures  = TexturesVertex(verts_features=verts_rgb.unsqueeze(0))
    mesh      = Meshes(verts=[v_world], faces=[faces], textures=textures)

    rendered  = renderer(mesh)[0].cpu().numpy()   # (H, W, 4)
    mesh_mask = rendered[..., 3] > 0

    vis      = np.array(img).astype(np.float32) / 255.0
    mask_np  = object_mask.cpu().numpy() if isinstance(object_mask, torch.Tensor) else object_mask
    mask_arr = np.array(mask_color)
    vis[mask_np > 0.5] = (
        vis[mask_np > 0.5] * (1 - mask_opacity) + mask_arr * mask_opacity
    )
    rendered_rgb  = rendered[..., :3]
    vis[mesh_mask] = (
        vis[mesh_mask] * (1 - mesh_opacity) + rendered_rgb[mesh_mask] * mesh_opacity
    )

    cv2.imwrite(str(out_path), cv2.cvtColor((vis * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    print(f"Saved overlay visualization to: {out_path}")


def visualize_and_save_points(
    img_bgr: np.ndarray,
    pts_2d,
    hand_idx: int,
    is_right: bool,
    out_path,
    vis_all: Optional[np.ndarray] = None,
    draw_label: bool = True,
    radius: int = 3,
) -> None:
    """
    Draw projected 2D points on a copy of ``img_bgr``, optionally also on
    ``vis_all`` (in-place), and save the result to ``out_path``.

    Cyan for right hands, magenta for left hands.
    """
    color = (0, 255, 255) if is_right else (255, 0, 255)
    vis   = img_bgr.copy()
    pts   = np.asarray(pts_2d, dtype=np.float32)

    for x, y in pts:
        xi, yi = int(round(float(x))), int(round(float(y)))
        if 0 <= xi < vis.shape[1] and 0 <= yi < vis.shape[0]:
            cv2.circle(vis, (xi, yi), radius, color, -1, lineType=cv2.LINE_AA)
            if vis_all is not None:
                cv2.circle(vis_all, (xi, yi), radius, color, -1, lineType=cv2.LINE_AA)

    if draw_label:
        label = f"hand {hand_idx} ({'R' if is_right else 'L'})"
        cv2.putText(vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, color, 2, lineType=cv2.LINE_AA)

    cv2.imwrite(str(out_path), vis)


def render_hand_and_object(
    image_path: str,
    object_results: List[Dict],
    focal_length: float,
    model_cfg,
    device: torch.device,
    output_path: str,
    mano_faces: Optional[torch.Tensor] = None,
    axis: Optional[torch.Tensor] = None,
    delimiter: Optional[int] = None,
    hand_results: List[Dict] = [],
) -> None:
    """Render hand and object meshes overlaid on the original image."""
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise ValueError(f"Failed to load image: {image_path}")
    H, W    = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    out_rgb = img_rgb.copy()

    # --- Render Object (project vertices as coloured dots) ---
    if len(object_results) > 0:
        print(f"Rendering {len(object_results)} objects...")

        cameras = PerspectiveCameras(
            focal_length=((focal_length, focal_length),),
            principal_point=((W / 2.0, H / 2.0),),
            image_size=((H, W),),
            in_ndc=False,
            device=device,
        )

        for obj_data in object_results:
            R_obj = axis_angle_to_matrix(obj_data['rotation'])
            if R_obj.ndim == 3:
                R_obj = R_obj[0]

            verts_world = apply_object_transform(
                obj_data['verts'], obj_data['delimiter'],
                axis, obj_data['articulation'],
                R_obj, obj_data['translation'].to(device),
            )

            verts_screen = cameras.transform_points_screen(
                verts_world.unsqueeze(0), image_size=(H, W)
            )[0, :, :2]

            for v_s in verts_screen:
                x_px, y_px = int(v_s[0].item()), int(v_s[1].item())
                if 0 <= x_px < W and 0 <= y_px < H:
                    out_rgb[y_px, x_px, :] = [1.0, 0.0, 0.0]

    # --- Render Hands (HaMeR renderer) ---
    if len(hand_results) > 0 and mano_faces is not None:
        hamer_renderer = Renderer(model_cfg, faces=mano_faces)

        verts_list, cam_t_list, is_right_list = [], [], []
        for hand_data in hand_results:
            v = hand_data["vertices"].copy()
            if not bool(hand_data["is_right"]):
                v[:, 0] *= -1.0
            verts_list.append(v)
            cam_t_list.append(hand_data["camera_translation"].copy())
            is_right_list.append(1 if bool(hand_data["is_right"]) else 0)

        scaled_f   = float(hand_results[0].get("scaled_focal_length", focal_length))
        hands_rgba = hamer_renderer.render_rgba_multiple(
            vertices=verts_list, cam_t=cam_t_list, render_res=[W, H],
            focal_length=scaled_f, is_right=is_right_list, scene_bg_color=(0, 0, 0),
        )
        alpha   = hands_rgba[:, :, 3:4] * 0.8
        out_rgb = hands_rgba[:, :, :3] * alpha + out_rgb * (1.0 - alpha)

        # Draw HACO contact points in yellow
        for hand_data in hand_results:
            if 'contact_mask' in hand_data and 'valid_contact_mask' in hand_data:
                valid_mask = hand_data['valid_contact_mask']
                if valid_mask.any():
                    v      = torch.tensor(hand_data["vertices"], device=device)
                    if not hand_data['is_right']:
                        v[:, 0] *= -1.0
                    cam_t  = torch.tensor(hand_data["camera_translation"], device=device)
                    pts_3d = (v + cam_t)[valid_mask]
                    scaled_f_val = float(hand_data.get('scaled_focal_length', focal_length))
                    pts_2d = project_points(
                        pts_3d, scaled_f_val,
                        torch.tensor([W / 2, H / 2], device=device),
                    ).detach().cpu().numpy()
                    for p in pts_2d:
                        px, py = int(p[0]), int(p[1])
                        if 0 <= px < W and 0 <= py < H:
                            out_rgb[py-1:py+2, px-1:px+2, :] = [1.0, 1.0, 0.0]
    else:
        if len(hand_results) == 0:
            print("Warning: No hands to render")
        elif mano_faces is None:
            print("Warning: MANO faces not available; cannot render hands")

    out_uint8 = (out_rgb.clip(0, 1) * 255).astype(np.uint8)
    cv2.imwrite(output_path, cv2.cvtColor(out_uint8, cv2.COLOR_RGB2BGR))
    print(f"Saved rendered result to: {output_path}")

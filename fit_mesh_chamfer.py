import torch
import torch.nn as nn
import numpy as np
import itertools
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    PerspectiveCameras,
    MeshRasterizer,
    MeshRenderer,
    SoftSilhouetteShader,
    RasterizationSettings,
)
from pytorch3d.transforms import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    euler_angles_to_matrix,
    matrix_to_rotation_6d
)
from imageio.v2 import imwrite
import os


def _build_opt_mesh(verts: torch.Tensor, faces: torch.Tensor, delimiter: int, target_faces: int = 4000):
    """
    Build a lightweight mesh for fast optimization rendering by uniformly
    subsampling faces from the original mesh.  The silhouette shape is preserved;
    only the polygon count is reduced.

    Returns (simple_verts, simple_faces, new_delimiter) as CPU float/long tensors,
    or (None, None, delimiter) if the mesh is already small enough.
    """
    f_np = faces.detach().cpu().numpy()
    v_np = verts.detach().cpu().numpy()
    n_faces = len(f_np)
    if n_faces <= target_faces:
        return None, None, delimiter

    step = max(1, n_faces // target_faces)
    sel = np.arange(0, n_faces, step)[:target_faces]
    f_simple = f_np[sel]

    # Re-index to only the vertices actually referenced by selected faces.
    # np.unique returns sorted indices, so vertices originally below `delimiter`
    # map to the first new_delimiter positions — articulation split is preserved.
    unique_verts, inverse = np.unique(f_simple.flatten(), return_inverse=True)
    f_reindexed = inverse.reshape(-1, 3)
    v_simple = v_np[unique_verts]
    new_delimiter = int((unique_verts < delimiter).sum())

    print(
        f"Simplified mesh for optimization: {len(v_simple)} verts, "
        f"{len(f_reindexed)} faces (original: {len(v_np)} verts, {n_faces} faces)"
    )
    return (
        torch.tensor(v_simple, dtype=torch.float32),
        torch.tensor(f_reindexed, dtype=torch.long),
        new_delimiter,
    )


class MonoSilhouetteOptimizer(nn.Module):
    """
    2. Locked Articulation: Fixed at 0 (or user defined val).
    3. Scheduler: Uses Cosine Annealing for smooth convergence.
    """

    def __init__(
        self,
        device,
        verts,
        faces,
        mask,
        focal_length,
        image_size,
        axis,
        delimiter,
        principal_point=None,
        num_iters=1000,
        lr=1e-3,
        max_arti_deg=45.0,
        lr_rot=None,
        lr_trans=None,
        lr_arti=1e-4,
        init_rot_6d=None,
        rot_reg_weight=0.0,
        hand_contact_points_3d=None,
        w_chamfer=1.0,
        w_contact=100.0,
        w_iou=10.0,
        contact_target_indices=None,
        simplify=False,
    ):
        super().__init__()
        self.device = device
        self.num_iters = num_iters
        self.delimiter = delimiter
        self.max_arti_rad = max_arti_deg * torch.pi / 180.0
        self.rot_reg_weight = rot_reg_weight
        self.hand_contact_points_3d = hand_contact_points_3d
        self.w_chamfer = w_chamfer
        self.w_contact = w_contact
        self.w_iou = w_iou
        self.contact_target_indices = contact_target_indices if contact_target_indices is not None else [6822, 1948, 10206, 2620, 7714, 3035]

        if lr_rot is None: lr_rot = lr
        if lr_trans is None: lr_trans = lr
        if lr_arti is None: lr_arti = lr

        self.lr_rot = lr_rot
        self.lr_trans = lr_trans
        self.lr_arti = lr_arti

        # --- Mesh Setup ---
        if simplify:
            _sv, _sf, _sd = _build_opt_mesh(verts, faces, delimiter)
            if _sf is not None:
                self.verts_template = _sv.to(device)
                self.faces = _sf.to(device)
                self.delimiter = _sd
            else:
                self.verts_template = verts.to(device).float()
                self.faces = faces.to(device).long()
        else:
            self.verts_template = verts.to(device).float()
            self.faces = faces.to(device).long()

        self.axis = axis.to(device).float().view(1, 3)

        # Normalize mesh (Center and Scale to unit sphere), TODO rethink
        #center = self.verts_template.mean(dim=0, keepdim=True)
        #self.verts_template = self.verts_template - center
        #scale = self.verts_template.norm(dim=1).max()
        #if scale > 0:
        #    self.verts_template = self.verts_template / scale
        #self.verts_template = self.verts
        # --- Mask Setup ---
        if isinstance(mask, torch.Tensor):
            mask_t = mask
        else:
            mask_t = torch.from_numpy(mask)
        mask_t = mask_t.float()
        if mask_t.max() > 1.0:
            mask_t = mask_t / 255.0
        # store mask on device for potential visualization
        self.mask = mask_t.to(device)

        # Pre-compute 2D edge points of the target silhouette (Chamfer targets).
        # These are kept constant and used as the reference point cloud in image space.
        mask_np = (mask_t.detach().cpu().numpy() > 0.5).astype(np.bool_)
        H, W = mask_np.shape

        # Simple 4-neighborhood boundary extraction in numpy (no SciPy dependency)
        edges = np.zeros_like(mask_np, dtype=bool)
        # Up
        shifted = np.zeros_like(mask_np, dtype=bool)
        shifted[:-1, :] = mask_np[1:, :]
        edges |= mask_np & (~shifted)
        # Down
        shifted = np.zeros_like(mask_np, dtype=bool)
        shifted[1:, :] = mask_np[:-1, :]
        edges |= mask_np & (~shifted)
        # Left
        shifted = np.zeros_like(mask_np, dtype=bool)
        shifted[:, :-1] = mask_np[:, 1:]
        edges |= mask_np & (~shifted)
        # Right
        shifted = np.zeros_like(mask_np, dtype=bool)
        shifted[:, 1:] = mask_np[:, :-1]
        edges |= mask_np & (~shifted)

        ys, xs = np.where(edges)
        if len(xs) == 0:
            # Fallback: if no clear edges, use all foreground pixels.
            ys, xs = np.where(mask_np)

        mask_edge_pts = np.stack([xs, ys], axis=1).astype(np.float32)  # (N, 2) in pixel coords
        self.mask_edge_points = torch.from_numpy(mask_edge_pts).to(device)  # (N, 2)

        H, W = image_size
        self.image_size = image_size
        #print("Image size:", image_size)
        #print("principal_point:", principal_point)
        # --- Camera ---
        if principal_point is None:
            principal_point = ((W / 2.0, H / 2.0),)
        else:
            principal_point = (principal_point,)

        self.cameras = PerspectiveCameras(
            focal_length=((focal_length, focal_length),),
            principal_point=principal_point,
            image_size=((H, W),),
            in_ndc=False,
            device=device,
        )

        # --- Renderer ---
        sigma = 1e-4
        raster_settings = RasterizationSettings(
            image_size=(H, W),
            blur_radius=np.log(1. / 1e-4 - 1.) * sigma,
            faces_per_pixel=50,
            bin_size=0,
        )

        self.renderer = MeshRenderer(
            rasterizer=MeshRasterizer(
                cameras=self.cameras,
                raster_settings=raster_settings,
            ),
            shader=SoftSilhouetteShader(),
        )

        # --- Parameters ---

        # 1. Rotation: Placeholder
        if init_rot_6d is None:
            rot6d_init = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]], device=device)
        else:
            rot6d_init = init_rot_6d.to(device)
            
        self.rot_6d = nn.Parameter(rot6d_init.clone())
        self.rot_6d_prior = rot6d_init.detach().clone()

        # 2. Translation: Initialize Z=2.0 (Good standard distance)
        self.trans = nn.Parameter(torch.tensor([[0.0, 0.0, 2.0]], device=device))

        # 3. Articulation: Unlocked (starts at 0.0)
        val = 0.0
        self.arti = nn.Parameter(
            torch.tensor([[val]], device=device), 
            requires_grad=True # CONTROL TO ENABLE ARTICULATION
        )

        # --- Optimizer ---
        self.optimizer = torch.optim.Adam(
            [
                {"params": [self.rot_6d], "lr": lr_rot},
                {"params": [self.trans], "lr": lr_trans},
                {"params": [self.arti], "lr": lr_arti}, # CONTROL TO ENABLE ARTICULATION
            ]
        )

        # Debug: Save edges to verify computation
        _outputs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
        os.makedirs(_outputs_dir, exist_ok=True)
        self.debug_save_edge_points(os.path.join(_outputs_dir, "debug_edges.png"))

    def debug_save_edge_points(self, path="debug_edges.png"):
        H, W = self.image_size
        # Create black image
        img = np.zeros((H, W), dtype=np.uint8)
        
        if self.mask_edge_points.shape[0] > 0:
            pts = self.mask_edge_points.detach().cpu().numpy().astype(int)
            # pts is (x, y). Clip to image bounds just in case
            pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
            
            # Set pixels to white
            img[pts[:, 1], pts[:, 0]] = 255
            
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        imwrite(path, img)
        print(f"Saved debug edges to: {path}")

    def apply_articulation(self, verts):
        # Constraint handled in optimization loop
        angle = self.arti * self.max_arti_rad #20 * torch.pi / 180.0
        axis_angle = self.axis * angle
        #print("Articulation angle (axis):", axis_angle)
        R_arti = axis_angle_to_matrix(axis_angle)[0]
        bottom = verts[: self.delimiter]
        top = verts[self.delimiter :]
        top_rot = (R_arti @ top.T).T
        return torch.cat([bottom, top_rot], dim=0)

    def rot6d_to_matrix(self, x):
        a1 = x[..., 0:3]
        a2 = x[..., 3:6]
        b1 = a1 / (a1.norm(dim=-1, keepdim=True) + 1e-8)
        proj = (b1 * a2).sum(dim=-1, keepdim=True)
        b2 = a2 - proj * b1
        b2 = b2 / (b2.norm(dim=-1, keepdim=True) + 1e-8)
        b3 = torch.cross(b1, b2, dim=-1)
        return torch.stack((b1, b2, b3), dim=-1)

    def compute_loss(self):
        H, W = self.image_size
        
        # Get rendered silhouette and vertices
        predicted_silhouette, verts = self.forward(render=True)

        # --- Chamfer distance in 2D image space ---
        # Project transformed mesh vertices into screen (pixel) coordinates.
        verts_world = verts.unsqueeze(0)  # (1, V, 3)
        verts_screen = self.cameras.transform_points_screen(
            verts_world, image_size=self.image_size
        )[0, :, :2]  # (V, 2), x/y in pixels

        # 1. Chamfer Distance Loss (symmetric)
        # Both directions:
        #   (a) for each mask edge point, find nearest mesh vertex  -> coverage of mask by mesh
        #   (b) for each mesh vertex,     find nearest mask edge point -> mesh stays close to mask
        dists = torch.cdist(verts_screen, self.mask_edge_points)  # (V, M)
        loss_mask_to_mesh = dists.min(dim=0).values.mean()  # each mask point -> nearest vertex
        #loss_mesh_to_mask = dists.min(dim=1).values.mean()  # each vertex -> nearest mask point
        loss_tgt = loss_mask_to_mesh

        #   IoU still contributes to the loss value
        intersection = (predicted_silhouette * self.mask).sum()
        union = (predicted_silhouette + self.mask - predicted_silhouette * self.mask).sum()
        iou = intersection / (union + 1e-6)
        loss_iou = 1.0 - iou

        # Weighting: Since loss_tgt is in pixels (e.g. 0-100), and loss_iou is (0-1),
        # we scale loss_iou to make it significant.
        loss = self.w_chamfer * loss_tgt + self.w_iou * loss_iou

        loss_contact = 0.0
        if self.hand_contact_points_3d is not None and len(self.hand_contact_points_3d) > 0:
            hand_pts = self.hand_contact_points_3d.to(self.device).unsqueeze(0)
            valid_indices = [idx for idx in self.contact_target_indices if idx < verts_world.shape[1]]
            if len(valid_indices) > 0:
                target_verts_world = verts_world[:, valid_indices, :]
                dists = torch.cdist(hand_pts, target_verts_world)
            else:
                dists = torch.cdist(hand_pts, verts_world)
            loss_contact = dists.min(dim=2).values.mean()
            loss = loss + self.w_contact * loss_contact
        return loss, loss_tgt, loss_iou, loss_contact

    def initialize_pose(self, search_rot=True, search_trans=True, verbose=True, step_rot=90):
        if not search_rot and not search_trans:
            if verbose:
                print("Skipping initialization search (using provided/default pose).")
            return

        if verbose:
            print(f"Initializing pose (Search Rot: {search_rot}, Search Trans: {search_trans})...")
        best_loss = float('inf')
        best_rot = None
        best_trans = None
        best_angles = None
        
        # 1. Estimate Mask Centroid (needed if search_trans is True)
        if search_trans:
            if self.mask_edge_points.shape[0] > 0:
                # (N, 2) -> mean -> (2,) [x, y]
                mask_center = self.mask_edge_points.mean(dim=0)
                cx_mask, cy_mask = mask_center[0].item(), mask_center[1].item()
            else:
                # Fallback to image center
                H, W = self.image_size
                cx_mask, cy_mask = W / 2.0, H / 2.0

            # Camera intrinsics
            # self.cameras.focal_length is (N, 2) or (N, 1)
            # We assume square pixels and single focal length for simplicity here
            f = self.cameras.focal_length[0, 0].item()
            pp = self.cameras.principal_point[0] # (cx, cy)
            pp_x, pp_y = pp[0].item(), pp[1].item()

        # 2. Define Search Space
        
        # Rotations
        if search_rot:
            angles = np.arange(0, 360, step_rot)
            rot_combinations = list(itertools.product(angles, angles, angles))
        else:
            # Use current rotation only
            rot_combinations = [None]
        
        # Depths (Z)
        if search_trans:
            z_values = [1.0]
        else:
            z_values = [] # Won't be used directly in loop if we handle it right
        
        # Calculate total combinations for print
        num_rot = len(rot_combinations)
        num_trans = len(z_values) if search_trans else 1
        total_comb = num_rot * num_trans
        if verbose:
            print(f"Evaluating {total_comb} poses...")
        
        with torch.no_grad():
            orig_rot = self.rot_6d.clone()
            orig_trans = self.trans.clone()
            
            # Pre-calculate translations for each Z if searching trans
            trans_candidates = []
            if search_trans:
                for z in z_values:
                    tx = (cx_mask - pp_x) * z / f
                    ty = (cy_mask - pp_y) * z / f
                    trans_candidates.append(torch.tensor([[tx, ty, z]], device=self.device))
            else:
                trans_candidates = [orig_trans]

            for i, rot_item in enumerate(rot_combinations):
                if search_rot:
                    ax, ay, az = rot_item
                    rx = ax * np.pi / 180.0
                    ry = ay * np.pi / 180.0
                    rz = az * np.pi / 180.0
                    
                    euler = torch.tensor([[rx, ry, rz]], device=self.device)
                    R = euler_angles_to_matrix(euler, "XYZ")
                    rot_6d = matrix_to_rotation_6d(R)
                    
                    # Set Rotation
                    self.rot_6d.data.copy_(rot_6d)
                else:
                    # Keep original rotation
                    self.rot_6d.data.copy_(orig_rot)
                    rot_6d = orig_rot # for saving best
                
                # Check each Z candidate
                for trans_tensor in trans_candidates:
                    self.trans.data.copy_(trans_tensor)
                    
                    # Compute loss
                    loss, _, _, _ = self.compute_loss()
                    
                    if loss.item() < best_loss:
                        best_loss = loss.item()
                        best_rot = rot_6d.clone()
                        best_trans = trans_tensor.clone()
                        if search_rot:
                            best_angles = rot_item
            
            # Set to best
            if best_rot is not None:
                self.rot_6d.data.copy_(best_rot)
                self.trans.data.copy_(best_trans)
                if verbose:
                    print(f"Selected best initialization with loss {best_loss:.4f}")
                    if best_angles:
                        print(f"Best Rotation (Euler XYZ deg): {best_angles}")
                    print(f"Best Trans: {best_trans.cpu().numpy()}")
            else:
                self.rot_6d.data.copy_(orig_rot)
                self.trans.data.copy_(orig_trans)

    def forward(self, render=False):
        verts = self.verts_template
        verts = self.apply_articulation(verts)
        R = self.rot6d_to_matrix(self.rot_6d)[0]
        verts = (R @ verts.T).T + self.trans

        if render:
            meshes = Meshes(verts=[verts], faces=[self.faces])
            rendered = self.renderer(meshes)
            return rendered[..., 3][0], verts

        return None, verts

    def debug_save_silhouette(self, path="debug_silhouette.png"):
        """Render the current mesh pose once and save the silhouette to disk.

        Useful to check if the mesh is visible at all for the current
        camera, rotation, and translation settings.
        """
        with torch.no_grad():
            sil, _ = self.forward(render=True)
            sil = sil.detach().cpu().numpy()
        sil_uint8 = (sil.clip(0.0, 1.0) * 255).astype("uint8")
        # Ensure the directory exists
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        imwrite(path, sil_uint8)
        print(f"Saved debug silhouette to: {path}")

    def _run_optimization_loop(self, out_dir=None, log_file=None, run_label=""):
        final_loss = float('inf')

        for i in range(self.num_iters):
            self.optimizer.zero_grad()
            loss, loss_tgt, loss_iou, loss_contact = self.compute_loss()
            loss.backward()
            self.optimizer.step()
            
            # Project articulation to [0, 1]
            with torch.no_grad():
                self.arti.data.clamp_(0.0, 1.0)

            final_loss = loss.item()

            if i % 10 == 9 or i == 0:
                loss_contact_val = loss_contact if isinstance(loss_contact, float) else loss_contact.item()
                print(f"loss at iteration {i}: {loss.item():.4f} (Tgt={loss_tgt.item():.4f}, IoU={loss_iou.item():.4f}, Contact={loss_contact_val:.4f})")

                if log_file is not None:
                    with torch.no_grad():
                        R = self.rot6d_to_matrix(self.rot_6d)[0]
                        rot_aa = matrix_to_axis_angle(R.unsqueeze(0))[0]
                        rot_deg = rot_aa * 180.0 / torch.pi
                        rx, ry, rz = rot_deg[0].item(), rot_deg[1].item(), rot_deg[2].item()
                        tx, ty, tz = self.trans[0, 0].item(), self.trans[0, 1].item(), self.trans[0, 2].item()
                        arti_deg = (self.arti[0, 0] * self.max_arti_rad * 180.0 / torch.pi).item()
                    log_file.write(
                        f"{run_label}iter={i:04d}  "
                        f"loss={loss.item():.6f}  loss_tgt={loss_tgt.item():.6f}  "
                        f"loss_iou={loss_iou.item():.6f}  loss_contact={loss_contact_val:.6f}  "
                        f"rot_aa_deg=({rx:.3f},{ry:.3f},{rz:.3f})  "
                        f"trans=({tx:.4f},{ty:.4f},{tz:.4f})  "
                        f"arti_deg={arti_deg:.3f}\n"
                    )
                    log_file.flush()

        return final_loss

    def optimize(self, out_dir: str = None, search_rot: bool = True, search_trans: bool = True, log_file=None, step_rot: int = 90):
        """Run the optimization loop.

        Args:
            out_dir: Directory where intermediate silhouette images will be saved.
            search_rot: Whether to perform grid search for initial rotation.
            search_trans: Whether to perform grid search for initial translation.
            log_file: Open file object to write per-iteration loss/rotation logs.
        """

        if out_dir is None:
            out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "optim_silhouettes")
        # Create output directory once
        os.makedirs(out_dir, exist_ok=True)

        # Define search space for rotations
        if search_rot:
            angles = np.arange(0, 360, step_rot)
            rot_combinations = list(itertools.product(angles, angles, angles))
        else:
            rot_combinations = [None]

        best_loss = float('inf')
        best_state = None
        best_rot_item = None

        print(f"Starting Full Optimization Search over {len(rot_combinations)} rotations...")

        for i, rot_item in enumerate(rot_combinations):
            # 0. reset arti
            self.arti.data.fill_(0.0) # CONTROL TO ENABLE ARTICULATION
            # 1. Set Initial Rotation
            if rot_item is not None:
                ax, ay, az = rot_item
                rx = ax * np.pi / 180.0
                ry = ay * np.pi / 180.0
                rz = az * np.pi / 180.0
                euler = torch.tensor([[rx, ry, rz]], device=self.device)
                R = euler_angles_to_matrix(euler, "XYZ")
                rot_6d_init = matrix_to_rotation_6d(R)
                self.rot_6d.data.copy_(rot_6d_init)
            
            # 2. Initialize Translation (Search best Z for this rotation)
            self.initialize_pose(search_rot=False, search_trans=search_trans, verbose=False, step_rot=step_rot)

            # 3. Run Optimization for this initialization
            # Reset optimizer
            self.optimizer = torch.optim.Adam(
                [
                    {"params": [self.rot_6d], "lr": self.lr_rot},
                    {"params": [self.trans], "lr": self.lr_trans},
                    {"params": [self.arti], "lr": self.lr_arti}, # CONTROL TO ENABLE ARTICULATION
                ]
            )
            
            # Run the loop
            run_label = f"run={i+1:02d}  rot={rot_item}  "
            loss = self._run_optimization_loop(out_dir=None, log_file=log_file, run_label=run_label)
            
            print(f"Run {i+1}/{len(rot_combinations)} (Rot: {rot_item}): Final Loss = {loss:.4f}")

            if loss < best_loss:
                best_loss = loss
                best_state = {
                    'rot_6d': self.rot_6d.detach().clone(),
                    'trans': self.trans.detach().clone(),
                    'arti': self.arti.detach().clone() # CONTROL TO ENABLE ARTICULATION
                }
                best_rot_item = rot_item

        print(f"##########Best Loss: {best_loss:.4f} with Rotation: {best_rot_item}, Articulation: {best_state['arti'].item()*self.max_arti_rad*180.0/torch.pi:.2f} deg")

        # Restore best state
        if best_state is not None:
            self.rot_6d.data.copy_(best_state['rot_6d'])
            self.trans.data.copy_(best_state['trans'])
            self.arti.data.copy_(best_state['arti']) # CONTROL TO ENABLE ARTICULATION

        #print("R (6D) in initial estimation", self.rot_6d)

        # Save final best silhouette
        self.debug_save_silhouette(path=os.path.join(out_dir, "best_final_silhouette.png"))

        with torch.no_grad():
            R_final = self.rot6d_to_matrix(self.rot_6d)
            rot_axis_angle = matrix_to_axis_angle(R_final)[0:1]
            fitted_silhouette, _ = self.forward(render=True)

        return rot_axis_angle.detach(), self.trans.detach(), self.arti.detach(), best_loss, fitted_silhouette.detach(), self.rot_6d.detach()
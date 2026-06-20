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
    BlendParams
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


class RefinementSilhouetteOptimizer(nn.Module):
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
        num_iters=1000,
        lr=1e-2,
        init_rot=None,
        init_trans=None,
        init_arti=0.0,
        w_chamfer=1.0,
        w_iou=20.0,
        hand_contact_points_3d=None,
        w_contact=100.0,
        contact_target_indices=None,
        simplify=False,
    ):
        super().__init__()
        self.device = device
        self.num_iters = num_iters
        self.delimiter = delimiter
        self.w_chamfer = w_chamfer
        self.w_iou = w_iou
        self.w_contact = w_contact
        self.hand_contact_points_3d = hand_contact_points_3d
        self.contact_target_indices = contact_target_indices if contact_target_indices is not None else [6822, 1948, 10206, 2620, 7714, 3035]

        self.lr_trans = lr
        self.lr_trans_z = lr
        self.lr_rot = lr
        self.arti = init_arti
        self.max_arti_rad = 90.0 * torch.pi / 180.0  # Max articulation angle in radians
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
        # --- Camera ---
        principal_point = ((W / 2.0, H / 2.0),)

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
            shader=SoftSilhouetteShader(
                blend_params=BlendParams(sigma=sigma, gamma=sigma)
            ),
        )

        # --- Parameters ---

        self.init_rot = init_rot.to(device)
            
        if isinstance(init_trans, torch.Tensor):
            t_val = init_trans.detach().clone().to(device)
        else:
            t_val = torch.tensor(init_trans.detach().clone(), device=device)
        if t_val.ndim == 1:
            t_val = t_val.unsqueeze(0)
        self.trans = nn.Parameter(t_val)
        self.rot_6d = nn.Parameter(self.init_rot)

        # --- Optimizer ---
        self.optimizer = torch.optim.Adam(
            [
                {"params": [self.rot_6d], "lr": self.lr_rot},
                {"params": [self.trans], "lr": self.lr_trans},
                #{"params": [self.arti], "lr": lr_arti},
            ]
        )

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

        # 2. IoU Loss
        intersection = (predicted_silhouette * self.mask).sum()
        union = (predicted_silhouette + self.mask - predicted_silhouette * self.mask).sum()
        iou = intersection / (union + 1e-6)
        loss_iou = 1.0 - iou

        # Weighting: Since loss_tgt is in pixels (e.g. 0-100), and loss_iou is (0-1),
        # we scale loss_iou to make it significant.
        loss = self.w_chamfer * loss_tgt + self.w_iou * loss_iou            

        loss_contact = 0.0
        
        if self.hand_contact_points_3d is not None and len(self.hand_contact_points_3d) > 0:
            # verts_world is (1, V, 3)
            # hand_contact_points_3d is (N, 3)
            # We want distance from each hand contact point to the nearest object vertex
            hand_pts = self.hand_contact_points_3d.to(self.device).unsqueeze(0) # (1, N, 3)
            
            valid_indices = [idx for idx in self.contact_target_indices if idx < verts_world.shape[1]]
            
            if len(valid_indices) > 0:
                target_verts_world = verts_world[:, valid_indices, :]
                dists = torch.cdist(hand_pts, target_verts_world)
            else:
                dists = torch.cdist(hand_pts, verts_world) # (1, N, V)
                
            loss_contact = dists.min(dim=2).values.mean()
            loss = loss + self.w_contact * loss_contact
        """
        iou_debug = {
            'sil_min': sil_detached.min().item(),
            'sil_max': sil_detached.max().item(),
            'sil_sum': sil_detached.sum().item(),
            'sil_count': (sil_detached > 0.5).sum().item(),
            'mask_sum': self.mask.sum().item(),
            'mask_count': (self.mask > 0.5).sum().item(),
            'intersection': intersection.item(),
            'union': union.item(),
        }
        """
        return loss, loss_tgt, loss_iou, predicted_silhouette, loss_contact#, iou_debug

    def apply_articulation(self, verts):
        # Constraint handled in optimization loop
        angle = self.arti * self.max_arti_rad #20 * torch.pi / 180.0
        axis_angle = self.axis * angle
        R_arti = axis_angle_to_matrix(axis_angle)[0]
        bottom = verts[: self.delimiter]
        top = verts[self.delimiter :]
        top_rot = (R_arti @ top.T).T
        return torch.cat([bottom, top_rot], dim=0)
    
    def forward(self, render=False):
        verts = self.verts_template
        verts = self.apply_articulation(verts)
        R = self.rot6d_to_matrix(self.rot_6d)[0]
        verts = (R @ verts.T).T + self.trans
        
        if render:
            # Build mesh for rendering
            meshes = Meshes(verts=[verts], faces=[self.faces])
            rendered = self.renderer(meshes)
            return rendered[..., 3][0], verts
            
        return None, verts

    def save_debug_visualization(self, step, out_dir, predicted_silhouette=None):
        import matplotlib.pyplot as plt
        
        # Get projected vertices
        with torch.no_grad():
            _, verts = self.forward(render=False)
            verts_world = verts.unsqueeze(0)
            verts_screen = self.cameras.transform_points_screen(
                verts_world, image_size=self.image_size
            )[0, :, :2]
            
        verts_screen_np = verts_screen.cpu().numpy()
        mask_edge_np = self.mask_edge_points.cpu().numpy()
        
        # Determine grid size based on what we are plotting
        # If predicted_silhouette is provided, we plot 2x2 grid
        # 1. Overlay (existing)
        # 2. Predicted Silhouette
        # 3. Background Mask (1 - Mask)
        # 4. Intersection (Predicted * Background)
        
        if predicted_silhouette is not None:
            fig, axs = plt.subplots(2, 2, figsize=(15, 15))
            ax_overlay = axs[0, 0]
            ax_pred = axs[0, 1]
            ax_bg = axs[1, 0]
            ax_inter = axs[1, 1]
        else:
            fig, ax = plt.subplots(figsize=(10, 10))
            ax_overlay = ax
            
        # 1. Overlay Plot
        # Plot mask as background
        ax_overlay.imshow(self.mask.cpu().numpy(), cmap='gray', alpha=0.3)
        
        # Plot target edges (Red)
        if len(mask_edge_np) > 0:
            ax_overlay.scatter(mask_edge_np[:, 0], mask_edge_np[:, 1], c='red', s=2, label='Target Edges')
            
        # Plot mesh vertices (Blue)
        ax_overlay.scatter(verts_screen_np[:, 0], verts_screen_np[:, 1], c='blue', s=2, alpha=0.5, label='Projected Mesh')
        
        ax_overlay.set_title(f"Step {step}: Mesh Overlay")
        ax_overlay.legend()
        ax_overlay.axis('off')
        
        if predicted_silhouette is not None:
            pred_np = predicted_silhouette.detach().cpu().numpy()
            mask_np = self.mask.detach().cpu().numpy()
            bg_mask_np = 1.0 - mask_np
            intersection_np = pred_np * bg_mask_np
            
            # 2. Predicted Silhouette
            ax_pred.imshow(pred_np, cmap='gray', vmin=0, vmax=1)
            ax_pred.set_title(f"Predicted Silhouette (Max: {pred_np.max():.2f})")
            ax_pred.axis('off')
            
            # 3. Background Mask (1 - GT Mask)
            ax_bg.imshow(bg_mask_np, cmap='gray', vmin=0, vmax=1)
            ax_bg.set_title("Background Mask (1 - GT)")
            ax_bg.axis('off')
            
            # 4. Intersection (False Positive Region)
            im = ax_inter.imshow(intersection_np, cmap='jet', vmin=0, vmax=1) # Use jet/heatmap to see values clearly
            ax_inter.set_title(f"Intersection (False Positive)\nSum: {intersection_np.sum():.2f}, Max: {intersection_np.max():.2f}")
            plt.colorbar(im, ax=ax_inter)
            ax_inter.axis('off')
        
        out_path = os.path.join(out_dir, f"debug_vis_{step:04d}.png")
        plt.savefig(out_path)
        plt.close(fig)

    def _run_optimization_loop(self, debug_out_dir=None):
        if debug_out_dir:
            os.makedirs(debug_out_dir, exist_ok=True)

        final_loss = float('inf')
        final_loss_tgt = 0.0
        final_loss_iou = 0.0
        final_loss_contact = 0.0

        for i in range(self.num_iters):
            self.optimizer.zero_grad()
            loss, loss_tgt, loss_iou, predicted_silhouette, loss_contact = self.compute_loss()
            loss.backward()
            self.optimizer.step()

            final_loss = loss.item()
            final_loss_tgt = loss_tgt.item()
            final_loss_iou = loss_iou.item()
            final_loss_contact = loss_contact if isinstance(loss_contact, float) else loss_contact.item()

            # Save silhouette image every 10 iterations if out_dir is set
            if i % 10 == 0:
                print(f"Iter {i}: Loss={loss.item():.4f} (Tgt={loss_tgt.item():.4f}, IoU={1.0-loss_iou.item():.4f}, IoU_Loss={loss_iou.item():.4f}, Contact={loss_contact if isinstance(loss_contact, float) else loss_contact.item():.4f}), Translation={self.trans.detach().cpu().numpy()}")
                #print(f"  IoU debug: sil=[{iou_debug['sil_min']:.4f}, {iou_debug['sil_max']:.4f}] sil_sum={iou_debug['sil_sum']:.2f} sil_count={iou_debug['sil_count']} mask_sum={iou_debug['mask_sum']:.2f} mask_count={iou_debug['mask_count']} inter={iou_debug['intersection']:.2f} union={iou_debug['union']:.2f}")
                if debug_out_dir:
                    self.save_debug_visualization(i, debug_out_dir, predicted_silhouette)

        return final_loss, final_loss_tgt, final_loss_iou, final_loss_contact

    def optimize(self, debug_out_dir=None):
        if debug_out_dir is None:
            debug_out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
        os.makedirs(debug_out_dir, exist_ok=True)
        loss, loss_chamfer, loss_iou, loss_contact = self._run_optimization_loop(debug_out_dir=debug_out_dir)
        print(f"Refinement Loss: {loss:.4f} (Chamfer={loss_chamfer:.4f}, IoU={loss_iou:.4f}, Contact={loss_contact:.4f}) with Translation: {self.trans.detach().cpu().numpy()}")
        with torch.no_grad():
            R_final = self.rot6d_to_matrix(self.rot_6d)
            rot_axis_angle = matrix_to_axis_angle(R_final)[0:1]
        return (self.trans.detach(), R_final.detach(), self.rot_6d.detach(),
                rot_axis_angle.detach(), loss, loss_chamfer, loss_iou, loss_contact)
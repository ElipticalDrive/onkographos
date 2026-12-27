# Multi-View Splatting Pipeline with Fill-Rate Filtering

Also called: Multi-View Splatting Pipeline

## Overview
This method generates multi-view 2D images from a 3D point cloud by rasterizing points as splats, then filters the resulting views based on pixel coverage density [S1, unofficial]. It distinguishes itself from standard splatting by explicitly discarding views with insufficient fill rate, ensuring structured output quality for downstream tasks like dataset generation [S1, unofficial].

## How it works
**Inputs:**
- Point cloud data: tuple $(\mathbf{xyz}, \mathbf{rgb}, \mathbf{label})$ loaded from a `.pt` file [S1, unofficial].
- Camera configuration: trajectory parameters and intrinsic/extrinsic matrices [S1, unofficial].
- Parameters: `splat_radius` (default 2, covering a $5 \times 5$ disk), `min_fill_rate` (default 0.30), viewport width $W$, height $H$ [S1, unofficial].

**Outputs:**
- For each kept view: camera pose, color image (JPEG), label image (16-bit PNG), color-mapped label (PNG), and index map (`.npy`) [S1, unofficial].
- Intrinsics from the first kept view saved to `intrinsic.txt` [S1, unofficial].

**Data Structures:**
- `CameraPose`: Dataclass containing `extrinsics` (Tensor $[4,4]$), `intrinsics` (Tensor $[4]$), `position` (tuple), `target` (tuple), `pitch_deg` (float) [S1, unofficial].
- `SplattingRenderer`: Holds the point cloud and rendering state [S1, unofficial].

**Steps:**
1. **Load Data:** Load point cloud $(\mathbf{xyz}, \mathbf{rgb}, \mathbf{label})$ using `torch.load` [S1, unofficial].
2. **Generate Poses:** Compute camera poses using `generate_trajectory(xyz, config, device=torch.device("cpu"))` [S1, unofficial].
3. **Batch Poses:** Extract intrinsics and extrinsics into batches via `poses_to_batch(poses)` [S1, unofficial].
4. **Initialize Renderer:** Create `SplattingRenderer` with `cam_batch`, `splat_radius`, and device [S1, unofficial].
5. **Load Point Cloud:** Pass $(\mathbf{xyz}, \mathbf{rgb}, \mathbf{label})$ to `renderer.load_pointcloud()` [S1, unofficial].
6. **Render Views:** Call `renderer.render_all(intr_batch, extr_batch, W, H)` to get `color_list`, `label_list`, `index_list` [S1, unofficial].
7. **Compute Fill Rates:** For each view $i$, calculate fill rate $f_i = \frac{1}{H \cdot W} \sum_{x,y} \mathbb{I}(\text{index}_i[x,y] \ge 0)$ [S1, unofficial].
8. **Filter Views:** Keep indices $i$ where $f_i \ge \text{min\_fill\_rate}$ [S1, unofficial].
9. **Save Outputs:** For each kept view, save pose, color, label, mapped label, and index map [S1, unofficial]. If no views meet the threshold, print a warning and skip saving [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np
from typing import List, Tuple, Dict, Any

def generate_trajectory(xyz: torch.Tensor, config: Dict[str, Any], device: torch.device) -> List[Dict[str, torch.Tensor]]:
    """Generate camera poses from point cloud center and config [G]."""
    poses = []
    num_views = config.get("num_views", 10)
    radius = config.get("radius", 10.0)
    for i in range(num_views):
        angle = 2 * np.pi * i / num_views
        pos = torch.tensor([radius * np.cos(angle), radius * np.sin(angle), 0.0], device=device)
        extr = torch.eye(4, device=device)
        extr[:3, 3] = pos
        intr = torch.tensor([config.get("focal", 500.0), config.get("width", 512), config.get("height", 512), 0.0], device=device)
        poses.append({"extr": extr, "intr": intr})
    return poses

def poses_to_batch(poses: List[Dict[str, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract intrinsics and extrinsics into batched tensors [G]."""
    intr_batch = torch.stack([p["intr"] for p in poses])
    extr_batch = torch.stack([p["extr"] for p in poses])
    return intr_batch, extr_batch

class SplattingRenderer:
    def __init__(self, cam_batch: int, splat_radius: int, device: str):
        self.cam_batch = cam_batch
        self.splat_radius = splat_radius
        self.device = torch.device(device)
        self.xyz = self.rgb = self.label = None

    def load_pointcloud(self, xyz: torch.Tensor, rgb: torch.Tensor, label: torch.Tensor):
        self.xyz = xyz.to(self.device)
        self.rgb = rgb.to(self.device)
        self.label = label.to(self.device)

    def render_all(self, intr_batch: torch.Tensor, extr_batch: torch.Tensor, W: int, H: int) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        color_list, label_list, index_list = [], [], []
        M = intr_batch.shape[0]
        point_ids = torch.arange(self.xyz.shape[0], device=self.device, dtype=torch.int32)
        for start in range(0, M, self.cam_batch):
            end = min(start + self.cam_batch, M)
            sub_intr = intr_batch[start:end]
            sub_extr = extr_batch[start:end]
            uv, depths, visible = self._project_batch(sub_intr, sub_extr, W, H)
            for j in range(end - start):
                c, l, idx = self._assemble_view(uv[:, :, j], depths[:, :, j], visible[:, :, j], W, H, point_ids)
                color_list.append(c)
                label_list.append(l)
                index_list.append(idx)
        return color_list, label_list, index_list

    def _project_batch(self, intr: torch.Tensor, extr: torch.Tensor, W: int, H: int):
        """Project points to 2D using standard perspective projection [G]."""
        N = self.xyz.shape[0]
        xyz_h = torch.cat([self.xyz, torch.ones(N, 1, device=self.device)], dim=1)
        cam_xyz = torch.matmul(xyz_h, extr.transpose(0, 1))
        # Standard projection: uv = (K * P * X)[:2] / Z
        uv = (intr[:, 0] * cam_xyz[:, 0] / cam_xyz[:, 2] + intr[:, 2], intr[:, 1] * cam_xyz[:, 1] / cam_xyz[:, 2] + intr[:, 3])
        uv = torch.stack(uv, dim=1)
        depths = cam_xyz[:, 2]
        visible = (depths > 0).float()
        return uv, depths.unsqueeze(1), visible.unsqueeze(1)

    def _assemble_view(self, uv: torch.Tensor, depths: torch.Tensor, visible: torch.Tensor, W: int, H: int, point_ids: torch.Tensor):
        """Rasterize points to canvas using sort-unique depth handling [S1, unofficial]."""
        N = uv.shape[0]
        mask = visible.squeeze(-1) > 0
        uv_vis = uv[mask]
        depths_vis = depths[mask]
        ids_vis = point_ids[mask]
        rgb_vis = self.rgb[mask]
        label_vis = self.label[mask]

        if uv_vis.numel() == 0:
            return np.zeros((H, W, 3), dtype=np.uint8), np.zeros((H, W), dtype=np.uint8), np.full((H, W), -1, dtype=np.int32)

        px = (uv_vis[:, 0] * 0.5 + 0.5) * W
        py = (uv_vis[:, 1] * 0.5 + 0.5) * H
        px = torch.clamp(px.long(), 0, W - 1)
        py = torch.clamp(py.long(), 0, H - 1)

        r = self.splat_radius
        offsets = torch.arange(-r, r + 1, device=self.device)
        grid_x, grid_y = torch.meshgrid(offsets, offsets, indexing='ij')
        flat_offsets = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1)
        expanded_px = (px.unsqueeze(1) + flat_offsets[:, 0]).view(-1)
        expanded_py = (py.unsqueeze(1) + flat_offsets[:, 1]).view(-1)
        expanded_depths = depths_vis.unsqueeze(1).repeat(1, (2*r+1)**2).view(-1)
        expanded_ids = ids_vis.unsqueeze(1).repeat(1, (2*r+1)**2).view(-1)
        expanded_rgb = rgb_vis.unsqueeze(1).repeat(1, (2*r+1)**2, 1).view(-1, 3)
        expanded_labels = label_vis.unsqueeze(1).repeat(1, (2*r+1)**2).view(-1)

        expanded_px = torch.clamp(expanded_px, 0, W - 1)
        expanded_py = torch.clamp(expanded_py, 0, H - 1)

        flat_exp = expanded_py * W + expanded_px

        d_src = expanded_depths
        sort_key = flat_exp.float() * (d_src.max().item() + 1.0) + d_src
        _, order = torch.sort(sort_key)
        flat_sorted = flat_exp[order]
        keep = torch.ones(flat_exp.shape[0], device=self.device, dtype=torch.bool)
        if flat_exp.shape[0] > 1:
            keep[1:] = flat_sorted[1:] != flat_sorted[:-1]
        order = order[keep]

        winner_src = expanded_ids[order]
        winner_flat = flat_sorted[order]
        winner_rgb = expanded_rgb[order]
        winner_labels = expanded_labels[order]

        color_img = np.zeros((H, W, 3), dtype=np.uint8)
        label_img = np.zeros((H, W), dtype=np.uint8)
        index_map = np.full((H, W), -1, dtype=np.int32)

        color_img[winner_flat // W, winner_flat % W] = (winner_rgb.cpu().numpy() * 255).astype(np.uint8)
        label_img[winner_flat // W, winner_flat % W] = winner_labels.cpu().numpy().astype(np.uint8)
        index_map[winner_flat // W, winner_flat % W] = winner_src.cpu().numpy()

        return color_img, label_img, index_map

def multi_view_splatting_pipeline(
    point_cloud_path: str,
    config: Dict[str, Any],
    W: int,
    H: int,
    splat_radius: int = 2,
    min_fill_rate: float = 0.30,
    device: str = "cpu"
) -> None:
    data = torch.load(point_cloud_path)
    xyz, rgb, label = data['xyz'], data['rgb'], data['label']
    
    poses = generate_trajectory(xyz, config, device=torch.device(device))
    intr_batch, extr_batch = poses_to_batch(poses)
    
    renderer = SplattingRenderer(cam_batch=1, splat_radius=splat_radius, device=device)
    renderer.load_pointcloud(xyz, rgb, label)
    
    color_list, label_list, index_list = renderer.render_all(intr_batch, extr_batch, W, H)
    
    fill_rates = [(idxm >= 0).mean() for idxm in index_list]
    kept_indices = [i for i, f in enumerate(fill_rates) if f >= min_fill_rate]
    
    if not kept_indices:
        print("Warning: No views meet the minimum fill rate threshold.")
        return
    
    first_kept = kept_indices[0]
    np.savetxt("intrinsic.txt", intr_batch[first_kept].cpu().numpy())
    
    for i in kept_indices:
        np.savetxt(f"pose_{i}.txt", poses[i]["extr"].cpu().numpy())
        np.save(f"index_{i}.npy", index_list[i])
```

**Edge Cases and Pitfalls:**
- If all views fall below `min_fill_rate`, no output is saved and a warning is printed [S1, unofficial].
- Precision issues in depth sorting may affect which point wins in overlapping splats; the implementation uses a sort-unique strategy on CUDA to ensure deterministic results [S1, unofficial].

## Subtopics

### Plenoptic Point Cloud Rendering
A method to generate multi-view 2D images from a plenoptic point cloud when original captured images are unavailable, using a renderer (e.g., MPEG PccAppRenderer) that interpolates view-dependent colors based on camera alignment [S2, unofficial]. The colour of point $j$ as seen from viewpoint $i$ is computed as a weighted average: $Colour_j = \frac{\sum_i w_i \cdot Colour_i}{\sum_i w_i}$, where $n$ (default 10) controls the sharpness of the weight scaling function [S2, unofficial]. $N_c$ denotes the number of camera viewpoints used to capture the 3D object or scene, determining the size of the plenoptic color vector [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. Standard splatting is faster than EWA splatting, which requires k-nearest neighbour covariance estimation [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Performance:** EWA splatting is significantly more expensive than standard splatting due to covariance estimation [S1, unofficial].
- **Strengths:** Ensures high-quality, dense coverage in output views by filtering sparse ones [S1, unofficial].
- **Limitations:** Computationally intensive for EWA; may discard useful views if `min_fill_rate` is set too high [S1, unofficial].

## Background
This pipeline is used in the DALA-CitywallV3 dataset generation process [S1, unofficial]. It leverages PyTorch and CUDA for efficient point cloud processing and rendering [S1, unofficial].

## Sources
[S1] Luhao03/Point-Splatting-Multi-View-2D-Rendering-Pipeline, https://github.com/Luhao03/Point-Splatting-Multi-View-2D-Rendering-Pipeline, fetched 2026-10-28 (unofficial)
[S2] Transcoding a 3D Gaussian Splatting Model from a Plenoptic Point Cloud or Mesh without the Original Multi-view Images, https://arxiv.org/abs/2605.21051, fetched 2026-10-30 (unofficial)

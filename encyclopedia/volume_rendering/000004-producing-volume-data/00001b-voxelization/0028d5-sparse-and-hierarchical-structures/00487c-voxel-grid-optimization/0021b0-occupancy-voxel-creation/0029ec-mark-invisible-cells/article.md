# Mark Invisible Cells


## Overview
Mark Invisible Cells is a voxel filtering method used to isolate non-zero voxels in sparse volume reconstruction by leveraging calibration mapping and pixel intensities [S1, unofficial]. It sets apart from additive or algebraic initialization methods by using the product of pixel intensities across multiple views to determine voxel significance, effectively reducing the reconstruction domain to only those voxels with non-negligible intensity [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `K`: Camera intrinsics tensor of shape $(N, 3, 3)$ or $(1, 3, 3)$ [S1, unofficial].
    *   `c2w`: Camera-to-world pose tensor of shape $(N, 3, 4)$ or $(N, 4, 4)$ [S1, unofficial].
    *   `width`: Image width in pixels [S1, unofficial].
    *   `height`: Image height in pixels [S1, unofficial].
    *   `near_plane`: Near plane distance. Default: $0.0$ [S1, unofficial].
    *   `chunk`: Chunk size to split cells to avoid Out-Of-Memory (OOM) errors. Default: $32^3$ [S1, unofficial].
*   **Outputs:**
    *   Updates `self.occs` (occupancy mask) where cells not covered by any camera with density are marked as $-1$ [S1, unofficial].

**Data Structures:**
*   `self.grid_coords`: Tensor of grid coordinates for all cells [S1, unofficial].
*   `self.aabbs`: Axis-aligned bounding boxes for each level, shape $(N_{levels}, 6)$ where indices $0:3$ are min and $3:6$ are max [S1, unofficial].
*   `self.cells_per_lvl`: Number of cells per level [S1, unofficial].
*   `self.occs`: Occupancy tensor [S1, unofficial].

**Steps:**
1.  **Validation:**
    *   Assert `K.dim() == 3` and `K.shape[1:] == (3, 3)` [S1, unofficial].
    *   Assert `c2w.dim() == 3` and (`c2w.shape[1:] == (3, 4)` or `c2w.shape[1:] == (4, 4)`) [S1, unofficial].
    *   Assert `K.shape[0] == c2w.shape[0]` or `K.shape[0] == 1` [S1, unofficial].
    *   Set $N_{cams} = \text{c2w.shape}[0]$ [S1, unofficial].

2.  **Camera Matrix Preparation:**
    *   Compute world-to-camera rotation: $R_{w2c} = \text{c2w}[:, :3, :3]^T$. Shape: $(N_{cams}, 3, 3)$ [S1, unofficial].
    *   Compute world-to-camera translation: $T_{w2c} = -R_{w2c} @ \text{c2w}[:, :3, 3:]$. Shape: $(N_{cams}, 3, 1)$ [S1, unofficial].

3.  **Iteration over Levels and Cells:**
    *   Get all cell indices per level: `lvl_indices = self._get_all_cells()` [S1, unofficial].
    *   For each level `lvl` and corresponding `indices` in `lvl_indices`:
        *   Retrieve grid coordinates: `grid_coords = self.grid_coords[indices]` [S1, unofficial].
        *   Iterate `i` from $0$ to `len(indices)` with step `chunk`:
            *   Set `x = grid_coords[i : i + chunk] / (\text{self.resolution} - 1)` [S1, unofficial].
            *   Set `indices_chunk = indices[i : i + chunk]` [S1, unofficial].

4.  **Coordinate Transformation:**
    *   Convert voxel coordinates $[0, 1]^3$ to world space:
        $$xyzs_w = (\text{self.aabbs}[lvl, :3] + x \times (\text{self.aabbs}[lvl, 3:] - \text{self.aabbs}[lvl, :3])).T$$
        Shape: $(3, \text{chunk})$ [S1, unofficial].
    *   Transform to camera space:
        $$xyzs_c = R_{w2c} @ xyzs_w + T_{w2c}$$
        Shape: $(N_{cams}, 3, \text{chunk})$ [S1, unofficial].

5.  **Projection and Masking:**
    *   Project to UV: $uvd = K @ xyzs_c$. Shape: $(N_{cams}, 3, \text{chunk})$ [S1, unofficial].
    *   Normalize UV: $uv = uvd[:, :2] / uvd[:, 2:]$. Shape: $(N_{cams}, 2, \text{chunk})$ [S1, unofficial].
    *   Compute `in_image` mask:
        $$(uvd[:, 2] \ge 0) \ \& \ (uv[:, 0] \ge 0) \ \& \ (uv[:, 0] < \text{width}) \ \& \ (uv[:, 1] \ge 0) \ \& \ (uv[:, 1] < \text{height})$$
        Shape: $(N_{cams}, \text{chunk})$ [S1, unofficial].
    *   Compute `covered_by_cam` mask:
        $$(uvd[:, 2] \ge \text{near_plane}) \ \& \ \text{in\_image}$$
        Shape: $(N_{cams}, \text{chunk})$ [S1, unofficial].
    *   Compute `count`:
        $$\text{count} = \frac{\text{covered\_by\_cam.sum}(0)}{N_{cams}}$$
        Shape: $(\text{chunk})$ [S1, unofficial].
    *   Compute `too_near_to_cam` mask:
        $$(uvd[:, 2] < \text{near_plane}) \ \& \ \text{in\_image}$$
        Shape: $(N_{cams}, \text{chunk})$ [S1, unofficial].
    *   Compute `too_near_to_any_cam`:
        $$\text{too\_near\_to\_any\_cam} = \text{too\_near\_to\_cam.any}(0)$$
        Shape: $(\text{chunk})$ [S1, unofficial].
    *   Compute `valid_mask`:
        $$\text{valid\_mask} = (\text{count} > 0) \ \& \ (\sim \text{too\_near\_to\_any\_cam})$$
        Shape: $(\text{chunk})$ [S1, unofficial].

6.  **Update Occupancy:**
    *   Set `cell_ids_base = lvl * self.cells_per_lvl` [S1, unofficial].
    *   Update occupancy:
        $$\text{self.occs}[\text{cell\_ids\_base} + \text{indices\_chunk}] = \text{torch.where}(\text{valid\_mask}, 0.0, -1.0)$$
        [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mark_invisible_cells(K, c2w, width, height, near_plane=0.0, chunk=32**3):
    # 1. Validation
    assert K.dim() == 3 and K.shape[1:] == (3, 3)
    assert c2w.dim() == 3 and (c2w.shape[1:] == (3, 4) or c2w.shape[1:] == (4, 4))
    assert K.shape[0] == c2w.shape[0] or K.shape[0] == 1
    
    N_cams = c2w.shape[0]
    
    # 2. Camera Matrix Preparation
    # w2c_R shape: (N_cams, 3, 3)
    w2c_R = c2w[:, :3, :3].transpose(2, 1)
    # w2c_T shape: (N_cams, 3, 1)
    w2c_T = -w2c_R @ c2w[:, :3, 3:]
    
    # 3. Iterate over levels and cells
    # Assuming self._get_all_cells(), self.grid_coords, self.aabbs, 
    # self.cells_per_lvl, self.resolution, self.occs are available context
    lvl_indices = self._get_all_cells()
    
    for lvl, indices in lvl_indices.items():
        grid_coords = self.grid_coords[indices]
        
        # Process in chunks
        num_indices = len(indices)
        for i in range(0, num_indices, chunk):
            end_i = min(i + chunk, num_indices)
            x = grid_coords[i:end_i] / (self.resolution - 1)
            indices_chunk = indices[i:end_i]
            
            # 4. Coordinate Transformation
            # xyzs_w shape: (3, chunk_size)
            # self.aabbs[lvl] is (6,) -> [:3] min, [3:] max
            aabb_min = self.aabbs[lvl, :3]
            aabb_max = self.aabbs[lvl, 3:]
            xyzs_w = (aabb_min + x * (aabb_max - aabb_min)).T
            
            # xyzs_c shape: (N_cams, 3, chunk_size)
            xyzs_c = w2c_R @ xyzs_w + w2c_T
            
            # 5. Projection and Masking
            # uvd shape: (N_cams, 3, chunk_size)
            uvd = K @ xyzs_c
            
            # uv shape: (N_cams, 2, chunk_size)
            uv = uvd[:, :2] / uvd[:, 2:]
            
            # in_image shape: (N_cams, chunk_size)
            in_image = (
                (uvd[:, 2] >= 0) & 
                (uv[:, 0] >= 0) & 
                (uv[:, 0] < width) & 
                (uv[:, 1] >= 0) & 
                (uv[:, 1] < height)
            )
            
            # covered_by_cam shape: (N_cams, chunk_size)
            covered_by_cam = (uvd[:, 2] >= near_plane) & in_image
            
            # count shape: (chunk_size,)
            count = covered_by_cam.sum(0) / N_cams
            
            # too_near_to_cam shape: (N_cams, chunk_size)
            too_near_to_cam = (uvd[:, 2] < near_plane) & in_image
            
            # too_near_to_any_cam shape: (chunk_size,)
            too_near_to_any_cam = too_near_to_cam.any(0)
            
            # valid_mask shape: (chunk_size,)
            valid_mask = (count > 0) & (~too_near_to_any_cam)
            
            # 6. Update Occupancy
            cell_ids_base = lvl * self.cells_per_lvl
            self.occs[cell_ids_base + indices_chunk] = torch.where(valid_mask, 0.0, -1.0)
```

## Subtopics

### [Multiplicative Line Of Sight (MLOS)](19996-multiplicative-line-of-sight-mlos.md)
MLOS is a voxel filtering method used to isolate non-zero voxels in sparse volume reconstruction by leveraging calibration mapping and pixel intensities. It sets apart from additive or algebraic initialization methods by using the product of pixel intensities across multiple views to determine voxel significance, effectively reducing the reconstruction domain to only those voxels with non-negligible intensity.

### Unoccupied Tensor Pruning During Training
Prune unoccupied tensors during training [S2]. This leads to negligible quality improvement (0.03dB difference) but increases training time by 22% [S2]. Implementation instead uses a single initial geometry to prune empty space for simplicity and efficiency [S2].

## Operating characteristics
Not given in the sources.

## Background
Origin: Not given in the sources.

## Sources
[S1] Yosshi999/faster-occgrid, https://github.com/Yosshi999/faster-occgrid, fetched 2026-10-24 (unofficial)
[S2] Strivec: Sparse Tri-Vector Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01611, fetched 2026-10-26

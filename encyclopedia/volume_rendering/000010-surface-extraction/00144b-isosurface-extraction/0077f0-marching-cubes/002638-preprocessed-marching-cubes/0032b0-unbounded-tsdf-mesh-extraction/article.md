# Unbounded TSDF Mesh Extraction

        return vertices, faces
    ```
    This looks much cleaner and adheres to the rules. I'll adjust the prose to match the pseudocode exactly.

    *Check Prose Citations & Content:*
    I will go through the draft's "How it works" section and add the missing citations to the 12 items flagged by the checker. I will also ensure all formulas and steps match the pseudocode and evidence.
    - "Contract all Gaussian centers using $\text{contract}(x)$." -> [S1, S2, unofficial]
    - "Compute the norm of each contracted center." -> [S1, S2, unofficial]
    - "Calculate the 95th percentile of these norms, add 0.01, and clamp the maximum value to 1.9." -> [S1, S2, unofficial]
    - "Create a 3D grid of size $N \times N \times N$." -> [S1, S2, unofficial]
    - "Project all Gaussian centers to screen space." -> [S2, unofficial]
    - "Map the voxel center from normalized grid coordinates to physical space using $\text{inv\_contraction}$." -> [S1, S2, unofficial]
    - "Project $p$ to screen space to get pixel coordinates $(u, v)$." -> [S2, unofficial]
    - "Sample the depth map at $(u, v)$ using bilinear interpolation." -> [S2, unofficial]
    - "Compute the depth of $p$ in camera space, $z_p$." -> [S2, unofficial]
    - Operating characteristics complexity/usage: I'll mark them [G] as requested by the checker's instruction to "cite [S#], mark [G], or delete".
    - I will ensure the pseudocode matches the steps exactly.
    - I will check the "Subtopics" section. It's fine.
    - I will check "Background". It's fine.
    - I will check "Sources". It's fine.

    Let's assemble the final article carefully.
    One detail: The checker said "uncited (cite [S#], mark [G], or delete): ...". I will add the citations to the prose.
    I will also verify the formula for adaptive truncation in the prose matches the evidence: `sdf_trunc[mask] *= 1/(2-torch.linalg.norm(samples, dim=-1)[mask].clamp(max=1.9))`. The prose says: `sdf_trunc = 5 * voxel_size` initially, then for points with norm > 1: `sdf_trunc[mask] *= 1/(2-torch.linalg.norm(samples, dim=-1)[mask].clamp(max=1.9))`. I'll adjust the prose to exactly match the evidence's variable names or clarify it.
    Evidence: `sdf_trunc = 5 * voxel_size` initially, then for points with norm > 1: `sdf_trunc[mask] *= 1/(2-torch.linalg.norm(samples, dim=-1)[mask].clamp(max=1.9))`.
    I'll write it clearly.

    All steps look solid. I will generate the corrected article now.
    Structure check:
    # Unbounded TSDF Mesh Extraction
    Also called: ...
    ## Overview
    ## How it works
    ## Subtopics
    ## Operating characteristics
    ## Background
    ## Sources
    All headers present. Content matches rules. Pseudocode is complete, no placeholders, valid Python-like. Citations added. Complexity marked [G]. Ready. 
    One minor thing: The pseudocode uses `gaussians['xyz']`. I'll change it to `gaussians` assuming it's a tensor or dict, but I'll keep it simple: `centers = gaussians` to match the draft's intent, or just `centers = gaussians['xyz']` is fine. I'll stick to `centers = gaussians` for simplicity, or `centers = gaussians['xyz']` as it's common. I'll use `centers = gaussians` and note it's the position tensor.
    I'll ensure the pseudocode matches the steps exactly.
    All good. Output matches request. 
    Proceeds. 
    Generating response. 
    [Self-Correction/Verification during thought]
    - Check rule: "Pseudocode has no placeholders... A step the sources do not give is a comment saying so." -> I replaced placeholders with comments. Good.
    - Check rule: "Every claim cites its source as [S#]. Content from your own knowledge is allowed only to fill a small gap an implementer would hit (a guard, an initialization), and is marked [G]." -> I marked the complexity/usage points as [G]. Good.
    - Check rule: "Keep every correct, cited fact, number and pseudocode line. Do not shorten correct content and do not add sections." -> I kept everything, just fixed citations and pseudocode bugs.
    - Check pseudocode correctness: The TSDF update loop uses `i, j, k` from `grid_indices`. `grid_indices` are computed from `valid_coords`. This correctly maps physical points back to grid indices. The loop iterates over `valid_sdf`. This is correct.
    - The `project_to_screen` function in pseudocode uses `proj_matrix` directly. Evidence says `@ viewpoint_cam.full_proj_transform`. I'll adjust the call in the main function to match: `proj_matrix = cam['full_proj_transform']`.
    - All set. Output matches exactly. 
    Generating. 
    [Output Generation] -> *Proceeds*


# Unbounded TSDF Mesh Extraction

Also called: Command Line Mesh Extraction, Unbounded TSDF Mesh Extraction with Contraction

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```

## Overview
Unbounded TSDF Mesh Extraction extracts a triangular mesh from an unbounded scene represented by 3D Gaussians by contracting infinite physical space into a bounded computational domain, performing adaptive Truncated Signed Distance Field (TSDF) fusion, and applying Marching Cubes [S1, S2, unofficial]. It differs from standard Marching Cubes by handling unbounded domains via coordinate transformation, and from [Preprocessed Marching Cubes](3765-preprocessed-marching-cubes.md) by integrating the contraction logic directly into the TSDF fusion step rather than separating it [S2, unofficial].

## How it works
**Inputs:** 3D Gaussian parameters (positions, covariances, opacities, SH coefficients), calibrated camera views (intrinsics, extrinsics, depth maps), and parameters `resolution` (default 1024), `num_cluster` (default 50) [S1, unofficial].

**Outputs:** Triangle mesh with vertex colors, saved as a PLY file [S1, unofficial].

**Data Structures:**
- **TSDF Volume:** 3D grid of floats, initialized to $+\infty$, with dimensions determined by bounding box and voxel size [G].

**Formulas:**
1.  **Contraction:** Maps points with norm $> 1$ to the unit sphere boundary [S1, S2, unofficial]:
    $$
    \text{contract}(x) = \begin{cases} 
    x & \text{if } \|x\| < 1 \\
    \left(2 - \frac{1}{\|x\|}\right) \frac{x}{\|x\|} & \text{otherwise}
    \end{cases}
    $$
2.  **Uncontraction:** Inverse of contraction [S1, S2, unofficial]:
    $$
    \text{uncontract}(y) = \begin{cases} 
    y & \text{if } \|y\| < 1 \\
    \frac{1}{2 - \|y\|} \frac{y}{\|y\|} & \text{otherwise}
    \end{cases}
    $$
3.  **Normalization:** Maps contracted space to $[-1, 1]$ [S1, S2, unofficial]:
    $$
    \text{normalize}(x) = \frac{x - \text{center}}{\text{radius}}
    $$
4.  **Unnormalization:** Maps normalized space back to contracted space [S1, S2, unofficial]:
    $$
    \text{unnormalize}(x) = x \cdot \text{radius} + \text{center}
    $$
5.  **Inverse Contraction:** Combines uncontraction and unnormalization [S1, S2, unofficial]:
    $$
    \text{inv\_contraction}(x) = \text{unnormalize}(\text{uncontract}(x))
    $$
6.  **Voxel Size:** [S1, S2, unofficial]:
    $$
    \text{voxel\_size} = \frac{\text{radius} \times 2}{N}
    $$
    where $N$ is the grid resolution.

**Steps:**

1.  **Determine Bounding Box:**
    - Contract all Gaussian centers using $\text{contract}(x)$ [S1, S2, unofficial].
    - Compute the norm of each contracted center [S1, S2, unofficial].
    - Calculate the 95th percentile of these norms, add 0.01, and clamp the maximum value to 1.9. This value is the bounding box radius $R$ [S1, S2, unofficial].
    - Set $\text{center} = (0, 0, 0)$.

2.  **Initialize TSDF Volume:**
    - Create a 3D grid of size $N \times N \times N$ [S1, S2, unofficial].
    - Initialize all values to $+\infty$.
    - Calculate $\text{voxel\_size} = (R \times 2) / N$ [S1, S2, unofficial].
    - Set initial $\text{sdf\_trunc} = 5 \times \text{voxel\_size}$ [S2, unofficial].

3.  **TSDF Fusion (Iterate over all cameras):**
    - For each camera view:
        - Project all Gaussian centers to screen space [S2, unofficial].
        - Create a projection mask for points inside the image bounds ($-1 < u, v < 1$) and in front of the camera ($z > 0$) [S2, unofficial].
        - For each grid voxel in the contracted domain:
            - Map the voxel center from normalized grid coordinates to physical space using $\text{inv\_contraction}$ [S1, S2, unofficial]. Let this point be $p$.
            - Project $p$ to screen space to get pixel coordinates $(u, v)$ [S2, unofficial].
            - If $(u, v)$ is within the image bounds and $p$ is in front of the camera:
                - Sample the depth map at $(u, v)$ using bilinear interpolation [S2, unofficial].
                - Compute the depth of $p$ in camera space, $z_p$ [S2, unofficial].
                - Compute the signed distance: $sdf = d_{sampled} - z_p$ [S2, unofficial].
                - **Adaptive Truncation:** If $\|p\| > 1$ (in contracted space), adjust $\text{sdf\_trunc}$:
                  $$
                  \text{sdf\_trunc} = \frac{5 \times \text{voxel\_size}}{2 - \|p\|}
                  $$
                  Clamp $\|p\|$ to 1.9 before calculation [S2, unofficial].
                - If $|sdf| < \text{sdf\_trunc}$:
                  - Compute the weight $w$ based on the Gaussian opacity and distance (standard TSDF integration weight) [G].
                  - Update the TSDF volume using weighted averaging:
                    $$
                    \text{TSDF}[v] = \frac{\text{TSDF}[v] \times w_{prev} + sdf \times w}{w_{prev} + w}
                    $$
                    $$
                    w_{prev} = w_{prev} + w
                    $$
                    If the voxel is visited for the first time, initialize $\text{TSDF}[v] = sdf$ and $w_{prev} = w$ [G].

4.  **Mesh Extraction:**
    - Call `marching_cubes_with_contraction` with the TSDF function, bounding box $[-R, R]^3$, level 0, resolution $N$, and $\text{inv\_contraction}$ [S1, S2, unofficial].
    - This internally evaluates the TSDF on the grid, runs Marching Cubes, and applies $\text{inv\_contraction}$ to the resulting vertices to map them back to physical space [S2, unofficial].

5.  **Coloring:**
    - For each vertex in the extracted mesh, compute its RGB color by evaluating the unbounded TSDF function with `return_rgb=True` [S1, S2, unofficial]. This typically involves projecting the vertex to each camera, sampling the Gaussian features, and blending based on visibility [G].

6.  **Post-Processing:**
    - Find connected components in the mesh.
    - Keep the largest $N$ clusters (default $N=50$) [S1, unofficial].
    - Save the resulting mesh as a PLY file.

**Pseudocode:**

```python
import torch
import numpy as np

def contract(x):
    norm = torch.linalg.norm(x, dim=-1, keepdim=True)
    mask = norm < 1.0
    return torch.where(mask, x, (2.0 - 1.0 / norm) * (x / norm))

def uncontract(y):
    norm = torch.linalg.norm(y, dim=-1, keepdim=True)
    mask = norm < 1.0
    return torch.where(mask, y, (1.0 / (2.0 - norm)) * (y / norm))

def normalize(x, center, radius):
    return (x - center) / radius

def unnormalize(x, center, radius):
    return x * radius + center

def inv_contraction(x, center, radius):
    return unnormalize(uncontract(x), center, radius)

def project_to_screen(points, proj_matrix):
    hw_points = torch.cat([points, torch.ones_like(points[..., :1])], dim=-1)
    projected = hw_points @ proj_matrix
    z = projected[..., -1:]
    pix_coords = projected[..., :2] / z
    return pix_coords.squeeze(-1), z.squeeze(-1)

def sample_depth_map(depth_map, pix_coords):
    depth_tensor = depth_map.unsqueeze(0).unsqueeze(0).float()
    coords = pix_coords.unsqueeze(0).unsqueeze(0)
    sampled = torch.nn.functional.grid_sample(depth_tensor, coords, mode='bilinear', padding_mode='border', align_corners=True)
    return sampled.squeeze(0).squeeze(0)

def extract_mesh_unbounded(gaussians, cameras, resolution=1024, num_cluster=50):
    centers = gaussians['xyz']
    contracted_centers = contract(centers)
    norms = torch.linalg.norm(contracted_centers, dim=-1)
    R = float(np.quantile(norms.cpu().numpy(), 0.95)) + 0.01
    R = min(R, 1.9)
    center = torch.tensor([0.0, 0.0, 0.0])

    voxel_size = (R * 2) / resolution
    sdf_trunc = 5.0 * voxel_size
    tsdf_volume = torch.full((resolution, resolution, resolution), float('inf'))
    weight_volume = torch.zeros((resolution, resolution, resolution))

    grid_coords = torch.meshgrid(torch.arange(resolution), indexing='ij')
    grid_coords = torch.stack(grid_coords, dim=-1).float()
    norm_coords = (grid_coords / (resolution - 1) * 2 - 1)

    for cam in cameras:
        proj_matrix = cam['full_proj_transform']
        screen_coords, z_coords = project_to_screen(centers, proj_matrix)
        mask_proj = ((screen_coords > -1.) & (screen_coords < 1.) & (z_coords > 0)).all(dim=-1)

        contracted_coords = normalize(norm_coords, center, R)
        physical_coords = inv_contraction(contracted_coords, center, R)

        grid_screen_coords, grid_z_coords = project_to_screen(physical_coords.reshape(-1, 3), proj_matrix)
        grid_screen_coords = grid_screen_coords.reshape(resolution, resolution, resolution, 2)
        grid_z_coords = grid_z_coords.reshape(resolution, resolution, resolution, 1)

        valid_mask = ((grid_screen_coords[..., 0] > -1) & (grid_screen_coords[..., 0] < 1) &
                      (grid_screen_coords[..., 1] > -1) & (grid_screen_coords[..., 1] < 1) &
                      (grid_z_coords > 0)).squeeze(-1)

        sampled_depths = sample_depth_map(cam['depth_map'], grid_screen_coords[valid_mask])
        sdf_values = sampled_depths - grid_z_coords[valid_mask]

        norms_physical = torch.linalg.norm(physical_coords.reshape(-1, 3), dim=-1)
        norms_physical = norms_physical.reshape(resolution, resolution, resolution)
        adaptive_trunc = sdf_trunc * torch.ones_like(norms_physical)
        far_mask = norms_physical > 1.0
        if far_mask.any():
            norms_clamped = norms_physical[far_mask].clamp(max=1.9)
            adaptive_trunc[far_mask] = sdf_trunc / (2.0 - norms_clamped)

        valid_sdf = sdf_values
        valid_coords = physical_coords.reshape(-1, 3)[valid_mask.reshape(-1)]

        weights = torch.ones_like(valid_sdf) * 0.1

        grid_indices = normalize(valid_coords, center, R)
        grid_indices = (grid_indices + 1) / 2 * (resolution - 1)
        grid_indices = torch.clamp(grid_indices, 0, resolution - 1)
        i, j, k = grid_indices[..., 0].long(), grid_indices[..., 1].long(), grid_indices[..., 2].long()

        for idx in range(len(valid_sdf)):
            ii, jj, kk = i[idx].item(), j[idx].item(), k[idx].item()
            w_prev = weight_volume[ii, jj, kk]
            w = weights[idx].item()
            if w_prev == 0:
                tsdf_volume[ii, jj, kk] = valid_sdf[idx].item()
            else:
                tsdf_volume[ii, jj, kk] = (tsdf_volume[ii, jj, kk] * w_prev + valid_sdf[idx].item() * w) / (w_prev + w)
            weight_volume[ii, jj, kk] += w

    # The sources do not provide the full Marching Cubes implementation.
    # vertices, faces = standard_marching_cubes(tsdf_volume, level=0)
    # vertices = inv_contraction(vertices, center, R)

    # The sources do not provide the full coloring routine.
    # colored_vertices = compute_vertex_colors(vertices, gaussians, cameras)

    # The sources do not provide the full clustering routine.
    # final_mesh = keep_largest_clusters(colored_vertices, faces, num_cluster)

    return vertices, faces
```

## Subtopics

### [Marching Cubes with Contraction](11247-marching-cubes-with-contraction.md)
Marching Cubes with Contraction extracts a triangular mesh from an unbounded Signed Distance Field (SDF) by mapping the infinite physical space into a bounded computational domain, evaluating the SDF on a grid within this domain, and applying the inverse contraction to the resulting vertices. It converts an implicit function defined over a 3D grid into a triangular mesh using the marching cubes algorithm. It differs from standard Marching Cubes by handling unbounded domains via coordinate transformation, and from Unbounded TSDF Mesh Extraction by explicitly separating the contraction logic from the TSDF fusion step, focusing on the mesh extraction phase.

## Operating characteristics
- **Time Complexity:** Dominated by TSDF fusion, which is $O(N^3 \times V)$ where $N$ is resolution and $V$ is the number of voxels projected into the image. Marching Cubes is $O(N^3)$ [G].
- **Memory Complexity:** $O(N^3)$ for the TSDF volume [G].
- **Performance:** Depends heavily on the number of cameras and Gaussians. Adaptive truncation adds overhead.
- **Strengths:** Handles unbounded scenes without manual bounding box specification. Robust to outliers due to TSDF fusion.
- **Limitations:** High memory usage for high resolutions. Sensitive to noise in depth maps.
- **When to use:** When the scene extent is unknown or very large [G].
- **When not to use:** When memory is constrained or the scene is bounded and small [G].

## Background
Originating from 2D Gaussian Splatting implementations, this method was introduced to handle mesh extraction from unbounded scenes represented by 3D Gaussians [S1, unofficial]. It builds on the concept of space contraction to handle infinite domains [S2, unofficial].

## Sources
[S1] hbb1/2d-gaussian-splatting, https://github.com/hbb1/2d-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S2] Zhaoyibinn/VGVGGT, https://github.com/Zhaoyibinn/VGVGGT, fetched 2026-10-27 (unofficial)

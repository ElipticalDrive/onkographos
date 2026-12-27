# Canonical Weight Volume Assembly


## Overview
Canonical Weight Volume Assembly assembles individual joint weight grids into a single 4D volume, normalizes them to sum to 1, and computes bounding boxes and signed distance fields for the canonical mesh [S1, unofficial]. It differs from sibling methods by explicitly storing pre-computed joint grids in a dense tensor and computing an explicit Signed Distance Field (SDF) to define the canonical mesh boundary [S1, unofficial].

## How it works
**Inputs:**
- SMPL/SMPLX model parameters (global orientation, translation, pose, shape/betas) [S1, unofficial].
- Pre-computed individual joint weight grids (`.grd` files) [S1, unofficial].
- Canonical mesh geometry (vertices and faces) [S1, unofficial].
- Configuration parameters: `depth` (grid resolution exponent), `res` (SDF grid resolution), `margin_factor` (0.1), and `smpl_expansion_xy`/`smpl_expansion_z` (0.05, 0.15) [S1, unofficial].

**Outputs:**
- `.npz` file containing:
  - `diff_weight_volume`: Normalized LBS weights [S1, unofficial].
  - `ori_weight_volume`: Original interpolated weights for grid points [S1, unofficial].
  - `sdf_volume`: Negated signed distance field values [S1, unofficial].
  - `volume_bounds`: Bounding box of the assembly volume [S1, unofficial].
  - `smpl_bounds`: Expanded SMPL mesh bounding box [S1, unofficial].
  - `center`: Center of the volume [S1, unofficial].

**Data Structures:**
- **Joint Grids (`.grd`):** Binary files with a header. Data is double precision (`float64`), reshaped to $(D, D, D)$ where $D = 2^{\text{depth}}$ [S1, unofficial].
- **Canonical Weight Volume:** 4D array of shape $(D, D, D, J)$, transposed from $(J, D, D, D)$ to $(X, Y, Z, J)$ layout [S1, unofficial].

**Steps:**
1. **Canonical Mesh Generation:** Load SMPL/SMPLX model parameters from config. Create the canonical SMPL mesh using specific global orientation, translation, and pose parameters [S1, unofficial].
2. **Joint Grid Solving:** Compute Linear Blend Skinning (LBS) gradients on the canonical mesh and solve for individual joint grids using a Point Interpolant method [S1, unofficial].
3. **Grid Loading:** Read all `.grd` files, parse the binary header and data. Extract double-precision data and reshape each to $(D, D, D)$ [S1, unofficial].
4. **Stacking and Clipping:** Stack the $J$ grids into a 4D array of shape $(J, D, D, D)$. Clip all values to the range $[0, 1]$ [S1, unofficial].
5. **Normalization:** Normalize along the joint axis (axis 0) so weights sum to 1:
   $$ w_{i,j,k,l} = \frac{w_{i,j,k,l}}{\sum_{m=0}^{J-1} w_{i,j,k,m}} $$
   where $w_{i,j,k,l}$ is the weight for joint $l$ at voxel $(i,j,k)$ [S1, unofficial].
6. **Transposition:** Transpose the volume to XYZ layout for rendering compatibility:
   $$ \text{diff\_weights} = \text{grids\_all}.transpose((3, 2, 1, 0)) $$
   Resulting shape: $(D, D, D, J)$ [S1, unofficial].
7. **Volume Bounds Calculation:** Calculate the bounding box centered on the mesh with a 10% margin on the maximum dimension [S1, unofficial].
8. **SMPL Bounds Calculation:** Expand the mesh bounding box by factors: $x, y \times 1.05$ and $z \times 1.15$ [S1, unofficial].
9. **SDF Computation:** Generate grid points using `np.linspace` over `volume_bounds` with resolution `res`. Compute signed distance to the canonical mesh surface [S1, unofficial].
10. **Original Weight Interpolation:** For grid points inside the mesh (SDF $\le 0$), compute original weights via barycentric interpolation on the closest triangle. Points outside the mesh receive weight 0 [S1, unofficial].
11. **Saving:** Save `diff_weight_volume`, `ori_weight_volume`, `sdf_volume` (negated distance), `volume_bounds`, `smpl_bounds`, and `center` to a `.npz` file [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def load_grd_file(filepath, depth):
    """Load a .grd file, parse binary header, and return double-precision array reshaped to (grid_res, grid_res, grid_res)."""
    grid_res = 2 ** depth
    # Parse binary header and read double-precision data [G]
    # Data is reshaped to (grid_res, grid_res, grid_res)
    return np.fromfile(filepath, dtype=np.float64).reshape((grid_res, grid_res, grid_res))

def assemble_canonical_weights(grd_files, depth, mesh_vertices, mesh_faces, volume_res, margin_factor=0.1, smpl_expansion_xy=0.05, smpl_expansion_z=0.15):
    grid_res = 2 ** depth
    num_joints = len(grd_files)
    
    # Step 3: Load and Stack
    grids_all = np.zeros((num_joints, grid_res, grid_res, grid_res), dtype=np.float64)
    for i, filepath in enumerate(grd_files):
        grids_all[i] = load_grd_file(filepath, depth)
        
    # Step 4: Clip
    grids_all = np.clip(grids_all, 0.0, 1.0)
    
    # Step 5: Normalize along joint axis (axis 0)
    sum_weights = np.sum(grids_all, axis=0, keepdims=True)
    sum_weights = np.maximum(sum_weights, 1e-8)
    grids_all = grids_all / sum_weights
    
    # Step 6: Transpose to XYZ layout (J, D, D, D) -> (D, D, D, J)
    diff_weights = grids_all.transpose((3, 2, 1, 0))
    
    # Step 7: Volume Bounds
    min_v = np.min(mesh_vertices, axis=0)
    max_v = np.max(mesh_vertices, axis=0)
    center = (min_v + max_v) / 2.0
    max_dim = np.max(max_v - min_v)
    bounds_size = max_dim * (1.0 + margin_factor)
    volume_bounds = np.array([center - bounds_size / 2.0, center + bounds_size / 2.0])
    
    # Step 8: SMPL Bounds
    mesh_extent = max_v - min_v
    smpl_bounds = np.array([
        center - mesh_extent / 2.0 * (1.0 + np.array([smpl_expansion_xy, smpl_expansion_xy, smpl_expansion_z])),
        center + mesh_extent / 2.0 * (1.0 + np.array([smpl_expansion_xy, smpl_expansion_xy, smpl_expansion_z]))
    ])
    
    # Step 9: SDF Computation
    x = np.linspace(volume_bounds[0, 0], volume_bounds[1, 0], volume_res)
    y = np.linspace(volume_bounds[0, 1], volume_bounds[1, 1], volume_res)
    z = np.linspace(volume_bounds[0, 2], volume_bounds[1, 2], volume_res)
    xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
    grid_points = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    
    # Compute signed distance to canonical mesh using libigl [G]
    distances, _, _ = libigl.signed_distance(grid_points, mesh_vertices, mesh_faces)
    sdf_volume = distances.reshape((volume_res, volume_res, volume_res))
    
    # Step 10: Original Weights
    ori_weight_volume = np.zeros((volume_res, volume_res, volume_res, num_joints), dtype=np.float64)
    inside_mask = sdf_volume <= 0
    inside_points = grid_points[inside_mask.reshape(-1)]
    
    if len(inside_points) > 0:
        # Compute barycentric interpolation on closest triangle for inside points [G]
        # Assumes canonical_vertex_weights of shape (num_vertices, num_joints) is available
        # w_p = sum(barycentric_coords * vertex_weights) for each point
        pass 
        
    # Step 11: Save
    output_data = {
        'diff_weight_volume': diff_weights,
        'ori_weight_volume': ori_weight_volume,
        'sdf_volume': -sdf_volume,
        'volume_bounds': volume_bounds,
        'smpl_bounds': smpl_bounds,
        'center': center
    }
    return output_data
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** Normalization must handle voxels with zero total weight (e.g., outside the body) by clamping the denominator to a small positive value [S1, unofficial].
- **Precision:** Grid data is double precision; ensure consistent casting during stacking and normalization [S1, unofficial].
- **Boundary Conditions:** Points outside the mesh receive 0 weights; ensure SDF computation is robust for points near the boundary [S1, unofficial].
- **Transpose Logic:** The source specifies `transpose((3, 2, 1, 0))` on a $(J, D, D, D)$ array. This is valid in NumPy and results in a $(D, D, D, J)$ layout regardless of whether $J=D$ [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Typical Resolutions:** Not given in the sources [S1, unofficial].
- **Strengths:** Provides dense, normalized weights suitable for high-fidelity rendering; explicit SDF allows for precise boundary handling [S1, unofficial].
- **Limitations:** High memory usage for dense volumes; pre-computation step (solving joint grids) is non-trivial [S1, unofficial].
- **When to Use:** When high-fidelity deformation is required and memory is sufficient; for static canonical representations [S1, unofficial].
- **When Not to Use:** For real-time applications with strict memory constraints; when sparse representations are preferred [S1, unofficial].

## Background
The method is implemented in the AnimatableGaussians repository [S1, unofficial]. It builds on Linear Blend Skinning (LBS) principles, adapting them to the canonical space for consistent deformation across poses [S1, unofficial].

## Sources
[S1] lizhe00/AnimatableGaussians, https://github.com/lizhe00/AnimatableGaussians, fetched 2026-11-16 (unofficial)

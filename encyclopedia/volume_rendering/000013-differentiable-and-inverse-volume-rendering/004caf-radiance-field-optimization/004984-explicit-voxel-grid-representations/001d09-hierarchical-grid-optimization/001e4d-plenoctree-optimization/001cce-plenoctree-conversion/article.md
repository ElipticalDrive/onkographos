# PlenOctree Conversion

Also called: NeRF-SH to PlenOctree conversion, PlenOctree baking

## Overview
PlenOctree Conversion is a pipeline that transforms a trained NeRF-SH model into a sparse octree representation (PlenOctree) to enable real-time rendering [S1, unofficial]. It pre-computes view-dependent radiance into a voxel structure, eliminating the need for neural network inference during test-time rendering [S1, unofficial]. Unlike [PlenOctree Fine-tuning](1465-plenoctree-fine-tuning.md) which refines an existing octree structure, this method constructs the initial sparse representation from a trained neural field [S1, unofficial].

## How it works
**Inputs:** A trained NeRF-SH model (a neural network that outputs density $\sigma$ and spherical harmonic (SH) coefficients directly, without requiring view direction as input) [S1, unofficial].
**Outputs:** A sparse octree where each leaf node stores a density value and a set of SH coefficients representing view-dependent color [S1, unofficial].

**Data Structures:**
*   **Octree:** A hierarchical tree structure where internal nodes define spatial bounds and leaf nodes store density $\sigma$ and SH coefficients for view-dependent color [S1, unofficial].
*   **Voxel Grid:** A temporary uniform 3D grid used for initial network evaluation and filtering [S1, unofficial].

**Steps:**

1.  **Evaluation:** Evaluate the NeRF-SH model to obtain density values $\sigma$ on a uniformly spaced 3D grid. The grid bounds are automatically scaled to tightly fit the scene content [S1, unofficial].
2.  **Filtering:** Render alpha maps for all training views using the current voxel grid. Track the maximum ray weight $w = 1 - \exp(-\sigma_i \delta_i)$ at each voxel, where $\delta_i$ is the segment length within the voxel [S1, unofficial]. Eliminate voxels whose maximum ray weight is lower than a threshold $\tau_w$ [S1, unofficial]. Filtering by maximum ray weight eliminates non-visible voxels, which is superior to naively thresholding by $\sigma$ at each point [S1, unofficial].
3.  **Octree Construction:** Construct the octree structure containing only the retained voxels from the filtered grid [S1, unofficial].
4.  **Sampling and Baking:** For each remaining voxel (leaf candidate), sample $N$ random points (typically $N=256$) within the voxel volume [S1, unofficial]. Evaluate the NeRF-SH model at these points to get density and SH coefficients. Compute the mean of these values and store the mean density and mean SH coefficients in the corresponding octree leaf [S1, unofficial]. This averaging reduces aliasing artifacts caused by the discrete sampling of the continuous neural field [S1, unofficial].

**Parameters:**
*   $\tau_w$: Threshold for voxel weight (maximum ray weight) to determine retention. Typical values are not explicitly given in the sources, but it must be tuned to balance sparsity and visual fidelity [S1, unofficial].
*   $N$: Number of random samples per voxel for baking. Source specifies 256 [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def convert_nerf_to_plenoctree(nerf_sh_model, training_views, tau_w, num_samples=256, grid_res=256):
    # Step 1: Evaluation on Uniform Grid
    # Assume bounding box is known or computed from training views [G]
    bbox_min = (0.0, 0.0, 0.0)
    bbox_max = (1.0, 1.0, 1.0)
    voxel_size = (bbox_max[0] - bbox_min[0]) / grid_res
    
    grid_points = []
    for i in range(grid_res):
        for j in range(grid_res):
            for k in range(grid_res):
                grid_points.append((
                    bbox_min[0] + (i + 0.5) * voxel_size,
                    bbox_min[1] + (j + 0.5) * voxel_size,
                    bbox_min[2] + (k + 0.5) * voxel_size
                ))

    grid_densities = [nerf_sh_model(pt)[0] for pt in grid_points]

    # Step 2: Filtering by Maximum Ray Weight
    voxel_max_weights = [0.0] * len(grid_points)
    for view in training_views:
        for ray in view.rays:
            t_min, t_max = ray_box_intersect(ray.origin, ray.direction, bbox_min, bbox_max)
            if t_max <= t_min: continue
            t = t_min
            while t < t_max:
                cell_idx = grid_cell_index(ray.origin + ray.direction * t, grid_res, voxel_size, bbox_min)
                if cell_idx != -1:
                    delta_i = min(t + voxel_size, t_max) - t
                    sigma = grid_densities[cell_idx]
                    weight = 1.0 - math.exp(-sigma * delta_i)
                    if weight > voxel_max_weights[cell_idx]:
                        voxel_max_weights[cell_idx] = weight
                t += voxel_size

    retained_indices = [i for i, w in enumerate(voxel_max_weights) if w >= tau_w]
    retained_points = [grid_points[i] for i in retained_indices]

    # Step 3: Octree Construction
    octree = Octree()
    for pt in retained_points:
        octree.insert(pt)

    # Step 4: Sampling and Baking SH Coefficients
    for leaf in octree.leaves():
        sum_density = 0.0
        sum_sh = None
        count = 0
        for _ in range(num_samples):
            pt = random_point_in_box(leaf.bbox)
            sigma, sh = nerf_sh_model(pt)
            sum_density += sigma
            if sum_sh is None:
                sum_sh = sh
            else:
                sum_sh = [a + b for a, b in zip(sum_sh, sh)]
            count += 1
        leaf.density = sum_density / count
        leaf.sh_coeffs = [s / count for s in sum_sh]
    return octree

def ray_box_intersect(origin, direction, bbox_min, bbox_max):
    t_min = max((bbox_min[i] - origin[i]) / direction[i] if direction[i] != 0 else float('-inf') for i in range(3))
    t_max = min((bbox_max[i] - origin[i]) / direction[i] if direction[i] != 0 else float('inf') for i in range(3))
    return max(t_min, 0.0), t_max

def grid_cell_index(point, grid_res, voxel_size, bbox_min):
    i = int((point[0] - bbox_min[0]) / voxel_size)
    j = int((point[1] - bbox_min[1]) / voxel_size)
    k = int((point[2] - bbox_min[2]) / voxel_size)
    if 0 <= i < grid_res and 0 <= j < grid_res and 0 <= k < grid_res:
        return i * grid_res * grid_res + j * grid_res + k
    return -1

def random_point_in_box(bbox):
    return (
        bbox[0][0] + random.random() * (bbox[1][0] - bbox[0][0]),
        bbox[0][1] + random.random() * (bbox[1][1] - bbox[0][1]),
        bbox[0][2] + random.random() * (bbox[1][2] - bbox[0][2])
    )

class Octree:
    def __init__(self): self.leaves = []
    def insert(self, pt): self.leaves.append({'bbox': pt, 'density': 0.0, 'sh_coeffs': None})
    def leaves(self): return self.leaves
```

## Subtopics

### PlenOctrees Visibility Pruning
A variant that replaces density-threshold pruning with visibility masks to reduce redundancy [S3]. It converts PlenOctree child nodes $p_{oct}$ to voxelized point cloud positions $p_{pc}$ in a voxel grid of depth $R$ using $p_{pc} = p_{oct} \times 2^R - 0.5$ [S3]. It computes a visibility mask $O$ and prunes voxels based on $O$ and an MVE parameter $\nu$ [S3]. The pruned point cloud is converted back to a PlenOctree $\hat{G}$ and fine-tuned using stochastic gradient descent with NeRF rendering loss $L_{RGB} = \sum_{r \in R} ||C(r) - \hat{C}(r)||^2$ [S3]. Pitfall: Fixed voxel splats can cause holes if voxel size is too small relative to pruning aggressiveness, or appear blocky if too large [S3]. Parameter: Grid resolution $R$; lower resolution increases voxel size to fill holes but reduces detail [S3].

### Explicit Hybrid Encoding
A method substituting the coarse-level feature grid with an octree structure and simplifying encoding by using a single-level dense grid, combined with SDF residual optimization [S4]. The coarse-level feature grid is replaced by an octree structure [S4]. The encoding process is simplified by using a single-level dense grid [S4]. An SDF residual is optimized and combined with an SDF prior stored in an explicit octree to derive the inferred SDF value [S4]. Parameter: Uses an SDF residual optimization strategy detailed in [17] to reduce complexity of simultaneously encoding color and geometry [S4]. Performance: Map updating rate of approximately 1 Hz on sequence 'scene0169' with posed RGB-D stream, compared to 0.25 Hz for NICE-SLAM [S4].

## Operating characteristics
*   **Time Complexity:** The full extraction process (evaluation, filtering, sampling) takes about 15 minutes for the tested scenes [S1, unofficial].
*   **Memory Complexity:** The resulting PlenOctree is sparse, storing data only in leaves that contain visible geometry [S1, unofficial].
*   **Performance:** Inference speeds are approximately 3000 times faster than the original NeRF implementation [S1, unofficial].
*   **Strengths:** Enables real-time rendering of view-dependent effects (non-Lambertian) without neural network queries at test time [S1, unofficial]. Early-stopping during rendering (when transmittance $T_i < \gamma = 0.01$) further accelerates rendering [S1, unofficial].
*   **Limitations:** Requires a pre-trained NeRF-SH model. The conversion process is offline and non-differentiable (unless fine-tuning is included). Quality depends on the threshold $\tau_w$ and sampling density [S1, unofficial].

## Background
PlenOctrees were introduced to address the slow rendering speed of Neural Radiance Fields (NeRFs) [S1, unofficial]. The method was developed by Yu et al. [S1, unofficial].

## Sources
[S1] PlenOctrees For Real-time Rendering of Neural Radiance Fields (NeRFs), http://alexyu.net/plenoctrees/, fetched 2026-10-28 (unofficial)
[S2] Faster Neural Radiance Fields Inference — Chris Choy, https://chrischoy.org/posts/nerfs/, fetched 2026-10-29 (unofficial)
[S3] Visibility-Based Geometry Pruning of Neural Plenoptic Scene Representations, https://doi.org/10.1109/tmm.2025.3618548, fetched 2026-10-26
[S4] Benchmarking Implicit Neural Representation and Geometric Rendering in Real-Time RGB-D SLAM, https://doi.org/10.1109/cvpr52733.2024.02017, fetched 2026-10-26

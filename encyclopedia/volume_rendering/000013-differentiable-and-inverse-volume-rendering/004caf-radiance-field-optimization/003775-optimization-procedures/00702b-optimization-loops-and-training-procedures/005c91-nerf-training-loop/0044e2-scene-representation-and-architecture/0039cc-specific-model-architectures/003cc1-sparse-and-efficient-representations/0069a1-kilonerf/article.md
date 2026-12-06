# KiloNeRF

Also called: KiloNeRF: Speeding up Neural Radiance Fields with Thousands of Tiny MLPs

## Overview
KiloNeRF accelerates Neural Radiance Field (NeRF) rendering by three orders of magnitude without sacrificing visual quality, replacing the single large global MLP with thousands of independent, small MLPs arranged on a regular 3D grid [S2]. Unlike its siblings such as [AdaNeRF](6195-adanerf.md) which uses adaptive sampling, or [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) which uses irregular Voronoi cells, KiloNeRF employs a uniform grid decomposition combined with teacher-student knowledge distillation to train lightweight local decoders [S2]. It achieves this speedup by combining spatial decomposition with empty space skipping and early ray termination, allowing real-time rendering on consumer hardware [S2].

## How it works
**Inputs:** A set of calibrated RGB images with known camera poses, an axis-aligned bounding box (AABB) defined by minimum bounds $b_{min}$ and maximum bounds $b_{max}$ enclosing the scene [S2].
**Outputs:** A set of $N$ independent MLP parameters $\{\theta(i)\}_{i=1}^N$, an occupancy grid, and the ability to render novel views [S2].

**Data Structures:**
1. **Network Grid:** A uniform 3D grid of resolution $r = (r_x, r_y, r_z)$ [S2]. The largest dimension is set to 16, with other dimensions chosen to make cells cubic, resulting in a maximum of $16 \times 16 \times 16 = 4096$ networks [S2].
2. **Tiny MLP:** Each grid cell $i$ contains a small MLP with parameters $\theta(i)$ [S2].
    * **Architecture:** 4 hidden layers with 32 hidden units each [S2].
    * **Input:** 3D position $x$ and viewing direction $d$ [S2].
    * **Output:** Density $\sigma$ (scalar) and RGB color $c$ (3-vector) [S2].
    * **Activation:** All affine layers use ReLU, except the output layer for $c$ (sigmoid) and the feature vector input to the penultimate layer (no activation) [S2].
    * **View Dependence:** Viewing direction $d$ is provided as an additional input to the last hidden layer [S2]. Density $\sigma$ is independent of $d$ [S2].
    * **Skip Connections:** None [S2].
3. **Occupancy Grid:** A second uniform grid with resolution $16 \times r$ (upper bounded by $256 \times 256 \times 256$) [S2]. Cells are binary (occupied/unoccupied) [S2].

**Parameters:**
* **Grid Resolution:** Max dimension 16 [S2].
* **Occupancy Threshold $\tau$:** 10 [S2].
* **Max Samples $K$:** 384 [S2].
* **ERT Threshold $\epsilon$:** 0.01 [S2].
* **L2 Regularization Weight:** $10^{-6}$ applied to weights and biases of the last two layers [S2].
* **Optimizer:** Adam, learning rate $5 \times 10^{-4}$, batch size 8192 pixels [S2].

**Algorithm Steps:**

1. **Teacher Training:** Train a standard NeRF (the "teacher") on the training images for up to 600k iterations without hierarchical sampling [S2].
2. **Occupancy Grid Extraction:**
    * Instantiate the occupancy grid with resolution $16 \times r$ [S2].
    * For each cell in the occupancy grid, sample densities on a $3 \times 3 \times 3$ subgrid using the teacher model [S2].
    * Mark the cell as occupied if any evaluated density exceeds $\tau = 10$ [S2].
3. **Distillation Training (Student Initialization):**
    * For each network index $i$ in the network grid:
        * Randomly sample a batch of 3D points $x$ inside the 3D grid cell corresponding to $i$ [S2].
        * Augment these points with viewing directions $d$ drawn randomly from the unit sphere [S2].
        * Query the teacher model to obtain target density $\sigma_T$ and color $c_T$ [S2].
        * Query the student model (KiloNeRF network $i$) to obtain $\sigma_S$ and $c_S$ [S2].
        * Convert densities to alpha values using $\alpha = 1 - \exp(-\sigma \delta)$, where $\delta$ is the distance between samples [S2].
        * Optimize $\theta(i)$ using an L2 loss between the student's $(\alpha_S, c_S)$ and the teacher's $(\alpha_T, c_T)$ [S2].
    * Repeat for 150k iterations [S2].
4. **Fine-tuning:**
    * Train the KiloNeRF model on the original training images using photometric loss (L2 loss between rendered color $\hat{c}$ and ground truth $c$) for 1000k iterations [S2].
    * Apply L2 regularization ($10^{-6}$) to the weights and biases of the last two layers of each tiny MLP to prevent artifacts in free space [S2].
5. **Rendering (Inference):**
    * For each ray, sample up to $K=384$ equidistant points [S2].
    * **Empty Space Skipping (ESS):** Only query the network for point $x$ if the cell containing $x$ in the occupancy grid is marked occupied. The cell index is determined by spatial binning:
        $$ g(x) = \lfloor (x - b_{min}) / ((b_{max} - b_{min}) / r) \rfloor $$
        where operations are element-wise [S2].
    * **Early Ray Termination (ERT):** During rendering, group queries by distance from the camera. If the transmittance $T_i$ falls below $\epsilon = 0.01$, stop sampling further points for that ray [S2].
    * Use stratified sampling to avoid bias [S2].
    * Compute color via volumetric rendering:
        $$ C(r) = \sum_{i=1}^N \alpha_i c_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
        where $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def spatial_binning(x, b_min, b_max, r):
    """Map 3D position x to grid cell index i."""
    cell_size = [(b_max[d] - b_min[d]) / r[d] for d in range(3)]
    indices = [int(math.floor((x[d] - b_min[d]) / cell_size[d])) for d in range(3)]
    return indices

def ray_aabb_intersection(ray_origin, ray_direction, b_min, b_max):
    """Compute t_min and t_max for ray intersection with AABB [G]."""
    inv_dir = [1.0 / ray_direction[d] for d in range(3)]
    t1 = [(b_min[d] - ray_origin[d]) * inv_dir[d] for d in range(3)]
    t2 = [(b_max[d] - ray_origin[d]) * inv_dir[d] for d in range(3)]
    t_min = max(min(t1), min(t2))
    t_max = min(max(t1), max(t2))
    return max(t_min, 0.0), t_max

def tiny_mlp_forward(params, x, d):
    """Forward pass for the 4-layer, 32-unit tiny MLP [S2]."""
    h = relu(x @ params[0] + params[1])
    h = relu(h @ params[2] + params[3])
    h = relu(h @ params[4] + params[5])
    # Direction d is concatenated to the last hidden layer input
    h = relu(h @ params[6] + params[7])
    color = sigmoid(h @ params[8] + params[9])
    sigma = params[10][0] # Density head output
    return sigma, color

def render_ray(ray_origin, ray_direction, b_min, b_max, r, networks, occupancy_grid, K=384, epsilon=0.01):
    """Render a single ray using KiloNeRF."""
    t_start, t_end = ray_aabb_intersection(ray_origin, ray_direction, b_min, b_max)
    if t_start >= t_end:
        return [0.0, 0.0, 0.0]
    
    delta = (t_end - t_start) / K
    t_vals = [t_start + i * delta for i in range(K)]
    points = [[ray_origin[d] + ray_direction[d] * t for d in range(3)] for t in t_vals]
    
    indices = [spatial_binning(p, b_min, b_max, r) for p in points]
    
    transmittance = 1.0
    color_accum = [0.0, 0.0, 0.0]
    
    for i in range(K):
        if transmittance < epsilon:
            break
            
        idx = indices[i]
        occ_idx = [idx[d] * 16 for d in range(3)]
        
        if not occupancy_grid[occ_idx[0]][occ_idx[1]][occ_idx[2]]:
            continue
            
        point = points[i]
        net_idx = idx[0] * r[1] * r[2] + idx[1] * r[2] + idx[2]
        
        sigma, color = tiny_mlp_forward(networks[net_idx], point, ray_direction)
        
        alpha = 1.0 - math.exp(-sigma * delta)
        
        weight = transmittance * alpha
        color_accum = [color_accum[d] + weight * color[d] for d in range(3)]
        transmittance *= (1.0 - alpha)
        
    return color_accum
```

**Subtopics:**
* **Teacher-Student Distillation:** A training paradigm where a large, accurate model (teacher) guides the training of smaller, faster models (students) by matching their outputs. KiloNeRF uses this to initialize tiny MLPs, avoiding artifacts in free space that occur when training from scratch [S2].
* **Empty Space Skipping (ESS):** A technique using an occupancy grid to avoid querying neural networks in regions of the scene known to be empty. This significantly reduces the number of network evaluations per ray [S2].
* **Early Ray Termination (ERT):** A rendering optimization that stops sampling along a ray once the accumulated transmittance drops below a threshold, as subsequent samples contribute negligibly to the final color. This is particularly effective when combined with ESS [S2].

## Operating characteristics
* **Time Complexity:** Rendering is accelerated by approximately three orders of magnitude compared to the original NeRF [S2]. On an NVIDIA GTX 1080 Ti, KiloNeRF renders in 30ms (BlendedMVS), 26ms (Synthetic-NeRF), 26ms (Synthetic-NSVF), and 91ms (Tanks&Temples), compared to NeRF's 37266ms, 56185ms, 56185ms, and 182671ms respectively [S2]. This represents a speedup of 1258x, 2165x, 2167x, and 2002x respectively [S2].
* **Memory Complexity:** Deploying thousands of MLPs incurs substantial memory overhead compared to a single global MLP or cached voxel methods [S4]. The memory usage scales with the number of grid cells and the size of each tiny MLP [S4].
* **Strengths:** Real-time rendering capabilities on consumer hardware; maintains visual quality comparable to the original NeRF; simple regular grid structure allows for efficient implementation [S2].
* **Limitations:** High memory usage due to the large number of independent networks; requires a pre-trained teacher model for distillation; dynamic parameter loading during rendering requires specialized CUDA kernels for optimal performance [S2][S5, unofficial].
* **When to use:** When real-time or near-real-time novel view synthesis is required and hardware memory allows for storing thousands of small networks [S2][S4].
* **When not to use:** When memory is extremely constrained, or when the scene is very large and requires sparse representation (e.g., outdoor scenes) where a dense grid would be inefficient [S2].

## Background
KiloNeRF was introduced by Reiser et al. in 2021 [S1]. It builds on the original NeRF framework by addressing its primary limitation: slow rendering due to the need to query a deep MLP millions of times per image [S2]. The method was developed to enable interactive exploration of neural radiance fields [S2]. It is part of a broader trend of optimizing NeRF for speed, including methods like NSVF, DeRF, and AutoInt [S2]. The authors released an efficient implementation using PyTorch, MAGMA, Thrust, and custom CUDA kernels [S2].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] KiloNeRF: Speeding up Neural Radiance Fields with Thousands of Tiny MLPs, https://doi.org/10.1109/iccv48922.2021.01407, fetched 2026-10-26
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S4] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S5] Faster Neural Radiance Fields Inference — Chris Choy, https://chrischoy.org/posts/nerfs/, fetched 2026-10-29 (unofficial)
[S6] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)

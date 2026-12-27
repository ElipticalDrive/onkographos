# KiloNeRF

Also called: KiloNeRF: Speeding up Neural Radiance Fields with Thousands of Tiny MLPs

## Overview
KiloNeRF accelerates Neural Radiance Fields (NeRF) by replacing the single large MLP with thousands of independent, small MLPs arranged on a regular 3D grid [S2]. This spatial decomposition allows each tiny network to represent only a local portion of the scene, reducing the capacity required per network and enabling rendering speeds up to three orders of magnitude faster than the original NeRF without sacrificing visual quality [S2, S4]. Unlike [AdaNeRF](6195-adanerf.md) which adapts network complexity dynamically, or [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) which uses irregular Voronoi cells, KiloNeRF uses a uniform grid and a teacher-student distillation training paradigm to ensure the small networks accurately mimic the teacher's output [S2, S4].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of training images with known camera poses; an Axis-Aligned Bounding Box (AABB) defined by minimum bounds $\mathbf{b}_{min}$ and maximum bounds $\mathbf{b}_{max}$ enclosing the scene [S2].
*   **Outputs:** A set of $N_{grid}$ tiny MLPs $\{f_{\theta(i)}\}$ indexed by grid cell $i$, and an occupancy grid for acceleration [S2].

**Data Structures:**
1.  **Network Grid:** A uniform 3D grid of resolution $r = (r_x, r_y, r_z)$ [S2]. The largest dimension is set to 16, with other dimensions chosen to make cells cubic [S2]. Total networks $N_{grid} \le 16 \times 16 \times 16 = 4096$ [S2].
2.  **Tiny MLP ($f_{\theta(i)}$):**
    *   **Architecture:** 4 hidden layers, 32 hidden units each [S2].
    *   **Input:** Concatenation of positional encoding of 3D position $\gamma(\mathbf{x})$ and viewing direction $\mathbf{d}$ (raw, added at the last hidden layer) [S2].
    *   **Layers:**
        *   Layers 1-3: Affine + ReLU [S2].
        *   Layer 4 (Penultimate): Affine + No Activation (outputs 128-dim feature vector) [S2].
        *   Layer 5 (Output): Affine + Sigmoid (outputs RGB color $\mathbf{c}$) [S2].
    *   **Density Head:** Separate from color head [S2]. Takes $\gamma(\mathbf{x})$ as input, passes through Layers 1-4 (shared weights), and outputs scalar density $\sigma$ [S2]. Density prediction is independent of viewing direction [S2].
    *   **Skip Connections:** None [S2].
3.  **Occupancy Grid:** A uniform 3D grid with resolution $16 \times r$ (upper bounded by $256 \times 256 \times 256$) [S2]. Binary values indicating if a cell contains scene content [S2].

**Numbered Steps:**

**Stage 1: Teacher Training**
1.  Train a standard NeRF (the "teacher") on the training images for up to 600k iterations [S2].
2.  Train a second NeRF (the "coarse teacher") without hierarchical sampling for 600k iterations to serve as the distillation target, as the coarse model is too inaccurate and the fine model is biased towards surfaces [S2].

**Stage 2: Occupancy Grid Extraction**
1.  Instantiate the occupancy grid with resolution $16 \times r$ [S2].
2.  For each cell in the occupancy grid, sample densities on a $3 \times 3 \times 3$ subgrid using the coarse teacher model [S2].
3.  Mark the cell as occupied if any evaluated density $\sigma > \tau$, where $\tau = 10$ [S2].

**Stage 3: Distillation Training**
1.  Initialize $N_{grid}$ tiny MLPs with random weights [S2].
2.  For each network $i$ corresponding to grid cell $i$:
    a. Randomly sample a batch of 3D points $\mathbf{x}$ inside the 3D grid cell [S2].
    b. Augment with viewing directions $\mathbf{d}$ drawn randomly from the unit sphere [S2].
    c. Query the coarse teacher to get $\sigma_{teacher}, \mathbf{c}_{teacher}$ [S2].
    d. Query the student (tiny MLP) to get $\sigma_{student}, \mathbf{c}_{student}$ [S2].
    e. Convert densities to alpha values using $\alpha = 1 - \exp(-\sigma \delta)$, where $\delta$ is the distance between samples (typically assumed or fixed for this loss) [S2].
    f. Optimize student parameters $\theta(i)$ using L2 loss between student and teacher $\alpha$ and $\mathbf{c}$ values [S2].
    g. Apply L2 regularization with weight $10^{-6}$ to weights and biases of the last two layers (responsible for view-dependent color) [S2].
3.  Repeat for 150k iterations [S2].

**Stage 4: Fine-tuning**
1.  Use the distillation-initialized tiny MLPs [S2].
2.  Render training images using the KiloNeRF representation and ESS/ERT (see Sampling) [S2].
3.  Optimize parameters using photometric L2 loss between rendered color $\hat{\mathbf{c}}$ and ground truth $\mathbf{c}$:
    $$ L = \frac{1}{B} \sum_{b=1}^{B} \| \mathbf{c}_b - \hat{\mathbf{c}}_b \|_2^2 $$
    where $B$ is the batch size (8192 pixels) [S2].
4.  Repeat for 1000k iterations [S2].

**Sampling and Rendering:**
1.  For a ray $\mathbf{r}$, sample up to $K=384$ equidistant points [S2].
2.  **Empty Space Skipping (ESS):** Determine the grid cell index $i$ for sample point $\mathbf{x}$:
    $$ g(\mathbf{x}) = \lfloor (\mathbf{x} - \mathbf{b}_{min}) / ((\mathbf{b}_{max} - \mathbf{b}_{min}) / r) \rfloor $$
    where operations are element-wise [S2]. If the cell $i$ in the occupancy grid is unoccupied, skip network evaluation for $\mathbf{x}$ [S2].
3.  **Early Ray Termination (ERT):** During inference, group queries by distance from camera [S2]. If transmittance $T_i < \epsilon$ (where $\epsilon = 0.01$), stop sampling further points for that ray [S2].
4.  Compute pixel color via volumetric rendering:
    $$ C(\mathbf{r}) = \sum_{j=1}^{M} T_j \alpha_j \mathbf{c}_j, \quad \alpha_j = 1 - \exp(-\sigma_j \delta_j), \quad T_j = \prod_{k=1}^{j-1} (1 - \alpha_k) $$
    where $M$ is the number of valid samples after ESS/ERT [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class TinyMLP(nn.Module):
    def __init__(self):
        super(TinyMLP, self).__init__()
        # 4 hidden layers, 32 units each
        self.shared = nn.Sequential(
            nn.Linear(60, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 128) # No activation
        )
        self.color_head = nn.Linear(131, 3) # 128 + 3 viewing directions
        self.density_head = nn.Linear(128, 1)

    def forward(self, x_enc, d):
        # x_enc: [B, 60], d: [B, 3]
        features = self.shared(x_enc) # [B, 128]
        sigma = self.density_head(features).squeeze(-1) # [B]
        features_with_dir = torch.cat([features, d], dim=-1) # [B, 131]
        c = torch.sigmoid(self.color_head(features_with_dir)) # [B, 3]
        return sigma, c

def positional_encoding(x, L=10):
    # x: [B, 3]
    scales = torch.tensor([2**i for i in range(L)], dtype=x.dtype, device=x.device)
    xb = torch.reshape((x * scales[:, None]), (x.shape[0], -1))
    return torch.cat((torch.sin(xb), torch.cos(xb)), 1)

def get_cell_index(x, b_min, b_max, r):
    # x: [N, 3], b_min/b_max: [3], r: [3]
    cell_size = (b_max - b_min) / r
    indices = torch.floor((x - b_min) / cell_size).long()
    return indices[:, 0] * (r[1] * r[2]) + indices[:, 1] * r[2] + indices[:, 2]

def render_ray(origin, direction, b_min, b_max, r, occupancy_grid, mlp, K=384, epsilon=0.01):
    # 1. Sample K equidistant points along ray within AABB bounds
    t_vals = torch.linspace(0.0, 100.0, K)
    noise = torch.rand(K) * (t_vals[1] - t_vals[0])
    t_vals = t_vals[:-1] + noise
    x_samples = origin + t_vals[:, None] * direction # [K, 3]

    # 2. ESS: Check occupancy
    x_enc = positional_encoding(x_samples)
    cell_ids = get_cell_index(x_samples, b_min, b_max, r)
    occupied_mask = occupancy_grid[cell_ids] == 1

    # 3. ERT & Rendering accumulation
    T = torch.ones(K)
    accumulated_color = torch.zeros(3)
    delta = t_vals[1] - t_vals[0] # Constant spacing for equidistant sampling

    # Group points by network index for batched evaluation
    unique_cells = torch.unique(cell_ids[occupied_mask])
    for net_idx in unique_cells:
        mask = (cell_ids == net_idx) & occupied_mask
        x_batch = x_samples[mask]
        d_batch = direction.expand_as(x_batch)
        x_enc_batch = positional_encoding(x_batch)

        sigma, c = mlp(x_enc_batch, d_batch)
        alpha = 1.0 - torch.exp(-sigma * delta)

        # Update transmittance and color for these points
        # Note: In a full ray, points are ordered by distance.
        # We iterate through sorted points to maintain correct T accumulation.
        sorted_indices = torch.argsort(t_vals)
        current_T = 1.0
        final_color = torch.zeros(3)
        for idx in sorted_indices:
            if current_T < epsilon:
                break
            if not occupied_mask[idx]:
                continue
            # Re-evaluate or cache sigma, c for idx
            # For simplicity, we assume pre-computed sigma, c arrays
            a = alpha[idx]
            weight = current_T * a
            final_color += weight * c[idx]
            current_T *= (1.0 - a)
        return final_color
```

**Parameters:**
*   Grid Resolution: Max dimension 16, cubic cells [S2].
*   Occupancy Grid Resolution: $16 \times$ network grid resolution, max $256^3$ [S2].
*   Occupancy Threshold $\tau$: 10 [S2].
*   Max Samples $K$: 384 [S2].
*   ERT Threshold $\epsilon$: 0.01 [S2].
*   L2 Regularization Weight: $10^{-6}$ on last two layers [S2].
*   Optimizer: Adam, LR $5 \times 10^{-4}$, Batch Size 8192 pixels [S2].

**Edge Cases and Pitfalls:**
*   Training KiloNeRF from scratch leads to noticeable artifacts in free space [S2, S4]. Mitigated by distillation [S2].
*   Deploying thousands of MLPs incurs substantial memory overhead [S4].
*   During rendering, a ray traverses different networks requiring dynamic parameter loading, necessitating custom CUDA kernels for performance [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering is accelerated by approximately three orders of magnitude compared to the original NeRF [S2, S4]. Specifically, 2548x speedup on BlendedMVS, 2165x on Synthetic-NeRF, 2167x on Synthetic-NSVF, and 2002x on Tanks&Temples [S2].
*   **Memory Complexity:** Higher than NeRF due to storing thousands of small MLPs and the occupancy grid, but lower than storing a dense voxel grid of features [S4].
*   **Measured Performance:** On an NVIDIA GTX 1080 Ti, KiloNeRF renders in 30ms (BlendedMVS), 26ms (Synthetic-NeRF), 26ms (Synthetic-NSVF), and 91ms (Tanks&Temples), compared to NeRF's 37-182 seconds [S2].
*   **Strengths:** Real-time rendering capability; maintains visual quality comparable to NeRF and NSVF [S2].
*   **Limitations:** Requires a pre-trained teacher model; memory overhead for many networks; requires custom implementation (e.g., MAGMA library) for efficient batched matrix multiplications with varying batch sizes per network [S2].
*   **When to use:** When real-time or near-real-time novel view synthesis is required and the scene fits within a known AABB [S2].
*   **When not to use:** When memory is extremely constrained and cannot accommodate thousands of MLPs, or when the scene is unbounded [S4].

## Background
KiloNeRF was introduced by Reiser et al. in 2021 at ICCV [S2]. It builds on the observation that a single large MLP is inefficient for rendering, as it must represent the entire scene [S2]. The method combines spatial decomposition (similar to [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) but on a regular grid) with knowledge distillation [S1, S2]. It was implemented using PyTorch, MAGMA, Thrust, and custom CUDA kernels [S2].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] KiloNeRF: Speeding up Neural Radiance Fields with Thousands of Tiny MLPs, https://doi.org/10.1109/iccv48922.2021.01407, fetched 2026-10-26
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S4] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S5] Faster Neural Radiance Fields Inference — Chris Choy, https://chrischoy.org/posts/nerfs/, fetched 2026-10-29 (unofficial)
[S6] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)

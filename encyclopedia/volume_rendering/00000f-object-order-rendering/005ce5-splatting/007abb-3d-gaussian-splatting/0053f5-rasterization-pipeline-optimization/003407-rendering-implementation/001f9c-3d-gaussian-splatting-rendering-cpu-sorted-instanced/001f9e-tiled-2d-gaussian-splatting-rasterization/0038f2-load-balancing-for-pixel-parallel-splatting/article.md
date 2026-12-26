# Load Balancing for Pixel-parallel Splatting

Also called: Load balancing algorithm, Load balancing loss

## Overview
A strategy to address uneven computational load across pixel threads in Gaussian rasterization by reducing the number of Gaussians rendered for heavy-load pixels and increasing it for light-load pixels [S1]. It sets itself apart from sibling methods like [Tiled 2D Gaussian Splatting Rasterization](2061-tiled-2d-gaussian-splatting-rasterization.md) by explicitly optimizing the count of splats per pixel to balance GPU thread utilization, rather than solely relying on spatial partitioning [S1].

## How it works
**Inputs:**
- Set of $N$ 3D Gaussians [G].
- Camera view and projection matrices [G].
- Image resolution (width $W$, height $H$) [G].

**Outputs:**
- Adjusted set of Gaussians to be rendered per pixel, or a training loss value guiding the distribution [S1].

**Data Structures:**
- `Gaussian`: Standard 3DGS representation (mean, covariance, opacity, SH coefficients) [G].
- `PixelLoad`: Integer array storing $\ell_i$, the count of Gaussians contributing to pixel $i$ [S1].

**Steps:**
1. **Compute Pixel Loads:** For each pixel $i$, count the contributing Gaussians:
   $$ \ell_i = \sum_{j \in N} \mathbb{1}_{G_j, p_i} $$
   where $\mathbb{1}_{G_j, p_i} = 1$ if Gaussian $j$ projects within pixel $i$'s bounds with significant opacity, and $0$ otherwise [S1].
2. **Measure Imbalance:** Calculate the standard deviation $\sigma_\ell$ of $\ell_i$ across all pixels [S1].
3. **Apply Balancing:** For heavy-load pixels ($\ell_i$ high), reduce rendered Gaussians by tightening opacity/contribution thresholds. For light-load pixels ($\ell_i$ low), increase rendered Gaussians by relaxing thresholds [S1].
4. **Training Integration:** Add a load balancing loss term $\mathcal{L}_{load} = \sigma_\ell$ to the optimization objective [S1].

**Parameters:**
- $\lambda_{load}$: Weight for the load balancing loss term. Typical value: $0.45$ [S1].
- $\lambda_{remaining}$: Sum of weights for other losses (L1, SSIM). Typical value: $0.55$ [S1].
- Opacity threshold ($\alpha_{low}$): Determines contribution significance; default value is $255$, though higher values could further accelerate rendering [S1].

**Edge Cases and Pitfalls:**
- **Quality Degradation:** Aggressively reducing Gaussians for heavy-load pixels can cause visible artifacts or loss of detail [S1].
- **Overhead:** Computing exact pixel loads for every Gaussian incurs significant overhead in large scenes [S1].
- **Thread Divergence:** If balancing is ineffective or thresholds are poorly tuned, GPU threads may still diverge, reducing efficiency [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_pixel_loads(gaussians, image_width, image_height, view_proj_matrix, threshold=0.001):
    loads = [[0] * image_width for _ in range(image_height)]
    for g in gaussians:
        cx, cy = project_to_screen(g.mean, view_proj_matrix)
        w, h = compute_gaussian_extent(g.covariance_2d)
        x_min, x_max = int(math.floor(cx - w)), int(math.ceil(cx + w))
        y_min, y_max = int(math.floor(cy - h)), int(math.ceil(cy + h))
        for y in range(max(0, y_min), min(image_height, y_max)):
            for x in range(max(0, x_min), min(image_width, x_max)):
                if evaluate_gaussian_contribution(g, x, y) > threshold:
                    loads[y][x] += 1
    return loads

def compute_load_balance_loss(loads, lambda_load, lambda_remaining, other_losses):
    n_pixels = len(loads) * len(loads[0])
    total_load = sum(sum(row) for row in loads)
    mean_load = total_load / n_pixels
    variance = sum((loads[y][x] - mean_load)**2 for y in range(len(loads)) for x in range(len(loads[0]))) / n_pixels
    std_load = math.sqrt(variance)
    load_loss = std_load
    total_loss = lambda_load * load_loss + lambda_remaining * other_losses
    return total_loss, std_load

def project_to_screen(mean_3d, view_proj_matrix):
    x, y, z = mean_3d
    w = view_proj_matrix[3][0]*x + view_proj_matrix[3][1]*y + view_proj_matrix[3][2]*z + view_proj_matrix[3][3]
    if w == 0:
        return 0.0, 0.0
    return (view_proj_matrix[0][0]*x + view_proj_matrix[0][1]*y + view_proj_matrix[0][2]*z + view_proj_matrix[0][3]) / w, \
           (view_proj_matrix[1][0]*x + view_proj_matrix[1][1]*y + view_proj_matrix[1][2]*z + view_proj_matrix[1][3]) / w

def compute_gaussian_extent(covariance_2d):
    # Compute bounding box from 2D covariance eigenvalues [G]
    eigenvalues = compute_eigenvalues(covariance_2d)
    scale = 3.0
    return scale * math.sqrt(eigenvalues[0]), scale * math.sqrt(eigenvalues[1])

def evaluate_gaussian_contribution(gaussian, x, y):
    # Evaluate 2D Gaussian PDF at pixel coordinates [G]
    dx = x - gaussian.screen_center_x
    dy = y - gaussian.screen_center_y
    inv_cov = invert_matrix(gaussian.covariance_2d)
    dist_sq = dx * inv_cov[0][0] * dx + 2 * dx * inv_cov[0][1] * dy + dy * inv_cov[1][1] * dy
    return math.exp(-0.5 * dist_sq)

def compute_eigenvalues(matrix):
    # Standard 2x2 eigenvalue computation [G]
    tr = matrix[0][0] + matrix[1][1]
    det = matrix[0][0]*matrix[1][1] - matrix[0][1]*matrix[1][0]
    disc = tr*tr - 4*det
    if disc < 0: disc = 0
    return [(tr + math.sqrt(disc))/2, (tr - math.sqrt(disc))/2]

def invert_matrix(matrix):
    # Standard 2x2 matrix inversion [G]
    det = matrix[0][0]*matrix[1][1] - matrix[0][1]*matrix[1][0]
    if det == 0: return [[1, 0], [0, 1]]
    inv_det = 1.0 / det
    return [[matrix[1][1]*inv_det, -matrix[0][1]*inv_det],
            [-matrix[1][0]*inv_det, matrix[0][0]*inv_det]]
```

## Subtopics

### [Gradient-Constrained Load Balancing Loss](21475-gradient-constrained-load-balancing-loss.md)
Gradient-Constrained Load Balancing Loss (LGC-load) is a regularization term used during the training of 3D Gaussian Splatting models to optimize computational efficiency by balancing the rendering workload across parallel pixel threads. It addresses the problem of uneven Gaussian distribution, where complex scene regions require more Gaussians for fidelity while simple regions do not, causing thread idle time in pixel-parallel rasterization. Unlike rigid load balancing that enforces uniform Gaussian counts, LGC-load adapts the allowed variance in Gaussian density per pixel based on local image gradients, thereby preserving reconstruction quality in intricate areas while reducing redundancy in simple areas. It builds on [Load Balancing for Pixel-parallel Splatting](8373-load-balancing-for-pixel-parallel-splatting.md).

### Load Distribution Unit (LDU) Workload Balancing
A workload distribution strategy to address severe imbalance in tile workloads, using early stopping depth prediction and Morton-order traversal to balance load across rasterization blocks [S2]. It involves preprocessing by discarding Gaussians beyond predicted early stopping depth, computing an ideal average workload $W$, and assigning tiles to blocks sequentially, deferring tiles if the cumulative Gaussian-tile pairs exceed $(1 + 1/N)W$ [S2]. It employs Morton-order traversal to group spatially adjacent tiles, reducing memory access overhead, and sorts tiles within each block from light to heavy to prevent rasterization bubbles [S2].

### LS-Gaussian
A method that reuses image regions and schedules remaining tiles from predicted load [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1]
- **Memory Complexity:** Not given in the sources. [S1]
- **Performance:** Improves rendering efficiency by reducing GPU thread waiting time due to load imbalance [S1].
- **Strengths:** Directly addresses GPU thread divergence by equalizing per-pixel workloads [S1].
- **Limitations:** May reduce rendering quality if heavy-load pixels are under-sampled; requires accurate load estimation [S1].
- **When to Use:** Scenes with highly uneven Gaussian density causing thread divergence [S1].
- **When Not to Use:** Scenes with uniform Gaussian distribution where balancing overhead outweighs benefits [G].

## Background
Originated from the need to improve the efficiency of 3D Gaussian Splatting rendering on GPUs, where thread divergence due to uneven workload is a major bottleneck [S1]. The method was proposed to balance the number of Gaussians rendered per pixel, ensuring that all GPU threads finish their work at approximately the same time [S1].

## Sources
[S1] AdR-Gaussian: Accelerating Gaussian Splatting with Adaptive Radius, https://doi.org/10.1145/3680528.3687675, fetched 2026-10-26
[S2] No Redundancy, No Stall: Lightweight Streaming 3D Gaussian Splatting for Real-time Rendering, https://doi.org/10.1109/iccad66269.2025.11240950, fetched 2026-10-30
[S3] From Splats to Silicon: Rethinking Computational Efficiency of 3DGS, https://arxiv.org/abs/2609.06157, fetched 2026-10-29 (unofficial)

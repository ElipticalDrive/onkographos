# AbacusGS

Also called: AbacusGS compact, AbacusGS with multi-draw

## Overview
AbacusGS is a rendering method for 3D Gaussian Splatting that eliminates the per-splat depth sort by storing the blending order of splats in the scene layout using an octree structure [S1, unofficial]. It groups splats into octree boxes, stores each box's splats in a fixed order along a specific axis, and at render time only sorts the visible boxes by centroid depth and determines the reading direction (forward or reverse) for each box using a single dot product [S1, unofficial]. Unlike sort-free methods that change the compositing operator, AbacusGS retains the standard 3DGS over operator, allowing it to use existing 3DGS models with only a fine-tuning step [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A trained 3D Gaussian Splatting model (set of $N$ Gaussians with means $\mu_i$, covariances $\Sigma_i$, opacities $\alpha_i$, and spherical harmonics coefficients) and a camera position $o$ [S1, unofficial].
- Output: A rasterized image [S1, unofficial].

**Data Structures:**
1.  **Splat Array:** A contiguous array of $N$ splats [S1, unofficial].
2.  **Octree Boxes:** The splats are grouped into $B$ boxes [S1, unofficial]. Each box $b$ holds $n_b \le K$ splats in a contiguous range starting at `start_b` [S1, unofficial].
3.  **Box Header:** Each box stores:
    -   `start_b`: Index into the splat array.
    -   `cell_id`: Octree cell identifier.
    -   `culling_radius`: For frustum/camera culling.
    -   `a_b`: A unit vector axis (see "Write-time axis selection").
    -   `centroid`: $\bar{\mu}_b$, the mean of the splat means in the box.

**Parameters:**
-   $K$: Maximum number of splats per octree box. Default $K=128$ [S1, unofficial]. $K=64$ lengthens OpenGL frame time, while $K=256$ increases loss [S1, unofficial].
-   $M$: Morton code bit depth. Default 48-bit [S1, unofficial].

**Algorithm Steps:**

1.  **Write-time: Build Octree and Determine Axis** [S1, unofficial]
    1.  Sort all $N$ splats by the 48-bit Morton code of their centers $\mu_i$ [S1, unofficial].
    2.  Build an adaptive octree on these sorted splats [S1, unofficial]. Leaves are the largest nodes holding at most $K$ splats [S1, unofficial]. If a node at depth 16 holds more than $K$ splats, split it into chunks of $K$ splats [S1, unofficial].
    3.  For each leaf box $b$:
        a.  Compute the centroid $\bar{\mu}_b = \frac{1}{n_b} \sum_{i \in b} \mu_i$ [S1, unofficial].
        b.  Compute the axis $a_b$:
            i.  Let $\mathcal{C}$ be the set of training camera positions [S1, unofficial].
            ii. For each camera $c \in \mathcal{C}$, compute the unit vector $v_{bc} = \frac{\bar{\mu}_b - c}{\|\bar{\mu}_b - c\|}$ [S1, unofficial].
            iii. Compute the covariance matrix $P = \sum_{c \in \mathcal{C}} v_{bc} v_{bc}^T$ [S1, unofficial].
            iv. Set $a_b$ to the principal eigenvector of $P$ [S1, unofficial].
            *Note: For 360-degree captures, the mean direction cancels out, but the principal eigenvector remains well-defined [S1, unofficial].*
        c.  Sort the splats inside box $b$ in ascending order of the dot product $a_b \cdot \mu_i$. Store this sorted order in the box's contiguous memory range [S1, unofficial].

2.  **Fine-tuning (Optional but Recommended)** [S1, unofficial]
    -   Perform a short fine-tuning process on the existing 3DGS model using the exact two-level blending order described below. This adapts the Gaussian parameters to minimize errors caused by the approximate ordering [S1, unofficial]. Without fine-tuning, the initial PSNR loss is 1.27 dB; with fine-tuning, it drops to 0.13 dB [S1, unofficial].

3.  **Render-time: Box Sorting and Direction Determination** [S1, unofficial]
    1.  Identify the set of $V$ visible boxes (e.g., via frustum culling) [S1, unofficial].
    2.  Sort these $V$ boxes by their centroid depth $\bar{z}_b$:
        $$ \bar{z}_b = f \cdot (\bar{\mu}_b - o) $$
        where $f$ is the viewing axis (typically the camera forward vector) and $o$ is the camera position [S1, unofficial].
        Let the sorted order be $\pi = [\rho_{b_1}, \dots, \rho_{b_V}]$ such that $\bar{z}_{b_1} \le \dots \le \bar{z}_{b_V}$ [S1, unofficial].
    3.  For each visible box $b$ in the sorted order $\pi$:
        a.  Determine the reading direction sign $s_b$:
            $$ s_b = \text{sign}((\bar{\mu}_b - o) \cdot a_b) $$
        b.  If $s_b > 0$, read the splats in box $b$ in the stored order (ascending $a_b \cdot \mu_i$) [S1, unofficial].
        c.  If $s_b \le 0$, read the splats in box $b$ in reverse stored order [S1, unofficial].
    4.  Render the splats using the standard 3DGS over operator in the determined order [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def morton_3d(x, y, z):
    """Standard 3D Morton code (bit interleaving). Returns a 48-bit integer. [G]"""
    # Assumes coordinates are scaled to [0, 63] for 48-bit output.
    return ((int(x) & 0x3F) << 12) | ((int(y) & 0x3F) << 6) | (int(z) & 0x3F)

def compute_abacusgs(splats, training_cameras, K=128):
    """
    splats: List of dicts with keys 'mu' (3,), 'cov' (3,3), 'alpha', 'sh', etc.
    training_cameras: List of camera positions (3,)
    K: Max splats per box
    Returns: boxes (list of box dicts), splat_array (list of splats in box order)
    """
    # 1. Sort splats by Morton code
    morton_codes = [morton_3d(s['mu'][0], s['mu'][1], s['mu'][2]) for s in splats]
    sorted_indices = np.argsort(morton_codes)
    sorted_splats = [splats[i] for i in sorted_indices]
    
    boxes = []
    splat_array = []
    
    for i in range(0, len(sorted_splats), K):
        chunk = sorted_splats[i:i+K]
        if not chunk:
            break
            
        mus = np.array([s['mu'] for s in chunk])
        centroid = np.mean(mus, axis=0)
        
        # Compute axis a_b
        directions = []
        for cam_pos in training_cameras:
            v = centroid - cam_pos
            v = v / np.linalg.norm(v)
            directions.append(v)
        directions = np.array(directions)
        
        P = np.zeros((3, 3))
        for v in directions:
            P += np.outer(v, v)
            
        eigenvalues, eigenvectors = np.linalg.eigh(P)
        axis_a = eigenvectors[:, -1]
        
        # Sort splats within box by a_b . mu
        dot_products = np.dot(mus, axis_a)
        local_sorted_indices = np.argsort(dot_products)
        
        box_splats = [chunk[j] for j in local_sorted_indices]
        
        # Compute culling radius as max distance from centroid to splat mean
        radii = np.linalg.norm(mus - centroid, axis=1)
        culling_radius = np.max(radii) if len(radii) > 0 else 0.0
        
        box = {
            'start': len(splat_array),
            'centroid': centroid,
            'axis': axis_a,
            'radius': culling_radius,
            'count': len(box_splats)
        }
        
        boxes.append(box)
        splat_array.extend(box_splats)
        
    return boxes, splat_array

def render_abacusgs(boxes, splat_array, camera_pos, camera_forward):
    """
    Render using AbacusGS ordering. [G] Culling omitted for brevity.
    """
    # 1. Cull invisible boxes (simplified: assume all visible for this example)
    visible_boxes = boxes
    
    # 2. Sort visible boxes by centroid depth
    # z_bar = f . (mu_bar - o)
    depths = [np.dot(camera_forward, b['centroid'] - camera_pos) for b in visible_boxes]
    sorted_box_indices = np.argsort(depths)
    sorted_boxes = [visible_boxes[i] for i in sorted_box_indices]
    
    render_order = []
    
    for b in sorted_boxes:
        # Determine direction
        diff = b['centroid'] - camera_pos
        dot = np.dot(diff, b['axis'])
        
        start_idx = b['start']
        count = b['count']
        box_splats = splat_array[start_idx:start_idx+count]
        
        if dot > 0:
            # Read forward
            order = list(range(count))
        else:
            # Read reverse
            order = list(range(count-1, -1, -1))
            
        for idx in order:
            render_order.append(box_splats[idx])
            
    return render_order
```

**Edge Cases and Pitfalls:**
-   **360-degree captures:** The mean direction from training cameras to the box centroid may be zero. Using the principal eigenvector of the covariance matrix ensures the axis $a_b$ remains well-defined [S1, unofficial].
-   **Large Splats:** Splats larger than their assigned box receive no special treatment, potentially causing ordering artifacts [S1, unofficial].
-   **Fine-tuning:** Without fine-tuning, the approximation error is significant (~1.27 dB PSNR loss). Fine-tuning is required to achieve near-baseline quality (~0.13 dB loss) [S1, unofficial].
-   **Hardware Differences:** On desktop GPUs with fast radix sorts, the performance gain is smaller compared to OpenGL/CPU-based renderers where the sort is the bottleneck [S1, unofficial].

## Operating characteristics
-   **Time Complexity:**
    -   Write-time requires sorting $N$ splats by Morton code and building an octree [S1, unofficial].
    -   Render-time sorts only the $V$ visible boxes by centroid depth, scaling with $V \ll N$ [S1, unofficial].
-   **Memory Complexity:**
    -   The compact format uses 16-byte headers per box and stores splats in a contiguous array [S1, unofficial].
    -   In GPU memory, it needs less than a tenth of the bytes of standard 3DGS [S1, unofficial].
    -   File size is an order of magnitude smaller than the PLY format of 3DGS [S1, unofficial].
-   **Measured Performance:**
    -   On an OpenGL viewer with CPU ordering, AbacusGS renders frames 4.5 times faster than per-splat sorting [S1, unofficial].
    -   Ordering time drops from 24.1 ms (3DGS depth sort) to 4.6 ms (AbacusGS multi-draw) at 1x resolution on OpenGL [S1, unofficial].
    -   In browser emulation (headless Chrome, phone viewport, CPU throttled 4x), AbacusGS achieves 60 FPS, while 3DGS stays below 60 FPS (26-51 FPS) [S1, unofficial].
-   **Strengths:**
    -   Eliminates the most expensive part of the rendering pipeline (per-splat sorting) on CPU-based or hardware-rasterized viewers [S1, unofficial].
    -   Compatible with existing 3DGS models and training code via fine-tuning [S1, unofficial].
    -   Compact file format enables faster loading and lower memory usage [S1, unofficial].
-   **Limitations:**
    -   Requires a fine-tuning step to achieve high visual quality [S1, unofficial].
    -   Performance gain is less pronounced on GPUs with very fast sorting hardware [S1, unofficial].
    -   Ordering artifacts may occur for splats significantly larger than their octree box [S1, unofficial].

## Background
AbacusGS was introduced in the paper "AbacusGS: Gaussian Splatting without Per-Splat Sorting" [S1, unofficial]. The method is inspired by the abacus, where the position of a bead stores a digit and holds a partial result of the computation. AbacusGS uses the order of storage in the same way, grouping splats into small octree boxes where the depth order inside a box changes little with the camera, except for a reversal when the camera moves to the other side of the patch [S1, unofficial].

## Sources
[S1] AbacusGS: Gaussian Splatting without Per-Splat Sorting, https://doi.org/10.48550/arxiv.2611.01534, fetched 2026-11-04 (unofficial)

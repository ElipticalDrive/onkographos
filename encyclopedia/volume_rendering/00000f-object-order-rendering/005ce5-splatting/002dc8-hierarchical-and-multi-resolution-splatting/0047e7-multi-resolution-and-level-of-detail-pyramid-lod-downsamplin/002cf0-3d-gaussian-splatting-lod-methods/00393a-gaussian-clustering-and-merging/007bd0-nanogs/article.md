# NanoGS

Also called: Post-hoc Gaussian Merging, iterative kNN pairing + I-divergence style cost + MPMM merge, nanogs

## Overview
NanoGS is a post-hoc compression method for 3D Gaussian Splatting (3DGS) that reduces the number of splats by iteratively merging pairs until a target count is reached [S1, unofficial]. It differs from simple opacity-based pruning by merging Gaussians to preserve volume and appearance, thereby avoiding the edge smearing artifacts that occur when averaging different DC colors across boundaries [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ 3D Gaussians $G = \{G_i\}$, where each $G_i$ has position $\mathbf{x}_i$, covariance $\mathbf{S}_i$, opacity $\alpha_i$ (logit), DC color coefficient $\mathbf{f}_{dc, i}$, linear scale $\mathbf{s}_i$, and rotation $\mathbf{q}_i$ [S1, unofficial].
*   **Output:** A reduced set of $N'$ Gaussians ($N' < N$) [S1, unofficial].

**Data Structures:**
*   `xyz`: $(N, 3)$ float64 positions.
*   `covariance`: $(N, 3, 3)$ symmetric positive-definite matrices [G].
*   `opacity`: $(N, 1)$ logit values.
*   `f_dc`: $(N, 3)$ DC color coefficients (Spherical Harmonics degree 0).
*   `scale_lin`: $(N, 3)$ linear scale values (maintained internally to prevent geometric inflation from mixing log/linear scales) [S1, unofficial].
*   `rotation`: $(N, 4)$ quaternions.

**Parameters:**
*   `k`: Number of nearest neighbors to consider for pairing. Default: 16 [S1, unofficial].
*   `max_src`: Cap on the number of source splats used for kNN queries. 0 means all splats. Default: 0 [S1, unofficial].
*   `keep`: Retention ratio of Gaussians to keep after compression. Typical values: 0.5 or 0.1 [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** While current Gaussian count $> \lfloor N \times \text{keep} \rfloor$, repeat the following loop [S1, unofficial].
2.  **k-NN Pairing:** Convert `xyz` positions to numpy, build a `cKDTree`, and query $k$ nearest neighbors for a subset of source points (capped at `max_src`) [S1, unofficial].
3.  **Cost Computation:** For each candidate edge $(i, j)$, compute a composite cost:
    *   **Geometric Cost:** Euclidean distance $d_{ij} = \|\mathbf{x}_i - \mathbf{x}_j\|$ [S1, unofficial].
    *   **Appearance Cost:** Normalized L2 distance of DC colors:
        $$ \text{app}_{ij} = \frac{\|\mathbf{f}_{dc, i} - \mathbf{f}_{dc, j}\|_2}{\text{median}_{(u,v)}(\|\mathbf{f}_{dc, u} - \mathbf{f}_{dc, v}\|_2)} $$
        [S1, unofficial].
    *   **Total Cost:** Combine $d_{ij}$ and $\text{app}_{ij}$ for sorting [S1, unofficial].
4.  **Greedy Disjoint Matching:** Sort candidate edges by total cost in ascending order. Iterate through sorted edges and select a pair $(i, j)$ if neither $i$ nor $j$ has already been selected in the current iteration [S1, unofficial].
5.  **Merging (MPMM):** For each selected pair $(i, j)$, compute the merged Gaussian $G_{merged}$ using Mass-Weighted Moments (MPMM) [S1, unofficial]:
    *   **Weight Calculation:**
        $$ w = \exp\left(1.5 \log(2\pi) + \log(\sigma(\alpha)) + \sum_{k=1}^3 \log(s_k)\right) $$
        where $\alpha$ is opacity, $\sigma$ is the sigmoid function, and $s_k$ are the linear scale components [S1, unofficial].
    *   **Merged Position:**
        $$ \mathbf{x}_{merged} = \frac{w_i \mathbf{x}_i + w_j \mathbf{x}_j}{w_i + w_j} $$
        [S1, unofficial].
    *   **Merged Covariance:**
        $$ \mathbf{S}_{merged} = \frac{w_i \mathbf{S}_i + w_j \mathbf{S}_j + w_i (\mathbf{x}_i - \mathbf{x}_{merged})(\mathbf{x}_i - \mathbf{x}_{merged})^T + w_j (\mathbf{x}_j - \mathbf{x}_{merged})(\mathbf{x}_j - \mathbf{x}_{merged})^T}{w_i + w_j} $$
        [S1, unofficial].
    *   **Merged Opacity:**
        $$ \alpha_{merged} = 1 - (1 - \alpha_i)(1 - \alpha_j) $$
        The result is converted back to logit space for storage [S1, unofficial].
    *   **Merged DC Color:**
        $$ \mathbf{f}_{dc, merged} = \frac{w_i \mathbf{f}_{dc, i} + w_j \mathbf{f}_{dc, j}}{w_i + w_j} $$
        [S1, unofficial].
6.  **Update State:** Replace $G_i$ and $G_j$ with $G_{merged}$ in the dataset and repeat the loop until the target count is met [S1, unofficial].

**Pitfalls:**
*   Ill-conditioned covariance matrices cause `torch.linalg.eigh` to abort the entire batch. Handled by chunking the eigendecomposition, adding diagonal jitter, and falling back to a diagonal approximation for failing chunks [S1, unofficial].
*   Mixing log-scale and linear-scale representations across merge rounds causes geometric inflation (e.g., scale 4.9e20). Handled by explicitly maintaining `scale_lin` (linear sigma) for covariance computation and `scaling` (log-scale) for output [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch
from scipy.spatial import cKDTree

def sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x))

def compute_weight(opacity_logit, scale_lin):
    """Compute MPMM weight w."""
    alpha = sigmoid(opacity_logit)
    log_scale_sum = torch.sum(torch.log(scale_lin + 1e-8), dim=1)
    const = 1.5 * np.log(2 * np.pi)
    return torch.exp(const + torch.log(alpha + 1e-8) + log_scale_sum)

def decompose_covariance(S):
    """Decompose covariance matrix S into scale and rotation. Handles ill-conditioned matrices."""
    # Chunking and jitter fallback as per source handling [S1, unofficial]
    S_jittered = S + torch.eye(3, device=S.device).unsqueeze(0) * 1e-6
    eigenvalues, eigenvectors = torch.linalg.eigh(S_jittered)
    eigenvalues = torch.clamp(eigenvalues, min=1e-8)
    scale = torch.sqrt(eigenvalues)
    # Ensure proper rotation (det = 1)
    if torch.det(eigenvectors) < 0:
        eigenvectors[:, 0] *= -1
    return scale, eigenvectors

def merge_gaussians(gaussians, target_count, k=16, max_src=0):
    xyz = gaussians['xyz'].clone()
    f_dc = gaussians['f_dc'].clone()
    opacity = gaussians['opacity'].clone()
    scale_lin = gaussians['scale_lin'].clone()
    rotation = gaussians['rotation'].clone()
    covariance = gaussians['covariance'].clone()

    current_count = xyz.shape[0]

    while current_count > target_count:
        pts = xyz.detach().cpu().numpy().astype(np.float64)

        if max_src > 0 and max_src < len(pts):
            subset_idx = np.random.choice(len(pts), max_src, replace=False)
            subset_pts = pts[subset_idx]
            tree = cKDTree(subset_pts)
            dist, nn_indices = tree.query(pts[subset_idx], k=k, workers=-1)
            global_indices = subset_idx
        else:
            tree = cKDTree(pts)
            dist, nn_indices = tree.query(pts, k=k, workers=-1)
            global_indices = np.arange(len(pts))

        candidates = []
        app_diffs = []
        for i_local in range(len(global_indices)):
            i_global = global_indices[i_local]
            for j_local in range(1, k):
                j_global = global_indices[nn_indices[i_local, j_local]]
                if i_global >= j_global:
                    continue
                d = dist[i_local, j_local]
                app_diff = torch.norm(f_dc[i_global] - f_dc[j_global], p=2)
                app_diffs.append(app_diff)
                candidates.append((d, app_diff, i_global, j_global))

        if not app_diffs:
            break
        median_app = torch.median(torch.stack(app_diffs))
        if median_app == 0:
            median_app = 1.0

        for i in range(len(candidates)):
            d, app_diff, i_g, j_g = candidates[i]
            app_norm = app_diff / median_app
            cost = d + app_norm
            candidates[i] = (cost, i_g, j_g)

        candidates.sort(key=lambda x: x[0])

        used = set()
        pairs_to_merge = []
        for cost, i_g, j_g in candidates:
            if i_g not in used and j_g not in used:
                pairs_to_merge.append((i_g, j_g))
                used.add(i_g)
                used.add(j_g)

        new_xyz = []
        new_fdc = []
        new_opacity = []
        new_scale_lin = []
        new_rotation = []
        new_covariance = []

        for i_g, j_g in pairs_to_merge:
            wi = compute_weight(opacity[i_g], scale_lin[i_g])
            wj = compute_weight(opacity[j_g], scale_lin[j_g])

            x_merged = (wi * xyz[i_g] + wj * xyz[j_g]) / (wi + wj)

            diff_i = (xyz[i_g] - x_merged).unsqueeze(1)
            diff_j = (xyz[j_g] - x_merged).unsqueeze(1)
            S_merged = (wi * covariance[i_g] + wj * covariance[j_g] +
                        wi * (diff_i @ diff_i.transpose(0, 1)) +
                        wj * (diff_j @ diff_j.transpose(0, 1))) / (wi + wj)

            alpha_merged = 1.0 - (1.0 - sigmoid(opacity[i_g])) * (1.0 - sigmoid(opacity[j_g]))
            alpha_logit_merged = torch.log(alpha_merged / (1.0 - alpha_merged + 1e-8) + 1e-8)

            fdc_merged = (wi * f_dc[i_g] + wj * f_dc[j_g]) / (wi + wj)

            scale_merged, rot_merged = decompose_covariance(S_merged)
            # Clamp scale to prevent geometric inflation from log/linear mixing [S1, unofficial]
            scale_merged = torch.clamp(scale_merged, max=1e6)

            new_xyz.append(x_merged)
            new_fdc.append(fdc_merged)
            new_opacity.append(alpha_logit_merged)
            new_scale_lin.append(scale_merged)
            new_rotation.append(rot_merged)
            new_covariance.append(S_merged)

        for idx in range(current_count):
            if idx not in used:
                new_xyz.append(xyz[idx])
                new_fdc.append(f_dc[idx])
                new_opacity.append(opacity[idx])
                new_scale_lin.append(scale_lin[idx])
                new_rotation.append(rotation[idx])
                new_covariance.append(covariance[idx])

        xyz = torch.stack(new_xyz, dim=0)
        f_dc = torch.stack(new_fdc, dim=0)
        opacity = torch.stack(new_opacity, dim=0)
        scale_lin = torch.stack(new_scale_lin, dim=0)
        rotation = torch.stack(new_rotation, dim=0)
        covariance = torch.stack(new_covariance, dim=0)

        current_count = xyz.shape[0]

    return {
        'xyz': xyz, 'f_dc': f_dc, 'opacity': opacity,
        'scale_lin': scale_lin, 'rotation': rotation, 'covariance': covariance
    }
```

## Operating characteristics
*   **Time Complexity:** The dominant cost is the k-NN search and the iterative merging loop. Each iteration requires building a KDTree ($O(N \log N)$) and sorting edges ($O(E \log E)$ where $E$ is the number of candidate edges) [G]. The number of iterations is proportional to the reduction ratio [G].
*   **Memory Complexity:** $O(N)$ for storing Gaussian properties. The k-NN step requires temporary storage for distances and indices [G].
*   **Performance:** The method is effective at reducing Gaussian count while preserving visual quality better than simple pruning [S1, unofficial]. However, the iterative nature can be slow for large $N$ if not optimized (e.g., using `max_src`) [S1, unofficial].
*   **Strengths:** Preserves volume and appearance; avoids edge smearing; simple to implement as a post-processing step [S1, unofficial].
*   **Limitations:** Flat structure (no LOD); potential for ill-conditioned covariance matrices during merge; sensitive to the choice of `k` and cost function [S1, unofficial].
*   **When to use:** When a flat, compressed set of Gaussians is needed for inference or storage, and hierarchical rendering is not required [G].
*   **When not to use:** When multi-resolution rendering (LOD) is needed; when real-time merging during training is required (though the source mentions training-time integration, the core method is post-hoc) [S1, unofficial].

## Background
NanoGS is a post-hoc compression method for 3D Gaussian Splatting [S1, unofficial]. It is part of the broader effort to reduce the computational and memory overhead of 3DGS by merging splats based on geometric and appearance similarity [S1, unofficial].

## Sources
[S1] 1a11bb11ccc11dddd/training-time-gaussian-merging, https://github.com/1a11bb11ccc11dddd/training-time-gaussian-merging, fetched 2026-11-08 (unofficial)

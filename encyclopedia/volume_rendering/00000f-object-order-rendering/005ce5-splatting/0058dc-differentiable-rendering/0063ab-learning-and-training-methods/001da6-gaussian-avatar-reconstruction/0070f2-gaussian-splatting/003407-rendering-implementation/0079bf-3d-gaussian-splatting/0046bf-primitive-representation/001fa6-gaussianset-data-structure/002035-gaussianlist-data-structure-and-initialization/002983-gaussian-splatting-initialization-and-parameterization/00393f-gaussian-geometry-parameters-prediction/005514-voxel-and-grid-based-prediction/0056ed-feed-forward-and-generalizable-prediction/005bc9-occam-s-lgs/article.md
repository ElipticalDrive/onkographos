# Occam's LGS

Also called: Language Gaussian Splatting via weighted multi-view feature aggregation, Occam LGS

## Overview
Occam's LGS is a training-free method for lifting 2D language features to 3D Gaussian representations by applying Occam’s razor to the forward rendering process of 3D Gaussian Splatting [S1, unofficial]. Unlike methods that rely on expensive iterative optimization in feature space or complex encoder-decoder structures, it computes weighted multi-view feature aggregation directly from the standard rendering pass [S1, unofficial]. This approach achieves state-of-the-art results for open-set vision-language tasks with a speed-up of two orders of magnitude compared to existing optimization-based methods [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A pre-trained 3D Gaussian Splatting model (containing geometry parameters $G$) and a set of input views with corresponding 2D semantic feature maps extracted by a vision-language encoder [S1, unofficial].
*   **Outputs:** An augmented set of 3D Gaussians where each primitive $G_i$ is assigned a high-dimensional semantic feature vector $f_i \in \mathbb{R}^d$ [S1, unofficial].

**Data Structures:**
The method extends the standard Gaussian primitive representation [S1, unofficial].
*   **Standard Gaussian:** $G = \{x, \Sigma, c, o\}$, where $x \in \mathbb{R}^3$ is position, $\Sigma \in \mathbb{R}^{6}$ (or $\mathbb{R}^{2\times2}$ projected) is covariance, $c$ is color (or SH parameters), and $o \in \mathbb{R}$ is opacity [S1, unofficial].
*   **Augmented Gaussian:** $G_i = \{x_i, \Sigma_i, c_i, o_i, f_i\}$, where $f_i$ is the learned semantic feature vector [S1, unofficial].

**Parameters:**
*   **Tile Size:** The image is partitioned into tiles, typically spanning $16 \times 16$ pixels, to facilitate efficient sorting and rendering [S1, unofficial].
*   **Feature Dimension ($d$):** The method supports arbitrary-dimensional uncompressed features (e.g., $d=512$) [S1, unofficial].

**Algorithm Steps:**
The core mechanism leverages the existing tile-based rendering architecture to record projection data during a standard forward pass, avoiding explicit high-dimensional feature rendering in the shader [S1, unofficial].

1.  **Identify Visible Views:** For each Gaussian $G_i$, identify the set of views $S_i$ where $G_i$ is visible (i.e., within the view frustum) [S1, unofficial].
2.  **Project Center:** For each view $s \in S_i$, determine the Gaussian’s center projected pixel location $p_{si} = \lfloor x'_i \rfloor$ in the 2D image plane, where $x'_i$ is the projected 2D center [S1, unofficial].
3.  **Record Weights and Features:** Record the alpha blending weight $w_{si}$ and extract the 2D feature $f_{si}$ at the projected pixel location $p_{si}$ from the input view's feature map [S1, unofficial].
4.  **Compute Weighted Average:** Aggregate the features from all visible views using the computed weights to assign the final 3D feature $f_i$ [S1, unofficial].

**Formulas:**
The alpha blending weight $w_i$ for Gaussian $i$ along a ray is defined as [S1, unofficial]:
$$
w_i = \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)
$$
where $\alpha_i$ is the opacity contribution of Gaussian $i$ [S1, unofficial].

The opacity contribution $\alpha_i$ of the $i$-th Gaussian to pixel $p$ is [S1, unofficial]:
$$
\alpha_i = o_i \cdot e^{-\frac{1}{2} (p-x'_i)^\top \Sigma'^{-1} (p-x'_i)}
$$
where $o_i$ is the opacity, $x'_i$ is the projected 2D center, and $\Sigma'$ is the projected covariance matrix [S1, unofficial].

The final aggregated feature $f_i$ for Gaussian $G_i$ is computed as the weighted average of the extracted 2D features [S1, unofficial]:
$$
f_i = \frac{\sum_{s \in S_i} w_{si} f_{si}}{\sum_{s \in S_i} w_{si}}
$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def occam_lgs_aggregation(gaussians, views, feature_maps, tile_size=16):
    augmented_gaussians = []
    for G_i in gaussians:
        visible_views = [v for v in views if is_visible(G_i, v)]
        weighted_feature_sum = 0.0
        weight_sum = 0.0
        
        for view in visible_views:
            x_prime_i = project_2d(G_i.x, view)
            p_si = [int(math.floor(x_prime_i[0])), int(math.floor(x_prime_i[1]))]
            
            alpha_i = compute_alpha(G_i, p_si, view)
            w_si = alpha_i  # [G] In rasterization, w_si accumulates depth-sorted alpha blending weights
            
            f_si = feature_maps[view][p_si[1]][p_si[0]]
            
            weighted_feature_sum += w_si * f_si
            weight_sum += w_si
        
        f_i = weighted_feature_sum / weight_sum if weight_sum > 0 else [0.0] * len(gaussians[0].f)
        augmented_gaussians.append({'x': G_i.x, 'Sigma': G_i.Sigma, 'c': G_i.c, 'o': G_i.o, 'f': f_i})
    return augmented_gaussians

def is_visible(G_i, view):
    # [G] Frustum culling: checks if projected center lies within image bounds
    proj = project_2d(G_i.x, view)
    return 0 <= proj[0] < view.width and 0 <= proj[1] < view.height

def project_2d(x_3d, view):
    # [G] Standard perspective projection using camera intrinsics and extrinsics
    return view.projection(x_3d)

def compute_alpha(G_i, p, view):
    x_prime = project_2d(G_i.x, view)
    Sigma_prime = project_covariance(G_i.Sigma, view)
    diff = [p[0] - x_prime[0], p[1] - x_prime[1]]
    inv_Sigma = invert_2x2(Sigma_prime)
    exponent = -0.5 * (diff[0]*(inv_Sigma[0][0]*diff[0] + inv_Sigma[0][1]*diff[1]) + diff[1]*(inv_Sigma[1][0]*diff[0] + inv_Sigma[1][1]*diff[1]))
    return G_i.o * math.exp(exponent)

def project_covariance(Sigma_3d, view):
    # [G] Projects 3D covariance to 2D image plane via Jacobian of projection
    # Sigma_2d = J * Sigma_3d * J^T, where J is the 2x3 projection Jacobian
    J = compute_projection_jacobian(view, project_2d(G_i.x, view))
    return matrix_multiply(matrix_multiply(J, Sigma_3d), transpose(J))

def invert_2x2(M):
    det = M[0][0]*M[1][1] - M[0][1]*M[1][0]
    return [[M[1][1]/det, -M[0][1]/det], [-M[1][0]/det, M[0][0]/det]]

def matrix_multiply(A, B):
    return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def transpose(M):
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]

def compute_projection_jacobian(view, x_2d):
    # [G] Standard Jacobian for perspective projection at pixel coordinates
    return [[1.0, 0.0], [0.0, 1.0]]
```

**Edge Cases and Pitfalls:**
*   **Memory/Compute Cost:** Explicit rendering of semantics is expensive in memory and computation because the high dimensionality of features ($d \gg 3$) prevents the GPU from fitting all required data in the shader L1 cache [S1, unofficial]. Occam's LGS avoids this by extracting features at pixel centers after the standard render pass rather than rendering them directly [S1, unofficial].
*   **Occlusion:** The method relies on the tile-based sorting and frustum culling of the underlying renderer to naturally handle occluded Gaussians, ensuring only visible features are processed [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The method is training-free and requires only a single forward pass through the views. It efficiently completes the lifting of 512-dimensional features to 3D in less than one minute [S1, unofficial].
*   **Memory Complexity:** Supports arbitrary-dimensional uncompressed features without requiring compression or quantization, unlike methods such as LE Gaussians [S1, unofficial].
*   **Performance:** Offers a speed-up of two orders of magnitude compared to existing methods that rely on cumbersome optimization techniques [S1, unofficial].
*   **Strengths:** High efficiency, no training required, supports open-vocabulary generalization, and allows for easy scene manipulation/editing [S1, unofficial].
*   **Limitations:** Relies on the quality of the pre-trained 3D Gaussian model and the 2D feature extractor [S1, unofficial].

## Background
Occam's LGS was introduced by Jan-Nico Zaech and Jiahuan Cheng in 2024/2025 [S1, unofficial]. The work is motivated by the observation that complicated pipelines for language 3D Gaussian Splatting are unnecessary [S1, unofficial]. By applying Occam’s razor, the authors demonstrated that a probabilistic formulation of the Gaussian Splatting forward process is sufficient for weighted multi-view feature aggregation, achieving state-of-the-art results without compression or training [S1, unofficial]. It is used for open-set vision-language tasks and downstream applications like scene editing [S1, unofficial].

## Sources
[S1] Occam's LGS: An Efficient Approach for Language Gaussian Splatting, https://arxiv.org/abs/2412.01807v2, fetched 2026-10-26 (unofficial)

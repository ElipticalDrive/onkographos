# 2D Planar Image Alignment

Also called: Joint optimization of 2D image content and per-patch homography warps

## Overview
2D Planar Image Alignment is a joint optimization technique that estimates a 2D image field and per-patch homography warps from overlapping image patches [S2, unofficial]. It minimizes the reconstruction error between warped patches and the learned field, serving as a simplified proxy for 3D joint optimization by operating purely in the 2D plane without depth or occlusion reasoning [S1][S2, unofficial][S3, unofficial]. It differs from sibling geometric losses by explicitly optimizing homography parameters $P_{2d}$ alongside a low-rank tensor image field $F_{2d}$ filtered by a Gaussian kernel to prevent overfitting [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $L_{2d}$ overlapping image patches $I_{2d} = \{I_1, \dots, I_{L_{2d}}\}$ cropped from a ground truth image [S2, unofficial].
*   **Outputs:** A learned 2D image field $F_{2d}: \mathbb{R}^2 \to \mathbb{R}^2$ and a set of homography parameters $P_{2d} = \{P_1, \dots, P_{L_{2d}}\}$ [S2, unofficial].

**Data Structures:**
1.  **Homography Parameters ($P_{2d}$):** Each $P_i$ is a $3 \times 3$ matrix parameterized by the Lie algebra $\mathfrak{sl}(3)$ and initialized to $\vec{0}$ [S2, unofficial].
2.  **Image Field ($F_{2d}$):** Represented by a 2D decomposed low-rank tensor $T_{2d} \in \mathbb{R}^{h \times w}$, filtered by a 2D Gaussian kernel $N_{2d}$ [S2, unofficial]:
    $$ F_{2d}(x) = (N_{2d} *_{2d} T_{2d})(x) = \left(N_{2d} *_{2d} \sum_{r=1}^{R} v_r^X \otimes v_r^Y\right)(x) $$
    where $v_r^X \in \mathbb{R}^w$, $v_r^Y \in \mathbb{R}^h$, and $\otimes$ is the outer product [S2, unofficial].
3.  **Gaussian Kernel ($N_{2d}$):** Constructed as $N_{2d}(\sigma) = N_{1d}(\sigma) \otimes N_{1d}(\sigma)$, where $N_{1d}(\sigma) \in \mathbb{R}^{L_N}$ is discretely sampled and clamped to a maximum of 1.0 [S2, unofficial]:
    $$ N_{1d}(\sigma) = \begin{cases} \min\left(1, \frac{1}{\sqrt{2\pi\sigma^2}} e^{-\frac{x^2}{2\sigma^2}}\right) & \text{if } \sigma > 0.0001 \\ \delta & \text{otherwise} \end{cases} $$
    [S2, unofficial].

**Numbered Steps:**
1.  **Initialization:** Initialize homography parameters $P_{2d}$ to zero (identity homography) [S2, unofficial]. Initialize low-rank tensor components $v_r^X, v_r^Y$ for $F_{2d}$ [G].
2.  **Sampling:** For each iteration, sample pixels $u$ from the overlapping patches $I_{2d}$ [S2, unofficial].
3.  **Warping:** For each patch $i$ and pixel $u \in U_{2d}$, compute the warped coordinate $u' = W_{2d}(P_i, u)$ using the homography transformation [S2, unofficial].
4.  **Field Evaluation:** Evaluate the image field at the warped coordinate: $\hat{c} = F_{2d}(u')$ by convolving $T_{2d}$ with $N_{2d}$ and interpolating [S2, unofficial].
5.  **Loss Calculation:** Compute the reconstruction loss:
    $$ \mathcal{L}_{2d}(F_{2d}, P_{2d}) = \sum_{i=1}^{L_{2d}} \sum_{u \in U_{2d}} \| F_{2d}(W_{2d}(P_i, u)) - I_{iu} \|^2 $$
    where $I_{iu}$ is the color of pixel $u$ in input patch $I_i$ [S2, unofficial].
6.  **Optimization:** Perform gradient-based optimization to minimize $\mathcal{L}_{2d}$ with respect to $F_{2d}$ and $P_{2d}$ [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def gaussian_1d(sigma, size):
    """Generate 1D Gaussian kernel N_1d(sigma) as per [S2, unofficial]."""
    if sigma < 0.001:
        # Assign to discrete impulse function delta when sigma < 0.001 [S2, unofficial]
        kernel = np.zeros(size)
        kernel[size // 2] = 1.0
        return kernel
    
    x = np.arange(size) - size // 2
    # Formula: min(1, (1/sqrt(2*pi*sigma^2)) * exp(-x^2/(2*sigma^2)))
    kernel = np.exp(-x**2 / (2 * sigma**2))
    kernel = kernel / np.sqrt(2 * np.pi * sigma**2)
    kernel = np.minimum(1.0, kernel)  # Clamp to max 1.0
    return kernel

def gaussian_2d(sigma, size):
    """Generate 2D Gaussian kernel N_2d(sigma) = N_1d(sigma) ⊗ N_1d(sigma) [S2, unofficial]."""
    n1d = gaussian_1d(sigma, size)
    return np.outer(n1d, n1d)

def compute_low_rank_tensor(vectors_x, vectors_y):
    """Compute T_2d = sum_{r=1}^R v_r^X ⊗ v_r^Y [S2, unofficial]."""
    T_2d = np.zeros((vectors_y[0].shape[0], vectors_x[0].shape[0]))
    for vx, vy in zip(vectors_x, vectors_y):
        T_2d += np.outer(vy, vx)
    return T_2d

def convolve2d(image, kernel):
    """Apply 2D convolution (filtering) to T_2d [S2, unofficial]."""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    out = np.zeros_like(image)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            out[i, j] = np.sum(padded[i:i+kh, j:j+kw] * kernel)
    return out

def warp_coordinate(u, P_i):
    """Warp 2D coordinate u using homography P_i [S2, unofficial]."""
    u_homo = np.array([u[0], u[1], 1.0])
    u_warped_homo = P_i @ u_homo
    return u_warped_homo[:2] / u_warped_homo[2]

def loss_2d_planar_alignment(patches, vectors_x, vectors_y, P_list, sigma, kernel_size):
    """Compute the 2D Planar Image Alignment loss [S2, unofficial]."""
    L_2d = len(patches)
    h, w = patches[0].shape[:2]
    
    # Build T_2d and filter it to get F_2d
    T_2d = compute_low_rank_tensor(vectors_x, vectors_y)
    kernel_2d = gaussian_2d(sigma, kernel_size)
    F_2d_field = convolve2d(T_2d, kernel_2d)
    
    total_loss = 0.0
    
    for i in range(L_2d):
        patch = patches[i]
        P_i = P_list[i]
        
        for y in range(h):
            for x in range(w):
                u = np.array([x, y])
                u_warped = warp_coordinate(u, P_i)
                
                # Bilinear interpolation at warped coordinate [G]
                x_f, y_f = u_warped
                x0, y0 = int(np.floor(x_f)), int(np.floor(y_f))
                x1, y1 = x0 + 1, y0 + 1
                
                # Clamp indices to image boundaries [G]
                x0 = max(0, min(x0, w - 1))
                y0 = max(0, min(y0, h - 1))
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                
                dx = x_f - x0
                dy = y_f - y0
                
                val = (1 - dx) * (1 - dy) * F_2d_field[y0, x0] + \
                      dx * (1 - dy) * F_2d_field[y0, x1] + \
                      (1 - dx) * dy * F_2d_field[y1, x0] + \
                      dx * dy * F_2d_field[y1, x1]
                
                gt_color = patch[y, x]
                total_loss += np.sum((val - gt_color) ** 2)
                    
    return total_loss / (L_2d * h * w)
```

**Parameters:**
*   $\sigma$: Standard deviation of the Gaussian kernel. Numerical instability occurs when $\sigma < 0.001$ [S2, unofficial].
*   $R$: Number of components in the low-rank decomposition. Not given in the sources.
*   $L_N$: Size of the discrete kernel. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Numerical Instability:** When $\sigma < 0.001$, the Gaussian kernel calculation becomes numerically unstable; the source assigns $N_{1d}(\sigma)$ to a discrete impulse function $\delta$ [S2, unofficial].
*   **Boundary Conditions:** Warped coordinates may fall outside the image boundaries, requiring proper interpolation and boundary handling [G].
*   **Overfitting:** Without Gaussian filtering, the low-rank tensor may overfit to patch noise; filtering strength can be adjusted during training [S2, unofficial].

## Subtopics

### 2D Image Field Homography Estimation
A 2D variant of radiance field estimation for homography-based panorama stitching [S3, unofficial]. It uses a 2D coordinate network to render a stitched image [S3, unofficial]. Unlike the basic alignment which minimizes pixel-wise L2 error, this variant penalizes color constancy of backward warps to a reference crop using a Huber function [S3, unofficial]. At each iteration, a reference crop $r$ is randomly selected, and other crops $i$ are aligned to it using the composed homography $H'_{ri} = H_r^{-1} \cdot H_i$ [S3, unofficial]. Evaluation uses scale noise $H \in \{0.05, 0.1, 0.15\}$ and fixed translation noise of 0.2 [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Simplifies joint optimization by removing 3D complexities like depth and occlusion [S3, unofficial].
*   **Limitations:** Limited to planar scenes or patches where homography is a valid approximation; cannot handle non-lambertian surfaces or occlusions inherent in 3D scenes [S3, unofficial].
*   **When to Use:** When aligning 2D image patches or when using 2D alignment as a proxy for 3D joint optimization [S1][S2, unofficial].

## Background
The method is introduced as a simpler 2D example of joint optimization to mimic the computational properties of 3D joint optimization [S1][S2, unofficial]. It builds upon the decomposed low-rank tensor representation from TensoRF [S2, unofficial] and the BARF framework for 2D image field and homography estimation [S3, unofficial].

## Sources
[S1] Improving Robustness for Joint Optimization of Camera Pose and Decomposed Low-Rank Tensorial Radiance Fields, https://doi.org/10.1609/aaai.v38i2.27859, fetched 2026-10-26
[S2] Improving Robustness for Joint Optimization of Camera Poses and Decomposed Low-Rank Tensorial Radiance Fields, https://doi.org/10.48550/arxiv.2402.13252, fetched 2026-10-26 (unofficial)
[S3] ACCV 2024 Open Access Repository, https://openaccess.thecvf.com/content/ACCV2024/html/Garg_Direct_Alignment_for_Robust_NeRF_Learning_ACCV_2024_paper.html, fetched 2026-10-29 (unofficial)

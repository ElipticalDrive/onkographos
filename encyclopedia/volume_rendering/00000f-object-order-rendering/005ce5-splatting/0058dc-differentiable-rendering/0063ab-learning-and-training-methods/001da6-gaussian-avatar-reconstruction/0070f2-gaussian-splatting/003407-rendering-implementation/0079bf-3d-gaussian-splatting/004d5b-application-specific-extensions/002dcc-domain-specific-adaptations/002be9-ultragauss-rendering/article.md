# UltraGauss Rendering

Also called: 3D Gaussian Splatting for Ultrasound, Ultrasound Gaussian Splatting

## Overview
UltraGauss Rendering is a differentiable rendering method for 3D ultrasound volumes that treats the ultrasound probe plane as a 3D intersection target rather than a 2D projection target [S1, unofficial]. It evaluates Gaussian opacity using 3D Mahalanobis distance, thereby avoiding the occlusion modeling required in visual spectrum rendering [S1, unofficial]. Unlike standard 3D Gaussian Splatting which projects Gaussians to 2D image space, UltraGauss intersects 3D Gaussians with the probe plane in 3D space [S1, unofficial].

## How it works
**Inputs:** 3D Gaussian primitives defined by mean $\mu_i$, covariance $\Sigma_i$, color $c_i$, and opacity $\alpha_i$; probe transform matrix $W$ mapping world space to probe space; background color $c_{BG}$ and opacity coefficient $\alpha_{BG}$; probability density percentage $p$ for bounding box calculation [S1, unofficial].
**Outputs:** Rendered color $\hat{c}(x)$ and opacity $\hat{\alpha}(x)$ for each pixel $x$ in the 2D probe grid [S1, unofficial].

**Data Structures:**
*   **Gaussian Primitive:** Stores $\mu_i \in \mathbb{R}^3$, $\alpha_i \in \mathbb{R}$, $c_i \in \mathbb{R}^3$ [S1, unofficial]. The covariance $\Sigma_i$ is not stored directly but parameterized by a lower-triangular matrix $L \in \mathbb{R}^{3 \times 3}$ and scalar $\beta$ [S1, unofficial].
*   **Lower-Triangular Matrix $L$:** Defined as:
    $$ L = \begin{bmatrix} L_{11}^2 + \beta & 0 & 0 \\ L_{12} & L_{22}^2 + \beta & 0 \\ L_{13} & L_{12} & L_{33}^2 + \beta \end{bmatrix} $$
    where $L_{jk}$ are learnable parameters and $\beta > 0$ is a small regularization constant ensuring positive definiteness [S1, unofficial].
*   **Bounding Box:** For each Gaussian, a 3D axis-aligned bounding box $[b^{\min}, b^{\max}]$ is computed to cull non-intersecting primitives [S1, unofficial].

**Steps:**

1.  **Coordinate Transformation:** Transform Gaussian parameters to the probe's coordinate frame using the transform matrix $W$ [S1, unofficial]. The transformed mean and covariance are computed as:
    $$ \mu_i^{3D} = W \mu_i $$
    $$ \Sigma_i^{3D} = W \Sigma_i W^T $$
    Note: The source notation $\mu_i^{3D} = W^{-1} (W \mu_i)$ simplifies to $\mu_i$, indicating a likely notation inconsistency in the source; for implementation, $\mu_i^{3D} = W \mu_i$ is used [S1, unofficial].
2.  **Covariance Inverse:** Compute the inverse covariance in the probe frame using the lower-triangular factorization: $\Sigma_i^{3D -1} = (W \Sigma_i W^T)^{-1}$ [S1, unofficial].
3.  **Bounding Box Calculation:** Compute the 3D bounding box for the Gaussian in the probe frame. The box encompasses $p\%$ of the probability density [S1, unofficial].
    $$ b^{\min/\max} = \mu_i^{3D} \pm \sqrt{\lambda v} $$
    where $\lambda = \frac{\chi_{3,1-p}^2}{\det(\Sigma_i^{3D})}$ and $v$ corresponds to the diagonal elements of $\Sigma_i^{3D}$ [G].
4.  **Phase 1: Load Balancing/Rejection:** Iterate through all Gaussians [S1, unofficial]. Reject those whose cut-off boundaries do not intersect the probe plane [S1, unofficial]. The probe plane is at $z=0$ in the probe coordinate frame [S1, unofficial]. A Gaussian intersects the plane if $b^{\min}_3 \le 0 \le b^{\max}_3$ [S1, unofficial]. If $b^{\min}_3 > 0$ or $b^{\max}_3 < 0$, the Gaussian is rejected [S1, unofficial]. Compact the list of accepted Gaussians using buffer compaction [S1, unofficial].
5.  **Phase 2: Rasterization:** For each accepted Gaussian, iterate only over 2D pixels $x$ inside the 2D bounding box of the probe plane intersection [S1, unofficial]. The 2D bounding box is defined by $b^{\min}_1 \le x_1 \le b^{\max}_1$ and $b^{\min}_2 \le x_2 \le b^{\max}_2$ [S1, unofficial].
    For each pixel $x$ in this range:
    a. Lift $x$ to 3D in the probe frame: $x_{|0} = [x_1, x_2, 0]^T$ [S1, unofficial].
    b. Compute the squared Mahalanobis distance:
       $$ d^2 = (x_{|0} - \mu_i^{3D})^T \Sigma_i^{3D -1} (x_{|0} - \mu_i^{3D}) $$
    c. Compute the Gaussian opacity:
       $$ \hat{\alpha}_i(x) = \alpha_i \exp \left( -\frac{1}{2} d^2 \right) $$
    d. Atomically add to pixel accumulators for color $\hat{c}(x)$ and opacity $\hat{\alpha}(x)$:
       $$ \hat{\alpha}(x) \leftarrow \hat{\alpha}(x) + \hat{\alpha}_i(x) $$
       $$ \hat{c}(x) \leftarrow \hat{c}(x) + \hat{\alpha}_i(x) c_i $$
6.  **Background and Final Color:** After processing all Gaussians, add the uniform background component [S1, unofficial].
    $$ \hat{\alpha}(x) = \hat{\alpha}(x) + \alpha_{BG} $$
    $$ \hat{c}(x) = \frac{1}{\hat{\alpha}(x)} \left( \hat{c}(x) + \alpha_{BG} c_{BG} \right) $$
    where $\alpha_{BG}$ is a small constant added for numerical stability to avoid division by zero [S1, unofficial].

**Parameters:**
*   $\alpha_{BG}$: Background opacity coefficient. Value not given in the sources, but described as small to avoid division by zero [S1, unofficial].
*   $p$: Probability density percentage for bounding box. Typically 95%, corresponding to $\chi_{3,1-p}^2 = 7.815$ [S1, unofficial].
*   $\beta$: Regularization constant in $L$. Value not given in the sources, but $\beta > 0$ [S1, unofficial].
*   Initialization of $\mu_i$: Uniformly at random within the imaged volume boundaries [S1, unofficial].
*   Initialization of $L_{ij}$: Uniformly randomly initialized between 0.04 and 0.05, corresponding to a variance between 0.0017 and 0.0043 [S1, unofficial].
*   Learning rate for Gaussian parameters: 0.05 [S1, unofficial].
*   Learning rate for means $\mu_i$: Starting value of 0.00016 with exponential decay scheduler [S1, unofficial].
*   Optimizer: Adam [S1, unofficial].
*   Sigmoid activation is used to constrain $\alpha_i$ to $[0, 1]$ [S1, unofficial].

**Pitfalls:**
*   Quaternion normalization for covariance parameterization causes numerical instabilities in this setting [S1, unofficial]. Replaced by lower-triangular matrix parameterization with $\beta$ regularization [S1, unofficial].
*   Inverting ill-conditioned $\Sigma^{-1}$ explicitly for resampling is numerically unstable [S1, unofficial]. Solved by using the lower-triangular factorization $L$ which allows efficient inversion via forward substitution [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def ultra_gauss_render(gaussians, W, background_color, background_opacity, p=0.95):
    """
    Render 3D Gaussians onto the ultrasound probe plane.
    
    Args:
        gaussians: List of tuples (mu, L, alpha, color).
                   mu: 3-vector, L: 3x3 lower-triangular, alpha: scalar, color: 3-vector.
        W: 3x3 matrix transforming world coordinates to probe coordinates [S1, unofficial].
        background_color: 3-vector.
        background_opacity: float.
        p: float, probability density percentage (default 0.95).
        
    Returns:
        rendered_color: (H, W_grid, 3) tensor.
        rendered_opacity: (H, W_grid) tensor.
    """
    # Chi-squared value for 3 degrees of freedom at p=95% [S1, unofficial]
    chi2_val = 7.815 if p == 0.95 else 7.815
    
    # Initialize accumulators for the probe grid (H, W_grid)
    # Assume H, W_grid are known from the probe grid dimensions
    acc_color = np.zeros((H, W_grid, 3))
    acc_alpha = np.zeros((H, W_grid))
    
    accepted = []
    for mu, L, alpha, color in gaussians:
        # 1. Transform to probe frame [S1, unofficial]
        mu_3D = W @ mu
        Sigma = L @ L.T
        Sigma_3D = W @ Sigma @ W.T
        
        # 2. Compute bounding box [S1, unofficial]
        # b_min/max = mu_3D +/- sqrt(lambda * v)
        # lambda = chi2 / det(Sigma_3D)
        # v: Diagonal elements of Sigma_3D [G]
        det_Sigma_3D = np.linalg.det(Sigma_3D)
        lambda_val = chi2_val / det_Sigma_3D
        v = np.diag(Sigma_3D)
        offset = np.sqrt(lambda_val * v)
        b_min = mu_3D - offset
        b_max = mu_3D + offset
        
        # 3. Rejection: probe plane is z=0 in probe frame [S1, unofficial]
        if b_min[2] > 0 or b_max[2] < 0:
            continue
            
        accepted.append((mu_3D, Sigma_3D, alpha, color, b_min[:2], b_max[:2]))
        
    # 4. Rasterization [S1, unofficial]
    for mu_3D, Sigma_3D, alpha, color, b_min_2d, b_max_2d in accepted:
        Sigma_3D_inv = np.linalg.inv(Sigma_3D)
        x1_min = max(0, int(np.floor(b_min_2d[0])))
        x1_max = min(W_grid - 1, int(np.ceil(b_max_2d[0])))
        x2_min = max(0, int(np.floor(b_min_2d[1])))
        x2_max = min(H - 1, int(np.ceil(b_max_2d[1])))
        
        for x2 in range(x2_min, x2_max + 1):
            for x1 in range(x1_min, x1_max + 1):
                x_3D = np.array([x1, x2, 0.0])
                diff = x_3D - mu_3D
                d2 = diff @ (Sigma_3D_inv @ diff)
                alpha_i = alpha * np.exp(-0.5 * d2)
                
                acc_alpha[x2, x1] += alpha_i
                acc_color[x2, x1] += alpha_i * color
                
    # 5. Background and final color [S1, unofficial]
    acc_alpha += background_opacity
    acc_color += background_opacity * background_color[np.newaxis, np.newaxis, :]
    rendered_color = acc_color / acc_alpha[:, :, np.newaxis]
    rendered_opacity = acc_alpha
    
    return rendered_color, rendered_opacity
```

## Subtopics

### Volumetric Gaussian Splatting (AVIS)
Renders volumetric data by projecting Gaussians to 2D, modeling occlusion [G]. Choose when rendering standard volumetric data with depth cues [G]. [Volumetric Gaussian Splatting (AVIS)](1875-volumetric-gaussian-splatting-avis.md)

### Gaussian Splatting for Microscopy
Adapts Gaussian Splatting for microscopy images, likely handling specific noise or resolution characteristics [G]. Choose for microscopy data [G]. [Gaussian Splatting for Microscopy](3301-gaussian-splatting-for-microscopy.md)

## Operating characteristics
*   **Time Complexity:** Depends on the number of Gaussians $N$ and the number of pixels $P$ covered by the bounding boxes [G]. The rejection phase is $O(N)$ [G]. The rasterization phase is $O(\sum_{i \in \text{accepted}} \text{pixels}_i)$ [G]. With efficient bounding box culling, this is significantly faster than naive $O(N \cdot P)$ [G].
*   **Memory Complexity:** $O(N)$ to store Gaussian parameters [G]. $O(P)$ for the output buffers [G].
*   **Measured Performance:** Tested on NVIDIA RTX A4000 GPU [S1, unofficial]. Supports up to 2 million Gaussians with respectable reconstruction times [S1, unofficial]. 100k, 200k, and 2M Gaussians variants were tested [S1, unofficial].
*   **Strengths:** Avoids occlusion modeling errors inherent in projecting 3D Gaussians to 2D for ultrasound [S1, unofficial]. Efficient CUDA implementation [S1, unofficial].
*   **Limitations:** Requires 3D Mahalanobis distance calculation per pixel, which is more expensive than 2D projection [S1, unofficial]. Numerical stability requires careful parameterization of covariance [S1, unofficial].
*   **When to use:** 3D ultrasound volume reconstruction [S1, unofficial].
*   **When not to use:** Standard RGB image rendering where occlusion is important [S1, unofficial].

## Background
UltraGauss was introduced in the paper "UltraGauss: Ultrafast Gaussian Reconstruction of 3D Ultrasound Volumes" [S1, unofficial]. It adapts 3D Gaussian Splatting for the specific domain of ultrasound, where the probe plane intersects the volume rather than projecting it [S1, unofficial]. The method was developed to address the limitations of standard Gaussian Splatting in ultrasound, specifically the incorrect modeling of occlusions and the lack of interior volume representation from surface-only point clouds [S1, unofficial].

## Sources
[S1] UltraGauss: Ultrafast Gaussian Reconstruction of 3D Ultrasound Volumes, https://doi.org/10.48550/arXiv.2505.05643, fetched 2026-10-27 (unofficial)

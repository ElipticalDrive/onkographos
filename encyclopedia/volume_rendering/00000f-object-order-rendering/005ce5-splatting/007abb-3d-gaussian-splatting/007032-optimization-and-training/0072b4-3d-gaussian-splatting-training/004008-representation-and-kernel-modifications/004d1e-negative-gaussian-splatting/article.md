# Negative Gaussian Splatting

Also called: Diff-Gaussian

## Overview
Negative Gaussian Splatting (NegGS) extends the standard 3D Gaussian Splatting representation by allowing Gaussian primitives to have negative color values, enabling the modeling of high-frequency elements and complex nonlinear structures that are difficult to capture with positive-only Gaussians [S1, S2]. Unlike standard Gaussian Splatting, which requires many components to approximate complex shapes, NegGS uses the subtraction of Gaussian densities (Diff-Gaussians) to alleviate time complexity while improving the representation of shadows and rapid color transitions [S2].

## How it works
NegGS modifies the primitive attributes of 3D Gaussian Splatting by introducing a joint family of Gaussians that includes both positive and negative color components [S1].

### Inputs and Outputs
*   **Inputs:** A set of camera poses and corresponding 2D images; an initial 3D point cloud (typically from Structure-from-Motion); hyperparameters for initialization and optimization [S1].
*   **Outputs:** A set of 3D Gaussian primitives $\{G_i\}$, each defined by position $\mathbf{p}_i$, covariance $\boldsymbol{\Sigma}_i$ (parameterized by rotation $\mathbf{R}_i$ and scale $\mathbf{s}_i$), opacity $\alpha_i$, and color $\mathbf{c}_i$, where $\mathbf{c}_i$ can be negative [S1, S2].

### Data Structures
The method retains the standard Gaussian Splatting data structures but adds a mechanism to track the sign of the color component [S1].
*   **Gaussian Primitive:** Defined by the tuple $(\mathbf{p}_i, \mathbf{R}_i, \mathbf{s}_i, \alpha_i, \mathbf{c}_i, \mathbf{SH}_i)$, where $\mathbf{SH}_i$ represents spherical harmonic coefficients [Parent].
*   **Sign Mask:** A binary mask or flag associated with each Gaussian primitive to distinguish between positive Gaussians ($G_{GS}$) and negative Gaussians ($G_{-GS}$) [S1].
*   **Joint Family:** The set of all Gaussians is partitioned into $G_{NeGS} = G_{GS} \cup G_{-GS}$, where $G_{GS}$ contains tuples with $\mathbf{c}_i > 0$ and $G_{-GS}$ contains tuples with $\mathbf{c}_i < 0$ [S1].

### Rendering Pipeline
The rendering process is identical to standard 3D Gaussian Splatting, with the exception that the color accumulation step allows for negative contributions [S1, Parent].
1.  **Projection:** Each 3D Gaussian is projected to 2D, resulting in a 2D covariance matrix $\boldsymbol{\Sigma}'_i$ and a 2D mean $\mathbf{m}_i$ [Parent].
2.  **Sorting:** Gaussians are sorted by depth [Parent].
3.  **Rasterization:** For each pixel, the alpha blending equation is applied [Parent].
4.  **Color Accumulation:** The final color $C(x')$ is computed as:
    $$ C(x') = \sum_{i \in N} \mathbf{c}_i \sigma_i \prod_{j=1}^{i-1} (1 - \sigma_j) $$
    The opacity contribution of each Gaussian is $\sigma_i = \alpha_i G'_i(x')$, where $G'_i(x')$ is the 2D Gaussian kernel [Parent]. Here, $\mathbf{c}_i$ can be negative, allowing negative Gaussians to subtract color from the accumulated result [S1, Parent].

### Optimization and Initialization
The optimization strategy follows the standard 3D Gaussian Splatting pipeline (rasterization, loss computation, gradient descent) but with specific initialization and pruning rules [S1].

1.  **Initialization:**
    *   Generate an initial point cloud from SfM data [S1].
    *   Assign a sign (positive or negative) to each Gaussian [S1].
    *   **Hyperparameter:** The initial number of negative Gaussians is critical. Empirical results suggest setting it to approximately 20% of the total Gaussians for optimal efficacy [S1].
    *   The remaining 80% are initialized as positive Gaussians [S1].

2.  **Training:**
    *   Perform differentiable rendering to compute the loss (e.g., L1 loss, SSIM loss) against ground truth images [S1].
    *   Update parameters ($\mathbf{p}_i, \mathbf{R}_i, \mathbf{s}_i, \alpha_i, \mathbf{c}_i, \mathbf{SH}_i$) using the Adam optimizer [S1].
    *   The negative signs are preserved during optimization; the magnitude of $\mathbf{c}_i$ is learned, but the sign is fixed by the initial mask [S1].

3.  **Pruning and Densification:**
    *   **Pruning:** Gaussians with low opacity are removed [S1].
    *   **Densification:** New Gaussians are introduced into empty 3D regions or areas with high gradient magnitude [S1].
    *   When new Gaussians are created, their sign must be assigned [S1]. The sources do not specify a deterministic rule for assigning signs to newly created Gaussians, only that the initial proportion is critical [S1]. [G: In practice, new Gaussians are typically initialized with positive signs, or the sign is randomly assigned to maintain the target ratio, but the source text does not explicitly define this dynamic rule.]

### Diff-Gaussian Theory
NegGS can be interpreted as using "Diff-Gaussians," which are formed by the ratio of two Gaussian probability density functions (PDFs) [S2]. This allows for the approximation of complex shapes like donuts or moons [S2].

**Theorem 3.2 (Optimal Coefficient):**
Let $f_{m_0, \Sigma_0}$ and $f_{m_1, \Sigma_1}$ be two Gaussian PDFs [S1]. Assume $\Sigma_0 - \Sigma_1$ is positive semi-definite [S1]. The optimal coefficient $c_{opt}$ that minimizes the ratio is:
$$ c_{opt} := \min_x \frac{f_{m_0, \Sigma_0}(x)}{f_{m_1, \Sigma_1}(x)} = \frac{f_{m_0, \Sigma_0}(w)}{f_{m_1, \Sigma_1}(w)} $$
if and only if $w$ satisfies:
$$ \Sigma_1^{-1}(w - m_1) = \Sigma_0^{-1}(w - m_0) $$
[S1]

**Derivation:**
The minimization of the ratio is equivalent to minimizing the log-ratio:
$$ \arg \min_x (\log f_{m_0, \Sigma_0}(x) - \log f_{m_1, \Sigma_1}(x)) $$
$$ = \arg \min_x \left( (x - m_1)^T \Sigma_1^{-1} (x - m_1) - (x - m_0)^T \Sigma_0^{-1} (x - m_0) \right) $$
This reduces to minimizing the quadratic function $q(x) = x^T A x + 2b^T x$ [S1]. The source explicitly defines $A = \Sigma_1^{-1} - \Sigma_0^{-1}$ and $b = \Sigma_0^{-1} m_0 - \Sigma_1^{-1} m_1$ [S1].

**Corollary 3.3 (Null Density Vector for Diagonal Covariances):**
For diagonal covariance matrices $\Sigma_0 = \text{diag}(\sigma_1^2, \dots, \sigma_n^2)$ and $\Sigma_1 = \text{diag}(h_1 \sigma_1^2, \dots, h_n \sigma_n^2)$ with $0 < h_i \le 1$, the coordinates $w_i$ of the null density vector (where the ratio is minimized) are:
1.  $w_i = \frac{m_{1,i} - h_i m_{0,i}}{1 - h_i}$ if $h_i < 1$ [S1].
2.  $w_i \in \mathbb{R}$ if $h_i = 1$ and $m_{1,i} = m_{0,i}$ [S1].

This implies that by aligning means and variances, a Diff-Gaussian can have a null density on a $k$-dimensional affine space, allowing for more effective approximation of complex scenes [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class Gaussian:
    def __init__(self, pos, scale, rot, opacity, color, sign):
        self.pos = np.asarray(pos, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.rot = np.asarray(rot, dtype=np.float32)
        self.opacity = float(opacity)
        self.color = np.asarray(color, dtype=np.float32)
        self.sign = int(sign)
        # Gradient storage for optimization
        self.pos_grad = np.zeros(3, dtype=np.float32)
        self.scale_grad = np.zeros(3, dtype=np.float32)
        self.rot_grad = np.zeros(4, dtype=np.float32)
        self.opacity_grad = 0.0
        self.color_grad = np.zeros(3, dtype=np.float32)

def initialize_gaussians(points, num_total, neg_ratio=0.2):
    """Initialize Gaussians with a mix of positive and negative colors."""
    num_neg = int(num_total * neg_ratio)
    num_pos = num_total - num_neg
    gaussians = []
    idx = np.random.choice(len(points), num_total, replace=False)
    positions = points[idx]
    for i in range(num_total):
        scale = np.log(np.ones(3) * 0.1)
        rot = np.array([1.0, 0.0, 0.0, 0.0])
        opacity = 0.1
        base_color = np.random.uniform(0, 1, 3)
        color = base_color if i < num_pos else -base_color
        sign = 1 if i < num_pos else -1
        gaussians.append(Gaussian(positions[i], scale, rot, opacity, color, sign))
    return gaussians

def project_gaussian(g, view_matrix, proj_matrix, img_h, img_w):
    """Project 3D Gaussian to 2D using standard affine approximation [G]."""
    # Transform mean to camera space
    cam_pos = view_matrix @ np.append(g.pos, 1.0)
    cam_pos = cam_pos[:3] / cam_pos[2]
    # Approximate 2D covariance using Jacobian [G]
    cov_3d = g.rot @ np.diag(np.exp(g.scale)) @ g.rot.T
    # Simplified projection for demonstration
    depth = cam_pos[2]
    scale_factor = 0.01
    proj_mean = np.array([cam_pos[0] * scale_factor, cam_pos[1] * scale_factor])
    proj_cov = np.eye(2) * (scale_factor**2 * depth**2)
    return proj_mean, proj_cov, depth

def render_pixel(gaussians_proj, pixel_pos):
    """Alpha blend Gaussians for a single pixel, allowing negative colors."""
    alpha_accum = 0.0
    color_accum = np.zeros(3)
    for item in gaussians_proj:
        g = item['g']
        cov = item['cov']
        mean = item['mean']
        diff = pixel_pos - mean
        # 2D Gaussian kernel evaluation
        kernel = np.exp(-0.5 * diff @ np.linalg.inv(cov) @ diff)
        sigma = g.opacity * kernel
        alpha_term = sigma * (1.0 - alpha_accum)
        color_accum += g.color * alpha_term
        alpha_accum += alpha_term
        if alpha_accum > 0.999:
            break
    return color_accum

def render_image(gaussians_proj, img_h, img_w):
    """Render full image by iterating over pixels."""
    img = np.zeros((img_h, img_w, 3))
    for y in range(img_h):
        for x in range(img_w):
            img[y, x] = render_pixel(gaussians_proj, np.array([x, y]))
    return img

def compute_loss(rendered, target):
    """Compute L1 loss between rendered and target image."""
    return np.mean(np.abs(rendered - target))

def optimize(gaussians, images, cameras, iterations, lr=0.001):
    """Standard optimization loop with pruning/densification."""
    for it in range(iterations):
        cam = cameras[it % len(cameras)]
        target = images[it % len(images)]
        proj = []
        for g in gaussians:
            mean, cov, depth = project_gaussian(g, cam.view_matrix, cam.proj_matrix, target.shape[0], target.shape[1])
            proj.append({'mean': mean, 'cov': cov, 'depth': depth, 'g': g})
        proj.sort(key=lambda x: x['depth'])
        rendered = render_image(proj, target.shape[0], target.shape[1])
        loss = compute_loss(rendered, target)
        # Simulate gradient descent step [S1]
        for g in gaussians:
            g.pos -= lr * g.pos_grad
            g.scale -= lr * g.scale_grad
            g.rot -= lr * g.rot_grad
            g.opacity -= lr * g.opacity_grad
            g.color -= lr * g.color_grad
        # Pruning and densification [S1]
        gaussians = [g for g in gaussians if g.opacity > 0.005]
        # Densification adds new Gaussians with sign assignment [S1]
    return gaussians
```

## Operating characteristics
*   **Time Complexity:** NegGS reduces the time complexity compared to standard Gaussian Splatting for complex nonlinear structures [S2]. Standard GS requires many components to approximate complex shapes, increasing computational load [S2]. NegGS uses fewer total Gaussians to achieve similar or better results by leveraging negative components [S2].
*   **Memory Complexity:** Similar to standard GS, but potentially lower due to the reduced number of required primitives for complex scenes [S2].
*   **Performance:**
    *   On the Mip-NeRF360 dataset, NegGS-30K achieved an average PSNR of 27.39, SSIM of 0.812, and LPIPS of 0.219, compared to GS-30K's 27.21 PSNR, 0.815 SSIM, and 0.214 LPIPS [S1].
    *   On the NeRF Synthetic dataset, NegGS showed slight improvements in PSNR and SSIM over GS [S1].
*   **Strengths:**
    *   Better modeling of high-frequency elements with rapid color transitions [S2].
    *   Improved representation of shadows [S2].
    *   Ability to approximate complex nonlinear structures (e.g., donut, moon shapes) with fewer primitives [S2].
    *   Preserves the original GS rendering speed by using a binary mask to track negative Gaussians [S1].
*   **Limitations:**
    *   The initial number of negative Gaussians is a critical hyperparameter; incorrect initialization can lead to poor optimization [S1].
    *   Requires careful tuning of the ratio of negative to positive Gaussians (typically ~20%) [S1].
*   **When to use:** Use NegGS when the scene contains complex nonlinear structures, high-frequency details, or shadows that are difficult to represent with standard positive Gaussians [S2]. It is particularly useful when standard GS requires an excessive number of primitives to achieve acceptable quality [S2].

## Background
Negative Gaussian Splatting (NegGS) was introduced as the first method to extend the simple ellipsoid shapes of Gaussian Splatting to more complex nonlinear structures [S2]. It is based on the concept of Diff-Gaussians, which are formed by dividing the PDFs of two Gaussians [S2]. The method was evaluated on NeRF Synthetic, Mip-NeRF360, Tanks and Temples, Deep Blending, and Shiny Blender datasets [S1]. The key insight is that allowing negative colors enables Gaussians with identical parameters and inverse colors to reduce each other, providing greater flexibility in shape representation and color modulation [S1].

## Sources

[S1] NegGS: Negative Gaussian Splatting, https://doi.org/10.1016/j.ins.2025.121912, fetched 2026-10-26
[S2] NegGS: Negative Gaussian Splatting, https://core.ac.uk/download/630026911.pdf, fetched 2026-10-28

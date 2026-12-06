# HDR Gaussian Splatting

Also called: HDR-GS, High Dynamic Range Gaussian Splatting

## Overview
HDR Gaussian Splatting (HDR-GS) is a framework for efficient High Dynamic Range (HDR) novel view synthesis that renders HDR views and reconstructs Low Dynamic Range (LDR) images with user-controllable exposure time [S1]. It distinguishes itself from standard 3D Gaussian Splatting by employing a Dual Dynamic Range (DDR) Gaussian point cloud model and two Parallel Differentiable Rasterization (PDR) processes to simultaneously handle HDR radiance and LDR tone-mapped appearance [S1]. Unlike NeRF-based HDR methods, it offers significantly faster inference and training times [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of sparse LDR images with known camera poses (recalibrated from NDC to world coordinates) and metadata containing exposure time $\Delta t$ [S1].
*   **Outputs:** An HDR image and an LDR image rendered at a specified target exposure time [S1].

**Data Structures:**
The scene is represented by a set of $N_p$ Dual Dynamic Range (DDR) Gaussians $\mathcal{G} = \{G_i \mid i = 1, \dots, N_p\}$ [S1]. Each Gaussian $G_i$ stores the following attributes:
*   $\mu_i \in \mathbb{R}^3$: Center position.
*   $\Sigma_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix, decomposed into a rotation matrix $R_i \in \mathbb{R}^{3 \times 3}$ and a scaling matrix $S_i \in \mathbb{R}^{3 \times 3}$ such that $\Sigma_i = R_i S_i S_i^\top R_i^\top$ [S1].
*   $\alpha_i \in \mathbb{R}$: Opacity.
*   $k = \{k_{lm} \mid 0 \le l \le L, -l \le m \le l\} \in \mathbb{R}^{(L+1)^2 \times 3}$: Spherical Harmonics coefficients for HDR color [S1].
*   $\Delta t \in \mathbb{R}$: Exposure time scalar, read from photo metadata [S1].
*   $\theta$: Global parameters for three shared Multi-Layer Perceptrons (MLPs), one for each RGB channel [S1].
*   $c_{l,i} \in \mathbb{R}^3$: LDR color, derived on-the-fly from $c_{h,i}$ and $\Delta t$ via the tone-mapper [S1].

**Spherical Harmonics for HDR Color:**
The HDR color $c_{h,i}$ is view-dependent and modeled using Spherical Harmonics (SH) of degree $L$ [S1]. For a view direction $d = (\theta, \phi)$, the HDR color is computed as:
$$ c_{h,i}(d, k) = \exp\left( \sum_{l=0}^{L} \sum_{m=-l}^{l} k_{lm} Y_{lm}(\theta, \phi) \right) $$
where $Y_{lm}: S^2 \to \mathbb{R}$ are the SH basis functions [S1]. The exponential ensures positive radiance values [S1].

**Tone-Mapping via MLP:**
To render LDR images, the HDR color is mapped to LDR space using a tone-mapping function $f_{TM}$ controlled by exposure time $\Delta t$:
$$ c_{l,i} = f_{TM}(c_{h,i} \cdot \Delta t) $$
To avoid vanishing gradients and numerical overflow/underflow associated with direct multiplication in the linear domain, the method operates in the logarithmic domain [S1]. The inverse tone-mapping function is reformulated as:
$$ \log f_{TM}^{-1}(c_{l,i}) = \log c_{l,i} + \log \Delta t $$
Taking the inverse of both sides yields the LDR color prediction:
$$ c_{l,i} = \left( \log f_{TM}^{-1} \right)^{-1} (\log c_{h,i} + \log \Delta t) $$
Three independent MLPs with shared parameters $\theta$ model the function $g_\theta(x) \triangleq \left( \log f_{TM}^{-1} \right)^{-1}(x)$ independently for each RGB channel [S1]. Thus, the LDR color is computed as:
$$ c_{l,i} = g_\theta(\log c_{h,i} + \log \Delta t) $$
The MLPs typically use ReLU activations for intermediate layers and Sigmoid for the final output to constrain color ranges [S1].

**Parallel Differentiable Rasterization (PDR):**
The rendering process uses two parallel rasterization passes [S1]:
1.  **HDR Pass:** Rasterizes the view-dependent HDR colors $c_{h,i}(d)$ using standard alpha compositing to produce the HDR image [S1].
2.  **LDR Pass:** Rasterizes the computed LDR colors $c_{l,i}$ (derived from $c_{h,i}$ and $\Delta t$ via the MLP) to produce the LDR image [S1].

**Algorithm Steps:**
1.  **Initialization:** Recalibrate camera parameters from NDC to world coordinates using Structure-from-Motion (SfM) to establish a suitable data foundation for 3DGS [S1]. Initialize Gaussian positions $\mu_i$ from SfM points [S1]. Initialize learnable parameters $\alpha_i, R_i, S_i, k, \theta$ [S1].
2.  **Forward Pass (Per View):**
    a. For each Gaussian $i$, compute the view direction $d_i$ from the camera center to $\mu_i$ [G].
    b. Compute HDR color $c_{h,i}(d_i)$ using the SH expansion (Eq. 7) [S1].
    c. Compute LDR color $c_{l,i}$ using the tone-mapper: $c_{l,i} = g_\theta(\log c_{h,i} + \log \Delta t)$ [S1].
    d. Project Gaussians to screen space and compute spatial weights $E(G_i, o, r)$ [G].
    e. Perform alpha compositing for the HDR image: $C_{HDR}(o, r) = \sum_{j} c_{h,j}(d_j) \alpha_j E_j \prod_{q<j} (1 - \alpha_q E_q)$ [G].
    f. Perform alpha compositing for the LDR image: $C_{LDR}(o, r) = \sum_{j} c_{l,j} \alpha_j E_j \prod_{q<j} (1 - \alpha_q E_q)$ [G].
3.  **Loss Computation:** Calculate loss between rendered images and ground truth LDR/HDR images [S1].
4.  **Optimization:** Update learnable parameters $\mu_i, R_i, S_i, \alpha_i, k, \theta$ via gradient descent [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def evaluate_sh_basis(l, m, view_dir):
    """Standard SH basis function evaluation for degree l, order m."""
    theta = np.arccos(np.clip(view_dir[2], -1.0, 1.0))
    phi = np.arctan2(view_dir[1], view_dir[0])
    # Simplified Y_lm implementation for pseudocode clarity
    if m >= 0:
        return np.sin(theta)**m * np.cos(m * phi)
    else:
        return np.sin(theta)**abs(m) * np.sin(abs(m) * phi)

def mlp_forward(x, weights, biases):
    """Simple 2-layer MLP with ReLU and Sigmoid activations."""
    h = np.maximum(0, x @ weights[0] + biases[0])
    return np.clip(1.0 / (1.0 + np.exp(-h @ weights[1] - biases[1])), 0.0, 1.0)

def project_gaussian(g, camera_pose):
    """Project 3D Gaussian to 2D screen space."""
    # Standard 3DGS projection: apply camera transform, compute 3x3 covariance,
    # project via Jacobian, compute 2D covariance and mean.
    # Returns dict with screen_center, screen_cov, depth.
    pass  # Standard 3DGS routine [G]

def evaluate_gaussian_2d(cov2d, mean2d, pixel):
    """Compute 2D Gaussian weight at pixel."""
    diff = pixel - mean2d
    inv_cov = np.linalg.inv(cov2d)
    return np.exp(-0.5 * diff @ inv_cov @ diff)

def get_pixels_covered_by_ellipse(cov2d, center, height, width):
    """Return list of pixel coordinates within the 2D Gaussian bounding box."""
    # Compute bounding box from eigenvalues of cov2d
    eigenvalues = np.linalg.eigvalsh(cov2d)
    radius = 3.0 * np.sqrt(np.max(eigenvalues))
    x_min, x_max = int(center[0] - radius), int(center[0] + radius)
    y_min, y_max = int(center[1] - radius), int(center[1] + radius)
    x_min, x_max = max(0, x_min), min(width - 1, x_max)
    y_min, y_max = max(0, y_min), min(height - 1, y_max)
    pixels = []
    for y in range(y_min, y_max + 1):
        for x in range(x_min, x_max + 1):
            pixels.append(np.array([x, y]))
    return pixels

def render_gaussians(gaussians, camera_pose, exposure_time, mlp_weights, mlp_biases, height, width):
    """Parallel Differentiable Rasterization for HDR and LDR."""
    hdr_image = np.zeros((height, width, 3))
    ldr_image = np.zeros((height, width, 3))
    alpha_buffer = np.zeros((height, width))

    # 1. Project and compute colors
    projected = []
    for g in gaussians:
        view_dir = normalize(camera_pose.origin - g.mu)
        # SH evaluation
        sh_sum = np.zeros(3)
        for l in range(g.L + 1):
            for m in range(-l, l + 1):
                sh_sum += g.k[l, m + g.L] * evaluate_sh_basis(l, m, view_dir)
        c_h = np.exp(sh_sum)

        # Tone mapping in log domain
        log_c_h = np.log(np.clip(c_h, 1e-6, None))
        log_dt = np.log(np.clip(exposure_time, 1e-6, None))
        mlp_in = log_c_h + log_dt
        c_l = mlp_forward(mlp_in, mlp_weights, mlp_biases)

        proj = project_gaussian(g, camera_pose)
        proj.c_h = c_h
        proj.c_l = c_l
        projected.append(proj)

    # 2. Sort by depth
    projected.sort(key=lambda x: x.depth)

    # 3. Rasterize
    for g in projected:
        pixels = get_pixels_covered_by_ellipse(g.screen_cov, g.screen_center, height, width)
        for p in pixels:
            weight = evaluate_gaussian_2d(g.screen_cov, g.screen_center, p)
            alpha = g.alpha * weight
            transmittance = 1.0 - alpha_buffer[p[1], p[0]]
            contrib = alpha * transmittance

            hdr_image[p[1], p[0]] += g.c_h * contrib
            ldr_image[p[1], p[0]] += g.c_l * contrib
            alpha_buffer[p[1], p[0]] += contrib

    return hdr_image, ldr_image
```

**Parameters:**
*   $N_p$: Number of 3D Gaussians [S1].
*   $\Delta t$: Exposure time, a scalar $\Delta t \in \mathbb{R}$ read from photo metadata [S1].
*   $L$: Degree of Spherical Harmonics [S1].
*   $\theta$: Global MLP parameters for tone-mapping [S1].

**Edge Cases and Pitfalls:**
*   **Numerical Stability:** Directly modeling $f_{TM}$ in the linear domain can cause vanishing gradients and overflow/underflow due to multiplication with $\Delta t$ [S1]. The logarithmic domain transformation is critical for stability [S1].
*   **Camera Poses:** Existing datasets often provide camera poses in Normalized Device Coordinates (NDC), which are unsuitable for 3DGS [S1]. Recalibration to world coordinates is required [S1].
*   **RGB Channel Independence:** The tone-mapping function is modeled by three independent MLPs for RGB channels because different CRFs may apply to different channels [S1].

## Operating characteristics
*   **Time Complexity:** Training time is significantly reduced compared to NeRF-based methods [S1]. HDR-GS requires only 6.3% of the training time of HDR-NeRF (which takes 9 hours) [S1]. Inference speed is 1000× faster than HDR-NeRF (which takes 8.2 seconds for a 400×400 image) [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** HDR-GS surpasses state-of-the-art NeRF-based methods by 3.84 dB on LDR Novel View Synthesis (NVS) and 1.91 dB on HDR NVS [S1].
*   **Strengths:** High inference speed, low training time, user-controllable exposure for LDR reconstruction, and high fidelity in HDR rendering [S1].
*   **Limitations:** Requires recalibration of camera poses from NDC to world coordinates [S1]. Relies on Spherical Harmonics for HDR color, which may have limited angular resolution depending on degree $L$ [S1].

## Background
HDR Gaussian Splatting was proposed by Cai Yuanhao et al. in the paper "HDR-GS: Efficient High Dynamic Range Novel View Synthesis at 1000x Speed via Gaussian Splatting" [S1]. It addresses the limitations of existing NeRF-based HDR NVS methods, which suffer from long training times and slow inference speeds [S1]. The method builds on the 3D Gaussian Splatting framework [G] and introduces the Dual Dynamic Range (DDR) Gaussian point cloud model and Parallel Differentiable Rasterization (PDR) [S1]. Code and data are released at https://github.com/caiyuanhao1998/HDR-GS [S1].

## Sources
[S1] HDR-GS: Efficient High Dynamic Range Novel View Synthesis at 1000x Speed via Gaussian Splatting, https://arxiv.org/abs/2405.15125v4, fetched 2026-10-26

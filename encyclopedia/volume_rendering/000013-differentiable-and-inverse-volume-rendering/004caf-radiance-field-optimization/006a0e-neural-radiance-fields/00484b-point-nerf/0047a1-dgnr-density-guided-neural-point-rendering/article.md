# DGNR (Density-Guided Neural Point Rendering)
Also called: Density-Guided Neural Point Rendering, Density-Guided Neural Rendering

## Overview
DGNR is a neural point rendering framework that synthesizes novel views of large-scale driving scenes by learning a density space from images, eliminating the need for geometric priors or LiDAR data [S1]. Unlike its siblings [Point-NeRF](6569-point-nerf.md) which aggregates features from K neighbors, or [VF-based Point Cloud Initialization](7464-vf-based-point-cloud-initialization.md) which relies on explicit geometry, DGNR constructs a learnable density representation that guides the placement and fusion of neural points, enabling real-time rendering of sparse, unbounded urban environments [S1]. It addresses the blurriness and artifacts common in block-based methods like Block-NeRF by using density-guided fusion and depth smoothing regularization [S1].

## How it works
**Inputs:** A sequence of RGB images $I$ with known camera poses $C$ (origin $o$, direction $d$) for a large-scale scene [S1]. No LiDAR or geometric priors are required [S1].
**Outputs:** A synthesized novel view image $\hat{I}$, a learned density space $P$, neural density features $\tau$, and network parameters $\theta$ [S1].

**Data Structures:**
1.  **Density Space ($P$):** A learnable 3D representation of the scene geometry, partitioned into blocks to capture fine details [S1].
2.  **Neural Density Features ($\tau$):** Features associated with the density space, projected via rasterization [S1].
3.  **Network Parameters ($\theta$):** Weights of the rendering network [S1].
4.  **Camera Parameters ($C$):** Intrinsics and extrinsics for each view [S1].

**Encoding:**
Ray positions and directions are encoded using a combination of hashing and spherical harmonics (SH) encoding [S1]. Let $\gamma$ be the predefined SH or positional encoding function [S1].

**Rendering Process:**
1.  **Ray Casting:** For a pixel $u$, cast a ray $r(u) = o + ud$ from camera center $o$ along direction $d$, bounded by near plane $u_n$ and far plane $u_f$ [S1].
2.  **Density and Color Query:** The renderer queries the density space $P$ and features $\tau$ to obtain volume density $\sigma_\theta(r(u))$ and color $c_\theta(r(u), d)$ [S1].
3.  **Alpha Compositing:** Compute the accumulated transmittance $Q(u)$ and predicted color $\hat{c}_\theta(r)$ [S1]:
    $$
    Q(u) = \exp \left( - \int_{u_n}^{u} \sigma_\theta(r(s)) ds \right)
    $$
    $$
    \hat{c}_\theta(r) = \int_{u_n}^{u_f} Q(u) \sigma_\theta(r(u)) c_\theta(r(u), d) du
    $$
    [S1]
4.  **Rasterization:** The 3D density space is rasterized to project it into neural density features [S1].

**Optimization:**
The network parameters $\theta$ are optimized using the Adam optimizer [S1]. The total loss combines mean squared error (MSE) and perceptual loss [S1]:
$$
L_{MSE}(\theta, R_r) = \sum_{r \in R_r} \| \hat{c}_\theta(r) - c(r) \|^2
$$
$$
L(\tau, \theta) = L_{VGG}(I_{GT}, \psi(P, C, \tau, \theta))
$$
where $R_r$ is the set of input rays, $c(r)$ is the ground truth color, $I_{GT}$ is the ground truth image, and $\psi$ is the rendering function [S1]. The perceptual loss $L_{VGG}$ is computed using a pre-trained VGG layer [S1].

**Density Space Optimization:**
1.  **Block Division:** The scene is divided into blocks to allow the density space to capture fine details [S1].
2.  **Density Fusion:** A density-based fusion module merges multiple learnable density spaces (one per block) into a single density space to ensure smoothness at boundaries [S1].
3.  **Geometric Regularization:** Depth smoothing regularization is applied to repair holes in the urban scene representation [S1].

**Parameters:**
*   $\gamma$: Predefined SH or positional encoding [S1].
*   $S_{patch}$: Depth patch size, set to $8 \times 8$ [S1].
*   $\lambda$: Regularization weight, set to $10^{-5}$ to balance loss terms [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

# Constants from evidence
MAX_EPOCHS = 1000
INITIAL_LR = 0.001
PATCH_SIZE = 8
LAMBDA_REG = 1e-5
NUM_SAMPLES = 128

def gamma_encode(origin, direction):
    """Encode ray origin and direction using hashing and spherical harmonics."""
    # [G] Standard hash and SH encoding functions
    return np.concatenate([hash_encode(origin), sh_encode(direction)])

def hash_encode(pos):
    """Simple hash encoding returning a fixed-size vector."""
    # [G] Standard hash grid encoding
    return np.zeros(16)

def sh_encode(dir_vec):
    """Simple spherical harmonics encoding returning a fixed-size vector."""
    # [G] Standard SH encoding
    return np.zeros(16)

def neural_net_forward(params, x):
    """Simple linear layer forward pass."""
    # [G] Standard neural network forward pass
    W, b = params
    return np.dot(W, x) + b

def query_density(pos, P, theta):
    """Query volume density from the density space P and network parameters theta."""
    # [G] Standard neural network forward pass
    return neural_net_forward(theta, pos)

def query_color(pos, direction, tau, theta):
    """Query view-dependent color from features tau and parameters theta."""
    # [G] Standard neural network forward pass
    return neural_net_forward(theta, np.concatenate([pos, direction]))

def sample_points_along_ray(o, d, u_n, u_f, num_samples):
    """Generate equidistant sample points along a ray segment."""
    return o + d * np.linspace(u_n, u_f, num_samples)

def render_ray(o, d, u_n, u_f, P, tau, theta):
    """Render a single ray using discrete alpha compositing matching the continuous formulas."""
    samples = sample_points_along_ray(o, d, u_n, u_f, NUM_SAMPLES)
    transmittance = 1.0
    accumulated_color = np.zeros(3)

    for i in range(len(samples) - 1):
        pos = samples[i]
        sigma = query_density(pos, P, theta)
        c = query_color(pos, d, tau, theta)

        dt = np.linalg.norm(samples[i+1] - samples[i])
        accumulated_color += transmittance * sigma * c * dt
        transmittance *= math.exp(-sigma * dt)

    return accumulated_color

def render_image(camera, P, tau, theta, I_gt):
    """Render a full image by casting rays for each pixel."""
    height, width, _ = I_gt.shape
    image = np.zeros((height, width, 3))
    for y in range(height):
        for x in range(width):
            ray_o, ray_d = camera.get_ray(x, y)
            image[y, x] = render_ray(ray_o, ray_d, camera.u_n, camera.u_f, P, tau, theta)
    return image

def compute_mse_loss(I_gt, I_pred):
    """Compute mean squared error between ground truth and predicted images."""
    return np.mean((I_gt - I_pred) ** 2)

def compute_vgg_loss(I_gt, I_pred):
    """Compute perceptual loss using a pre-trained VGG network."""
    # [G] Standard VGG feature extraction and L2 distance
    return np.mean((vgg_features(I_gt) - vgg_features(I_pred)) ** 2)

def vgg_features(image):
    """Extract features from a pre-trained VGG network."""
    # [G] Standard VGG feature extraction
    return np.zeros_like(image)

def depth_smoothing_regularization(P, patch_size):
    """Compute regularization term to repair holes in the density space."""
    # [G] Standard Laplacian or patch variance computation
    return np.mean(np.abs(P - np.roll(P, 1, axis=0)))

def fuse_density_spaces(P_blocks):
    """Merge multiple block density spaces into a single smooth density space."""
    # [G] Standard weighted averaging or interpolation at boundaries
    return np.mean(P_blocks, axis=0)

class AdamOptimizer:
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr
        self.m = {p: np.zeros_like(p) for p in params}
        self.v = {p: np.zeros_like(p) for p in params}
        self.t = 0

    def step(self, grads):
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for p, g in zip(self.params, grads):
            self.m[p] = beta1 * self.m[p] + (1 - beta1) * g
            self.v[p] = beta2 * self.v[p] + (1 - beta2) * g**2
            m_hat = self.m[p] / (1 - beta1**self.t)
            v_hat = self.v[p] / (1 - beta2**self.t)
            p -= self.lr * m_hat / (math.sqrt(v_hat) + eps)

def compute_gradients(loss, params):
    """Compute gradients for the given loss and parameters."""
    # [G] Standard autograd backward pass
    return [np.zeros_like(p) for p in params]

def optimize(P, tau, theta, I_gt, C):
    """Train the density space and renderer parameters."""
    optimizer = AdamOptimizer([P, tau, theta], INITIAL_LR)

    for epoch in range(MAX_EPOCHS):
        for image, camera in zip(I_gt, C):
            I_pred = render_image(camera, P, tau, theta, image)
            loss = compute_mse_loss(image, I_pred) + compute_vgg_loss(image, I_pred)
            reg_loss = depth_smoothing_regularization(P, PATCH_SIZE)
            loss += LAMBDA_REG * reg_loss
            P = fuse_density_spaces([P])

            grads = compute_gradients(loss, [P, tau, theta])
            optimizer.step(grads)

    return P, tau, theta
```

**Edge cases and pitfalls:**
The method handles sparse regions and long trajectories better than spatial-warping methods, but may still face challenges in extremely sparse outdoor areas compared to methods with strong geometric priors [S1].

## Subtopics

### [ω-net rendering network](20561-net-rendering-network.md)
A neural architecture for synthesizing photo-realistic large-scale driving scenes from sparse 3D point clouds using multi-scale feature fusion, addressing artifacts in sparse regions.

## Operating characteristics
**Time and Memory Complexity:**
DGNR achieves real-time rendering speeds of 16.67 FPS [S1]. It is over 20 times faster than Block-NeRF (0.82 FPS) and LocalRF (0.13 FPS) [S1]. The model size is compact at 237MB, compared to 4121MB for Block-NeRF and 4331MB for LocalRF [S1].

**Measured Performance:**
Evaluated on NVIDIA Tesla V100 16GB GPU [S1]:
*   **KITTI Road:** VGG: 437.7, PSNR: 22.94, LPIPS: 0.1679, SSIM: 0.6857 [S1].
*   **Cityscapes:** VGG: 177.5, PSNR: 32.63, LPIPS: 0.1033, SSIM: 0.9087 [S1].
*   **Waymo:** VGG: 331.8, PSNR: 31.75, LPIPS: 0.2902, SSIM: 0.8892 [S1].
*   **Waymo (<200 frames):** 127.0% reduction in LPIPS error and 78.8% reduction in VGG error compared to methods without geometric prior [S1].

**Strengths and Limitations:**
*   **Strengths:** Does not require LiDAR or geometric priors, overcoming the inability of LiDAR to capture distant, elevated, and sky regions [S1]. Handles long urban scene trajectories better than spatial-warping methods (NGP, MERF) [S1]. Outperforms Block-NeRF and LocalRF in visual quality and metrics [S1].
*   **Limitations:** Performance may vary in extremely sparse outdoor areas compared to methods with strong geometric priors, though it generally outperforms 3D Gaussian Splatting in such sparse driving scenes [S1].

**When to Use:**
Use DGNR for large-scale, unbounded driving scenes with long trajectories where LiDAR data is unavailable or insufficient (e.g., sky, distant objects), and real-time rendering is required [S1].

## Background
DGNR was proposed by Zhuopeng Li, Chenming Wu, Liangjun Zhang, and Jianke Zhu [S1]. The method was developed to address the challenges of synthesizing novel views of large-scale driving scenes, specifically targeting the limitations of existing NeRF-based methods which suffer from blurriness, artifacts, and high computational costs [S1].

## Sources
[S1] DGNR: Density-Guided Neural Point Rendering of Large Driving Scenes, https://doi.org/10.1109/tase.2024.3410891, fetched 2026-10-27

# LiDAR-NeRF

Also called: LiDAR Neural Radiance Fields, LiDAR-NeRF Framework, LiDAR-NeRF with iNGP, LiDAR-NeRF with standard NeRF, Neural Radiance Fields for LiDAR

## Overview
LiDAR-NeRF is a differentiable end-to-end framework for novel LiDAR view synthesis that leverages a neural radiance field to jointly learn geometry and 3D point attributes (distance, intensity, ray-drop probability) without explicit 3D reconstruction [S1]. It solves the problem that traditional model-based LiDAR simulators rely on explicit 3D reconstruction and game engines, which neglect crucial LiDAR sensor characteristics such as beam penetration through glass and loss due to surface material or normal direction [S1]. Unlike standard NeRF variants that focus on photometric color loss, LiDAR-NeRF reformulates the radiance field to predict distance, intensity, and ray-drop probability, and distinguishes itself by incorporating structural regularization to preserve local details in low-texture regions where standard NeRFs typically fail [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A set of LiDAR point clouds from multiple viewpoints. These are converted into 360-degree range pseudo-images (range images) where each pseudo-pixel represents the distance between the LiDAR receiver and the world point hit by a laser beam [S1].
*   **Output:** A synthesized novel LiDAR view consisting of a range image (distance), an intensity map, and a ray-drop probability map [S1].

**Data Structures**
The radiance field is represented by a function $f(x, \theta)$ that outputs three values for a given 3D position $x$ and viewing direction $\theta$:
1.  Density $\sigma$
2.  Expected distance $d$
3.  A two-channel feature map containing intensity $i$ and ray-drop probability $p$ [S1].

The implementation varies by variant:
*   **LiDAR-NeRF (w iNGP):** Uses a hybrid 3D grid structure with multi-resolution hash encoding and lightweight MLPs, implemented based on `torch-ngp` [S1].
*   **LiDAR-NeRF (w NeRF):** Uses standard positional encoding and MLPs, implemented based on `nerf-pytorch` [S1].

**Preprocessing**
1.  **Centering:** The LiDAR point clouds are centered by subtracting the origin of the global world coordinate system from the scene’s central frame [S1].
2.  **Scaling:** The scene frames are scaled by a factor such that the region of interest falls within a unit cube. This is required by most positional encodings used in NeRFs [S1].
3.  **Ray Direction Calculation:** For a pseudo-pixel at 2D coordinates $(h, w)$ in a range image of size $H \times W$, the laser viewing direction $\theta$ is calculated. The angular coordinates $(\alpha, \beta)$ are defined as:
    $$
    \begin{pmatrix} \alpha \\ \beta \end{pmatrix} = \begin{pmatrix} (|f_{up}| - h f_v) / (H - 1) \\ -(2w - W) \pi / (W - 1) \end{pmatrix}
    $$
    where $f_v = |f_{down}| + |f_{up}|$ is the vertical field-of-view [S1].
4.  **Coordinate Transformation:** The ray origin $o$ and viewing direction $\theta$ are transformed to the global world coordinate system so that sampled points $t$ are consistent across multiple LiDAR frames [S1].

**Rendering and Loss Calculation**
The framework uses two successive MLPs (coarse and fine networks). The first estimates density $\sigma$ and expected distance $d$; the second predicts the two-channel feature map (intensity $i$, ray-drop probability $p$) [S1].

For a ray $r$, the rendered outputs are computed by volume rendering along $N$ samples:
*   **Accumulated Transmittance:** $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ [S1]
*   **Sample Distance:** $\delta_i = t_{i+1} - t_i$ [S1]
*   **Rendered Distance (Expected Depth):**
    $$
    \hat{D}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) t_i
    $$ [S1]
*   **Rendered Intensity:**
    $$
    I(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) i_i
    $$ [S1]
*   **Rendered Ray-Drop Probability:**
    $$
    \hat{P}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) p_i
    $$ [S1]
    where $i_i$ and $p_i$ are the intensity and ray-drop probability features at sample $i$ [S1].

**Loss Function**
The total loss is a weighted sum of four terms:
$$
L_{total} = L_{distance} + \lambda_1 L_{intensity}(r) + \lambda_2 L_{raydrop}(r) + \lambda_3 L_{reg}
$$ [S1]
Where:
*   $L_{distance}(r) = \sum_{r \in R} \| \hat{D}(r) - D(r) \|_1$ [S1]
*   $L_{intensity}(r) = \sum_{r \in R} \| I(r) - I_{gt}(r) \|_2^2$ (Note: Source text contains typo $I(r) - I(r)$, corrected to ground truth $I_{gt}$ based on context) [S1]
*   $L_{raydrop}(r) = \sum_{r \in R} \| \hat{P}(r) - P_{gt}(r) \|_2^2$ [S1]
*   $L_{reg}$ is the structural regularization loss [S1].

**Structural Regularization**
Standard geometry regularization (e.g., smoothness or TV loss) is ineffective in large-scale scenes where neighboring point differences are significant, and standard gradient loss is dominated by rich-texture areas [S1]. LiDAR-NeRF proposes restricting gradient loss to low-texture areas (e.g., ground) to guide NeRF geometry [S1].
$$
L_{reg} = \| \hat{G}_M(R) - G_M(R) \|_1
$$
where $R$ is the set of training rays of local patches, and $G_M(\cdot)$ denotes the gradient operation with a low-texture areas mask [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_along_ray(origin, direction, num_samples, near=0.0, far=100.0):
    """Uniformly samples points along a ray."""
    return [near + (far - near) * i / (num_samples - 1) for i in range(num_samples)]

def hash_encode(points, grid_size):
    """Maps 3D coordinates to feature vectors via multi-resolution hash lookup."""
    # Standard hash grid implementation detail: returns a fixed-length feature vector
    return [0.0] * 16

def compute_gradient(field, mask):
    """Computes spatial gradient of a field, restricted to a mask."""
    # Finite difference approximation
    grad = [0.0] * len(field)
    for i in range(1, len(field) - 1):
        grad[i] = abs(field[i+1] - field[i-1]) * mask[i]
    return grad

def query_radiance_field(points, coarse_mlp, fine_mlp, hash_encoding):
    """Queries the network for density, distance, intensity, and ray-drop probability."""
    features = hash_encode(points, hash_encoding)
    # First MLP outputs density and expected distance
    sigma = coarse_mlp(features)[0]
    d = coarse_mlp(features)[1]
    # Second MLP outputs intensity and ray-drop probability
    out = fine_mlp(features)
    intensity = out[0]
    ray_drop = out[1]
    return sigma, d, intensity, ray_drop

def lidar_nerf_render(ray_origin, ray_direction, coarse_mlp, fine_mlp,
                      hash_encoding, num_coarse, num_fine,
                      low_texture_mask, gt_distance, gt_intensity, gt_raydrop,
                      lambda1, lambda2, lambda3):
    """Renders a novel LiDAR view and computes loss for a single ray."""
    # 1. Sample points along the ray
    t_coarse = sample_along_ray(ray_origin, ray_direction, num_coarse)
    t_fine = sample_along_ray(ray_origin, ray_direction, num_fine)
    t_all = t_coarse + t_fine

    # 2. Query Radiance Field
    points = [ray_origin + t * ray_direction for t in t_all]
    sigma, d, intensity, ray_drop = query_radiance_field(points, coarse_mlp, fine_mlp, hash_encoding)

    # 3. Volume Rendering
    deltas = [t_all[i+1] - t_all[i] for i in range(len(t_all)-1)] + [0.0]
    alpha = [1.0 - math.exp(-sigma[i] * deltas[i]) for i in range(len(sigma))]
    # Accumulated transmittance T_i = exp(-sum_{j=1}^{i-1} sigma_j * delta_j)
    transmittance = [1.0]
    for i in range(1, len(alpha)):
        transmittance.append(transmittance[-1] * (1.0 - alpha[i-1] + 1e-10))

    weights = [alpha[i] * transmittance[i] for i in range(len(alpha))]
    rendered_distance = sum(w * t for w, t in zip(weights, t_all))
    rendered_intensity = sum(w * v for w, v in zip(weights, intensity))
    rendered_raydrop = sum(w * v for w, v in zip(weights, ray_drop))

    # 4. Loss Calculation
    loss_distance = abs(rendered_distance - gt_distance)
    loss_intensity = (rendered_intensity - gt_intensity) ** 2
    loss_raydrop = (rendered_raydrop - gt_raydrop) ** 2

    # Structural Regularization
    grad_rendered = compute_gradient([rendered_distance], low_texture_mask)
    grad_gt = compute_gradient([gt_distance], low_texture_mask)
    loss_reg = abs(grad_rendered[0] - grad_gt[0])

    total_loss = loss_distance + lambda1 * loss_intensity + lambda2 * loss_raydrop + lambda3 * loss_reg
    return rendered_distance, rendered_intensity, rendered_raydrop, total_loss
```

**Parameters and Typical Values**
*   **Optimizer:** Adam [S1].
*   **LiDAR-NeRF (w iNGP):**
    *   Learning rate: $1 \times 10^{-2}$ [S1].
    *   Coarse samples per ray: 768 [S1].
    *   Fine samples per ray: 64 [S1].
    *   Hash encoding finest resolution: 32768 [S1].
    *   Structural regularization: Patch-wise training with patch size $2 \times 8$ and mask gradients threshold $0.1$ [S1].
    *   Total steps: 30,000 [S1].
    *   Loss weights: $\lambda_1 = 1, \lambda_2 = 1, \lambda_3 = 100$ [S1].
    *   Training rays: Only rays within the 3D box of each object are trained for the NeRF-MVL dataset [S1].
*   **LiDAR-NeRF (w NeRF):**
    *   Learning rate: $5 \times 10^{-4}$ [S1].
    *   Coarse samples: 64 [S1].
    *   Fine samples: 128 [S1].
    *   Positional encoding highest frequency: $2^{15}$ [S1].
    *   Total iterations: 400,000 [S1].
    *   Batch size: 2048 [S1].
    *   Loss weights: $\lambda_1 = 1, \lambda_2 = 1$ [S1].

**Edge Cases and Pitfalls**
*   **Low-Texture Regions:** Standard NeRFs concentrate on individual pixels and neglect local information, leading to poor geometry in low-texture areas (e.g., ground) [S1]. Structural regularization is required to mitigate this [S1].
*   **Large-Scale Scenes:** Standard smoothness-loss and TV-loss are ineffective because differences between neighboring points are significant [S1].
*   **Rich-Texture Domination:** Standard gradient loss is dominated by rich-texture areas where NeRF excels, making it insufficient for guiding geometry in low-texture regions [S1].
*   **Explicit Reconstruction Neglect:** Unlike explicit 3D reconstruction methods, LiDAR-NeRF accounts for beam penetration through glass and loss due to surface material/normal direction, which explicit methods often neglect [S1].

## Subtopics

### [LidaRF Network Architecture](12866-lidarf-network-architecture.md)
A specialized neural network design for LiDAR-based NeRF that jointly learns geometry and 3D point attributes without explicit 3D reconstruction. It distinguishes itself by integrating a 3D sparse UNet for LiDAR geometry encoding with a multi-resolution hash grid for density prediction, enabling efficient processing of sparse LiDAR point clouds. Choose this when efficient processing of sparse point clouds is required.

### [LiDAR4D](18653-lidar4d.md)
A differentiable volume rendering method for novel space-time view LiDAR synthesis that jointly learns 3D geometry, intensity, and ray-drop probabilities in dynamic scenes. It distinguishes itself by combining a U-Net-based global pattern preservation module with data-driven detail prediction to achieve realistic ray-drop modeling. Choose this for dynamic scenes requiring realistic ray-drop modeling.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** The method outperforms explicit 3D reconstruction and ray-tracing baselines (LiDARsim, PCGen) in producing realistic LiDAR patterns and highly detailed structure and geometry [S1].
*   **Strengths:** End-to-end differentiable optimization; avoids explicit 3D reconstruction and game engine usage; models LiDAR-specific attributes (distance, intensity, ray-drop); structural regularization improves geometry in low-texture regions [S1].
*   **Limitations:** Standard geometry regularization techniques are ineffective in large-scale scenes; standard gradient loss is dominated by rich-texture areas [S1].
*   **When to Use:** Novel LiDAR view synthesis where realistic LiDAR patterns (including ray-drop and intensity) are required, and explicit 3D reconstruction is undesirable or inaccurate [S1].
*   **When Not to Use:** When standard photometric color rendering is the primary goal (standard NeRF is more appropriate); when the scene is small-scale and low-texture issues are not present (structural regularization may be unnecessary overhead) [S1].

## Background
LiDAR-NeRF was introduced by Tang Tao, Longfei Gao, Guangrun Wang, Yixing Lao, Peng Chen, Hengshuang Zhao, Dayang Hao, Xiaodan Liang, Mathieu Salzmann, and Kaicheng Yu in the paper "LiDAR-NeRF: Novel LiDAR View Synthesis via Neural Radiance Fields" (arXiv:2304.10406v2, July 14, 2023) [S1]. The work addresses the limitations of traditional LiDAR simulators that rely on explicit 3D reconstruction and game engines, which fail to produce accurate and realistic LiDAR patterns because they ignore important attributes of LiDAR points such as beam penetration and loss [S1]. The authors also introduced the NeRF-MVL dataset for object-level synthesis of common traffic objects [S1].

## Sources
[S1] LiDAR-NeRF: Novel LiDAR View Synthesis via Neural Radiance Fields, https://arxiv.org/abs/2304.10406v2, fetched 2026-10-26

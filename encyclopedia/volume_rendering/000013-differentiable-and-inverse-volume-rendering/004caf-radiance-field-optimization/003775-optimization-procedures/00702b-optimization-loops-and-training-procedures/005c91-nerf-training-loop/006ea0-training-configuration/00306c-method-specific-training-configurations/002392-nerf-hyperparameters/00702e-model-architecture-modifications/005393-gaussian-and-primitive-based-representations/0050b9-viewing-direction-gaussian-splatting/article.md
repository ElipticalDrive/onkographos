# Viewing Direction Gaussian Splatting
## Overview
Viewing Direction Gaussian Splatting (VDGS) is a hybrid rendering method that combines the geometric efficiency of 3D Gaussian Splatting with the view-dependent appearance modeling of Neural Radiance Fields (NeRF) [S1]. While standard Gaussian Splatting uses static attributes for color and opacity, VDGS employs a neural network to modulate opacity (and optionally color) based on the viewing direction, thereby resolving view-dependent artifacts such as incorrect glass reflections and transparency issues without significantly increasing training time [S1]. It builds on [Gaussian and Primitive-Based Representations](15011-gaussian-and-primitive-based-representations.md) by introducing a NeRF-based update mechanism to the Gaussian primitives [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of camera poses and corresponding 2D images; initial 3D points from Structure from Motion (SfM) or random initialization [S1].
*   **Outputs:** A rendered image $C(p)$ for a given camera position and viewing direction $d$ [S1].

**Data Structures**
The scene is represented by a set of $N$ 3D Gaussians [S1]. Each Gaussian $i$ is defined by:
1.  **Mean ($m_i$):** 3D position vector [S1].
2.  **Covariance ($\Sigma_i$):** $3 \times 3$ matrix defining shape and orientation [S1].
3.  **Base Color ($c_i$):** RGB vector [S1].
4.  **Base Opacity ($\sigma_i$):** Scalar transparency value [S1].
5.  **Hash Grid:** A 3D structured hash grid used to encode the Gaussian mean $m_i$ for the neural network [S1].
    *   **Levels:** 12 levels of 3D embedding, ranging from resolution 16 to 512 [S1].
    *   **Hash Table Size:** $2^{14}$ (16,384) [S1].
    *   **Feature Dimension:** 2 [S1].
    *   **Activation:** LeakyReLU [S1].

**Neural Network ($F_{VDGS}$)**
A 2-layer Multi-Layer Perceptron (MLP) with LeakyReLU activation [S1].
*   **Input:** Hash-encoded Gaussian mean $m_i$ and viewing direction $d$ [S1].
*   **Output:** Density update $\Delta \sigma(d)$ [S1].
*   **Parameters:** $\Theta$ (MLP weights) [S1].

**Formulas**
The vanilla NeRF model is defined as $F_{NeRF}(x, d; \Theta) = (c, \sigma)$ [S1]. In VDGS, the neural network outputs only the density update:
$$ F_{VDGS}(m, d; \Theta) = \Delta \sigma(d) $$
where $m$ is the Gaussian mean and $d$ is the viewing direction [S1].

The effective opacity $\alpha_i$ for a Gaussian sample $i$ is calculated as:
$$ \alpha_i = 1 - \exp(\sigma_i \cdot \Delta \sigma_i(d) \cdot \delta_i) $$
where:
*   $\sigma_i$ is the base opacity of the Gaussian [S1].
*   $\Delta \sigma_i(d) = F_{VDGS}(m_i, d; \Theta)$ is the NeRF-based density update dependent on viewing direction [S1].
*   $\delta_i$ is the distance between adjacent samples along the ray [S1].

The pixel color $C(p)$ is computed by blending $N$ ordered overlapping Gaussian samples using alpha compositing:
$$ C = \sum_{i \in \mathcal{N}} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
where $\mathcal{N}$ is the set of Gaussians intersecting the pixel [S1].

**Optimization Procedure**
1.  **Initialization:** Initialize the model with Structure from Motion (SfM) points (from COLMAP or random) to establish initial 3D Gaussian conditions [S1].
2.  **Encoding:** Encode the mean position $m_i$ of each Gaussian using the 3D structured hash grid [S1].
3.  **Network Input:** Feed the hashed Gaussian mean and the viewing direction $d$ into the MLP to compute the density update $\Delta \sigma(d)$ [S1].
4.  **Rasterization:** Use a differential Gaussian rasterization pipeline to render the image [S1].
5.  **Loss Calculation:** Compare the rendered image against the ground truth reference image [S1].
6.  **Joint Optimization:** Optimize all parameters simultaneously: Gaussian position (mean $m_i$), covariance matrix ($\Sigma_i$), color ($c_i$), base opacity ($\sigma_i$), and MLP parameters ($\Theta$) [S1].
7.  **Pruning and Densification:** Every 100 iterations, eliminate Gaussians with opacity below a specific limit [S1]. Generate new Gaussians in unoccupied areas of 3D space to fill vacant regions [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hash_encode(mean, levels=12, table_size=16384, feature_dim=2):
    # Maps 3D mean to feature vector using structured hash grid
    return [0.0] * feature_dim

def mlp_predict(hashed_mean, direction, weights):
    # 2-layer MLP with LeakyReLU activation
    h = [max(0.01 * x, x) for x in hashed_mean]
    return sum(h[k] * weights[k] for k in range(len(h)))

def get_ray_direction(camera, pixel):
    # Standard camera projection math
    return [0.0, 0.0, 1.0]

def get_intersecting_gaussians(camera, pixel, gaussians):
    # Returns Gaussians intersecting the pixel ray, sorted by depth
    return sorted(gaussians, key=lambda g: g.depth)

def densify_unoccupied(gaussians):
    # Generates new Gaussians in unoccupied 3D space
    return []

def prune_low_opacity(gaussians, threshold=0.005):
    # Removes Gaussians with opacity below threshold
    return [g for g in gaussians if g.opacity > threshold]

def train_step(camera, target_image, gaussians, mlp_weights, optimizer):
    rendered_image = [[0.0, 0.0, 0.0] for _ in range(camera.resolution[0])]
    for y in range(camera.resolution[0]):
        for x in range(camera.resolution[1]):
            ray_dir = get_ray_direction(camera, (x, y))
            sorted_gs = get_intersecting_gaussians(camera, (x, y), gaussians)
            acc_alpha = 0.0
            color = [0.0, 0.0, 0.0]
            for g in sorted_gs:
                hashed = hash_encode(g.mean)
                delta_sigma = mlp_predict(hashed, ray_dir, mlp_weights)
                alpha = 1.0 - math.exp(g.opacity * delta_sigma * g.step_size)
                weight = alpha * (1.0 - acc_alpha)
                color = [color[k] + g.color[k] * weight for k in range(3)]
                acc_alpha += weight
                if acc_alpha > 0.99:
                    break
            rendered_image[y][x] = color
    loss = sum((rendered_image[y][x][k] - target_image[y][x][k])**2 
               for y in range(camera.resolution[0]) 
               for x in range(camera.resolution[1]) 
               for k in range(3))
    optimizer.step(loss, gaussians, mlp_weights)
    if optimizer.iteration % 100 == 0:
        gaussians = prune_low_opacity(gaussians)
        gaussians += densify_unoccupied(gaussians)
    return loss
```

**Parameters and Typical Values**
*   **Hash Grid Levels:** 12 [S1].
*   **Hash Table Size:** $2^{14}$ [S1].
*   **Feature Dimension:** 2 [S1].
*   **MLP Layers:** 2 [S1].
*   **Activation:** LeakyReLU [S1].
*   **Pruning Interval:** Every 100 iterations [S1].

**Edge Cases and Pitfalls**
*   **Joint Color and Opacity Update:** Updating both color and opacity simultaneously yields slightly worse results than updating only one [S1]. This is attributed to the dependency of opacity on color, making joint training ineffective [S1].
*   **Opacity vs. Color Update:** Changing only opacity provides the most consistently high-quality results across real scenes [S1]. Changes to opacity indirectly change color by exposing other Gaussians [S1].
*   **Dataset Specifics:** "VDGS Opacity Multiply" (updating only opacity) yields the best scores on real scenes [S1]. "VDGS Color Multiply" yields the best scores on the NeRF Synthetic dataset [S1].

## Subtopics

### [Differentiable Primitive Assembly](13657-differentiable-primitive-assembly.md)
Implements the rasterization step that renders overlapping primitives with alpha compositing. Choose it when high-performance differentiable rendering of dense primitives is required.

### [Point-NeRF Representation](15538-point-nerf-representation.md)
Represents scenes as point clouds with neural attributes instead of Gaussians. Choose it when memory efficiency for sparse geometry is prioritized over the smooth shading of Gaussian covariance.

### [Frequency-Modulated Point Cloud Rendering](15903-frequency-modulated-point-cloud-rendering.md)
Applies frequency modulation to point cloud attributes for view-dependent effects. Choose it when avoiding hash-grid lookups and MLP queries is necessary for extreme inference speed.

## Operating characteristics
**Time and Memory Complexity**
*   **Training Time:** VDGS training time is comparable to standard Gaussian Splatting (GS), avoiding the notable increase in training time typically associated with NeRF-based methods [S1].
    *   Mip-NeRF360: 46m 11s [S1].
    *   Tanks & Temples: 29m 45s [S1].
    *   Deep Blending: 41m 29s [S1].
*   **Inference Speed:** High inference FPS due to the Gaussian rasterization pipeline [S1].
    *   Mip-NeRF360: 41.35 FPS [S1].
    *   Tanks & Temples: 38.53 FPS [S1].
    *   Deep Blending: 44.72 FPS [S1].
*   **Hardware:** Implemented and tested on NVIDIA RTX 3090 GPU using PyTorch and TinyCUDA frameworks [S1].

**Measured Performance**
*   **Mip-NeRF360:** SSIM 0.813, PSNR 27.64, LPIPS 0.220 [S1].
*   **Tanks and Temples:** SSIM 0.851, PSNR 24.02, LPIPS 0.176 [S1].
*   **Deep Blending:** SSIM 0.906, PSNR 29.54, LPIPS 0.243 [S1].
*   **Shiny Blender:** Avg PSNR 30.62 [S1].

**Strengths and Limitations**
*   **Strengths:** Better models shadows, light reflections, and transparency of 3D objects without additional texture/light components [S1]. Eliminates view-dependent artifacts and regulates background more precisely than standard GS [S1]. Inherits fast training and inference from GS while adapting to viewing direction from NeRF [S1].
*   **Limitations:** Requires joint optimization of MLP and Gaussian parameters, which can be complex [S1]. Joint color and opacity updates are less effective than single updates [S1].

**When to Use**
*   Use VDGS when rendering scenes with significant view-dependent effects like glass, shiny surfaces, or transparency where standard Gaussian Splatting fails [S1].
*   Use VDGS Opacity Multiply for real-world scenes [S1].
*   Use VDGS Color Multiply for synthetic NeRF datasets [S1].

## Background
Viewing Direction Gaussian Splatting was proposed by researchers from the Faculty of Mathematics and Computer Science, Jagiellonian University, and the Department of Engineering, University of Cambridge [S1]. The method was presented in the paper "Gaussian Splatting with NeRF-based Color and Opacity" [S1]. It addresses the limitations of both NeRF (slow training/inference, difficulty in precise geometry location) and Gaussian Splatting (hard to condition, requires many components, static appearance) by creating a hybrid model [S1]. The implementation relies on the original GS repository, PyTorch, and TinyCUDA [S1].

## Sources
[S1] Gaussian Splatting with NeRF-based Color and Opacity, https://doi.org/10.48550/arxiv.2312.13729, fetched 2026-10-29

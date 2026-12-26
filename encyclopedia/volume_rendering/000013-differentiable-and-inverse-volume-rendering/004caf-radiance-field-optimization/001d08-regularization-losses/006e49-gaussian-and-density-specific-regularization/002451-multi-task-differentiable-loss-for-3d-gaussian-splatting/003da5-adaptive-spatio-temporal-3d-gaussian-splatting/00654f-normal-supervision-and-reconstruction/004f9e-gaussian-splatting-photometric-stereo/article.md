# Gaussian Splatting Photometric Stereo

Also called: GS-PS

## Overview
Gaussian Splatting Photometric Stereo (GS-PS) is a calibrated photometric stereo method that represents the scene exclusively using 3D Gaussians to estimate surface normals and albedo [S1][S2, unofficial]. It solves the inverse problem of recovering geometry from multi-light images by optimizing Gaussian parameters to minimize a combined photometric and normal regularization loss [S2, unofficial]. Unlike deep learning-based photometric stereo methods, GS-PS optimizes an explicit physical image formation model, making it more explainable [S1][S2, unofficial]. It differs from standard 3D Gaussian Splatting by incorporating normal alignment constraints derived from depth gradients to ensure the Gaussians align with the true object surface [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ calibrated images of a static scene under different known light directions [S1][S2, unofficial]. The images are typically pre-processed using a composite image $c(x, y) = \max\{I_1(x, y), I_2(x, y), \dots, I_n(x, y)\}$ to handle potential saturation or multi-exposure issues [S2, unofficial].
*   **Outputs:** Optimized 3D Gaussian parameters (position $\mu_i$, covariance $\Sigma_i$, color $c_i$, opacity $\alpha_i$) and an estimated normal map [S1][S2, unofficial].

**Data Structures:**
Each Gaussian $i$ stores:
*   Mean position $\mu_i \in \mathbb{R}^3$ [S1][S2, unofficial].
*   Covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$ (or its rotation/scale decomposition) [S1][S2, unofficial].
*   Color $c_i$ [S1][S2, unofficial].
*   Opacity $\alpha_i \in [0, 1]$ [S1][S2, unofficial].
*   *Note:* Standard GS-PS assumes Lambertian materials for the core photometric stereo formulation and does not explicitly store a normal vector $\mathbf{n}_i$ in the base parameters; normals are derived implicitly from the depth map gradient or rendered via splatting if extended [S1][S2, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Initialize a set of 3D Gaussians to represent the scene [G].
2.  **Rendering:**
    *   **Depth Map:** Render a depth map $\hat{D}$ from the current Gaussian set [G].
    *   **Normal Map (Target):** Compute the target normal map $\mathbf{n}_{target}$ by calculating the gradient of the depth map $\hat{D}$ [S1][S2, unofficial].
    *   **Normal Map (Rendered):** Render the normal map $\hat{\mathbf{n}}$ using alpha compositing. The standard alpha compositing for normals is:
        $$ \hat{\mathbf{n}}_{uv} = \frac{\sum_{i \in M} \mathbf{n}_i \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j)}{\sum_{i \in M} \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j)} $$
        where $M$ is the set of Gaussians contributing to pixel $(u,v)$ [G].
    *   **RGB Image:** Render the RGB image $\hat{I}$ using a lighting model that evaluates surface alignment with light directions to compute self-occlusion, since the standard Gaussian Splatting model does not account for lighting [S2, unofficial].
3.  **Loss Calculation:**
    *   **Photometric Loss ($L_c$):** Calculate the L1 loss between the rendered image $\hat{I}$ and the input image $I$ [S1][S2, unofficial].
        $$ L_c = \| \hat{I} - I \|_1 $$
    *   **Normal Regularization Loss ($L_n$):** Calculate the difference between the splatted normal map $\hat{\mathbf{n}}$ and the target normal map $\mathbf{n}_{target}$ derived from the depth gradient [S1][S2, unofficial]. The loss typically combines L1 distance and cosine distance:
        $$ L_n = \| \hat{\mathbf{n}} - \mathbf{n}_{target} \|_1 + (1 - \hat{\mathbf{n}} \cdot \mathbf{n}_{target}) $$
        [S2, unofficial][S3, unofficial].
    *   **Total Loss:**
        $$ L = L_c + \lambda L_n $$
        where $\lambda$ is the weighting factor for the normal regularization term [S1][S2, unofficial].
4.  **Optimization:**
    *   Update Gaussian parameters ($\mu_i, \Sigma_i, c_i, \alpha_i$) using gradient descent to minimize $L$ [S1][S2, unofficial]. The exclusive use of Gaussians allows for efficient gradient calculation [S1].
5.  **Adaptive Density Control:**
    *   **Pruning:** Remove Gaussians that are too large or have opacity below a threshold [S1][S2, unofficial].
    *   **Splitting/Cloning:** Clone or split Gaussians in regions requiring more detail, following the standard 3D Gaussian Splatting densification procedure [S1][S2, unofficial].

**Parameters:**
*   $\lambda$: Weighting factor for the normal regularization term. Typical values are not explicitly given in the sources, but it balances photometric accuracy and geometric consistency [S1].

**Edge Cases and Pitfalls:**
*   **Cast Shadows:** The current model does not account for cast shadows, leading to high angular estimation errors in regions where cast shadows are present on many input images [S1][S2, unofficial]. Errors are concentrated in these shadowed regions [S1][S2, unofficial].
*   **Lambertian Assumption:** The method assumes Lambertian materials. Specularities may violate the photometric stereo model [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Gaussian:
    def __init__(self, position, covariance, color, opacity, normal=None, projected_area=0.0):
        self.position = position  # [x, y, z]
        self.covariance = covariance  # 3x3 matrix
        self.color = color  # [r, g, b]
        self.opacity = opacity
        self.normal = normal if normal is not None else [0.0, 0.0, 1.0]
        self.projected_area = projected_area
        self.gradient_magnitude = 0.0

def optimize_gs_ps(images, light_directions, initial_gaussians, lambda_weight, max_steps, learning_rate=0.01, opacity_threshold=0.005, max_covariance_trace=0.01, detail_threshold=0.001):
    gaussians = list(initial_gaussians)
    height, width = len(images), len(images[0])
    for step in range(max_steps):
        # 1. Rendering
        depth_map = render_depth(gaussians, height, width)
        target_normals = compute_gradient_normals(depth_map)
        rendered_normals = render_normals_alpha_composite(gaussians, height, width)
        rendered_rgb = render_rgb_with_lighting(gaussians, light_directions, height, width)

        # 2. Loss Calculation
        photometric_loss = mean_l1(rendered_rgb, images)
        normal_loss = mean_l1(rendered_normals, target_normals) + mean_cosine(rendered_normals, target_normals)
        total_loss = photometric_loss + lambda_weight * normal_loss

        # 3. Optimization
        gradients = compute_gradients(total_loss, gaussians)
        update_parameters(gaussians, gradients, learning_rate)

        # 4. Adaptive Density Control
        gaussians = prune_large_low_opacity(gaussians, opacity_threshold, max_covariance_trace)
        gaussians = split_clone_for_detail(gaussians, detail_threshold)
    return gaussians

def render_depth(gaussians, height, width):
    depth_map = [[0.0] * width for _ in range(height)]
    for u in range(height):
        for v in range(width):
            M = get_contributing_gaussians(gaussians, u, v)
            numerator = 0.0
            denominator = 0.0
            for i, g in enumerate(M):
                transmittance = 1.0
                for j in range(i):
                    transmittance *= (1.0 - M[j].opacity)
                numerator += g.position[2] * g.opacity * transmittance
                denominator += g.opacity * transmittance
            depth_map[u][v] = numerator / max(denominator, 1e-6)
    return depth_map

def compute_gradient_normals(depth_map):
    h, w = len(depth_map), len(depth_map[0])
    nx = [[0.0] * w for _ in range(h)]
    ny = [[0.0] * w for _ in range(h)]
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            nx[i][j] = depth_map[i+1][j] - depth_map[i-1][j]
            ny[i][j] = depth_map[i][j+1] - depth_map[i][j-1]
    nz = [[1.0] * w for _ in range(h)]
    normals = [[[nx[i][j], ny[i][j], nz[i][j]] for j in range(w)] for i in range(h)]
    for i in range(h):
        for j in range(w):
            normals[i][j] = normalize(normals[i][j])
    return normals

def render_normals_alpha_composite(gaussians, height, width):
    normal_map = [[[0.0, 0.0, 0.0] for _ in range(width)] for _ in range(height)]
    for u in range(height):
        for v in range(width):
            M = get_contributing_gaussians(gaussians, u, v)
            numerator = [0.0, 0.0, 0.0]
            denominator = 0.0
            for i, g in enumerate(M):
                transmittance = 1.0
                for j in range(i):
                    transmittance *= (1.0 - M[j].opacity)
                numerator[0] += g.normal[0] * g.opacity * transmittance
                numerator[1] += g.normal[1] * g.opacity * transmittance
                numerator[2] += g.normal[2] * g.opacity * transmittance
                denominator += g.opacity * transmittance
            if denominator > 0:
                normal_map[u][v] = normalize([numerator[0]/denominator, numerator[1]/denominator, numerator[2]/denominator])
    return normal_map

def render_rgb_with_lighting(gaussians, light_directions, height, width):
    rgb_map = [[[0.0, 0.0, 0.0] for _ in range(width)] for _ in range(height)]
    for u in range(height):
        for v in range(width):
            M = get_contributing_gaussians(gaussians, u, v)
            # Standard GS does not account for lighting, so a lighting model is applied
            # to analyze surface alignment with light directions for self-occlusion [S2, unofficial]
            shading = compute_shading(M, light_directions)
            if M:
                rgb_map[u][v] = [shading * c for c in M[0].color]
    return rgb_map

def compute_shading(M, light_directions):
    # Simple Lambertian shading with self-occlusion check [S2, unofficial]
    if not M: return 0.0
    normal = M[0].normal
    max_dot = 0.0
    for L in light_directions:
        dot = sum(n * l for n, l in zip(normal, L))
        if dot > max_dot:
            max_dot = dot
    return max(0.0, max_dot)

def mean_l1(a, b):
    return sum(abs(a[i][j][k] - b[i][j][k]) for i in range(len(a)) for j in range(len(a[0])) for k in range(3)) / (len(a) * len(a[0]) * 3)

def mean_cosine(a, b):
    cos_sim = sum(dot(a[i][j], b[i][j]) for i in range(len(a)) for j in range(len(a[0]))) / (len(a) * len(a[0]))
    return 1.0 - cos_sim

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def normalize(v):
    mag = math.sqrt(sum(x**2 for x in v))
    return [x / max(mag, 1e-6) for x in v]

def get_contributing_gaussians(gaussians, u, v):
    # Return Gaussians projected to pixel (u,v), sorted by depth [G]
    projected = [g for g in gaussians if g.projected_area > 0]
    return sorted(projected, key=lambda g: g.position[2])

def compute_gradients(loss, gaussians):
    # Standard automatic differentiation or manual gradient computation [G]
    # Implementation details depend on the specific autograd framework used [G]
    return [Gaussian([0.0, 0.0, 0.0], [[0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0]], [0.0,0.0,0.0], 0.0) for _ in gaussians]

def update_parameters(gaussians, gradients, lr):
    for g, grad in zip(gaussians, gradients):
        g.position = [p - lr * gp for p, gp in zip(g.position, grad.position)]
        g.opacity = max(0.0, min(1.0, g.opacity - lr * grad.opacity))

def prune_large_low_opacity(gaussians, opacity_threshold, max_covariance_trace):
    return [g for g in gaussians if g.opacity > opacity_threshold and sum(g.covariance[i][i] for i in range(3)) < max_covariance_trace]

def split_clone_for_detail(gaussians, detail_threshold):
    new_gaussians = list(gaussians)
    for g in gaussians:
        if g.gradient_magnitude > detail_threshold:
            new_gaussians.append(Gaussian(g.position, g.covariance, g.color, g.opacity, g.normal, g.projected_area))
            new_gaussians.append(Gaussian(g.position, [[c/2 for c in row] for row in g.covariance], g.color, g.opacity, g.normal, g.projected_area))
    return new_gaussians
```

## Subtopics

### Optimization with Stochastic Solids
A variant that optimizes scenes using photometric loss, normal consistency loss, and multi-view regularization [S3, unofficial]. It retains the standard Gaussian Splatting approximation for RGB and normals but computes depth using a stochastic solid method (Eq. 10 in [S3, unofficial]) to provide denser supervision for optimization [S3, unofficial]. This setting significantly improves shape reconstruction accuracy [S3, unofficial]. Experiments are evaluated using half-resolution images [S3, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   The method leverages the efficient rendering engine of Gaussian Splatting, allowing for efficient gradient calculation [S1].
*   Fully volumetric rendering for all modalities (RGB, normals, depth) is computationally expensive [S3, unofficial]. The variant using stochastic solids for depth reduces this cost by using standard splatting for RGB and normals [S3, unofficial].
*   Optimization time is significantly faster than implicit NeRF methods (e.g., >12h for NeRF on DTU dataset vs. much less for GS-PS variants) [S3, unofficial].

**Measured Performance:**
*   On the DiliGenT dataset (Bear, Cat, Pot1 objects with Lambertian materials), GS-PS achieved mean angular errors of:
    *   Cat: 8.13°
    *   Bear: 10.11°
    *   Pot1: 4.12°
    [S2, unofficial].
*   Comparison with other methods on DiliGenT:
    *   Baseline [12] (Woodham): Cat 8.41°, Bear 8.39°, Pot1 8.89° [S2, unofficial].
    *   DANINet [7]: Cat 4.73°, Bear 4.11°, Pot1 6.41° [S2, unofficial].
    *   Uni MS-PS [2]: Cat 3.45°, Bear 3.14°, Pot1 4.12° [S2, unofficial].
*   On the DTU dataset, the variant with stochastic solids achieves accuracy comparable to GeoSVR, with the best results among explicit Gaussian Splatting-based approaches [S3, unofficial].

**Strengths and Limitations:**
*   **Strengths:** More explainable than deep neural network methods because it optimizes an explicit physical image formation model [S1][S2, unofficial]. More explainable than inverse rendering methods using small networks because the optimized parameters (Gaussians) have a geometric interpretation [S1][S2, unofficial]. Efficient gradient calculation due to exclusive use of Gaussians [S1].
*   **Limitations:** Does not account for cast shadows, leading to errors in shadowed regions [S1][S2, unofficial]. Assumes Lambertian materials [S1].

**When to Use:**
*   Use when an explicit, geometrically interpretable representation is required [S1][S2, unofficial].
*   Use when computational efficiency is important compared to volumetric methods [S3, unofficial].
*   The method produces high angular errors in regions with prevalent cast shadows, so it should be applied to scenes where shadows are minimal or can be masked [S1][S2, unofficial].

## Background
The method builds on the baseline photometric stereo method by Woodham [12] (1980) and the 3D Gaussian Splatting base method by Kerbl et al. [5] (2023) [S1]. It was introduced to leverage the efficiency and explicit representation of Gaussian Splatting for calibrated photometric stereo [S1]. The approach was tested on synthetic images generated with Blender and real-world datasets like DiliGenT [S1][S2, unofficial]. Future work includes handling specular materials and detecting/taking into account cast shadows [S1].

## Sources
[S1] Photometric Stereo Using Gaussian Splatting And Inverse Rendering, https://hal.science/hal-05553367v1, fetched 2026-10-26
[S2] Stéréophotométrie par Gaussian Splatting et rendu inverse, https://hal.science/hal-05151330v1, fetched 2026-10-26 (unofficial)
[S3] Geometry-Grounded Gaussian Splatting, https://arxiv.org/abs/2601.17835v2, fetched 2026-10-26 (unofficial)

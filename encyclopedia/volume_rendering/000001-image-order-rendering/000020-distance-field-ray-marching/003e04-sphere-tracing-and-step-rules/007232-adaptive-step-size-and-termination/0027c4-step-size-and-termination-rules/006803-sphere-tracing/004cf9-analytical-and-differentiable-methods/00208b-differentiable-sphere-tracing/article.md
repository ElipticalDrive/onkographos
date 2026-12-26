# Differentiable Sphere Tracing

Also called: Differentiable Sphere Tracing Renderer, DIST

## Overview
Differentiable Sphere Tracing is a rendering algorithm for implicit Signed Distance Functions (SDFs) represented by neural networks, enabling efficient forward and backward passes for inverse graphics optimization [S1]. It solves the problem of non-differentiable or computationally prohibitive ray marching through deep implicit functions by optimizing the rendering pipeline for GPU execution [S1]. It sets itself apart from naive sphere tracing by using a coarse-to-fine approach and aggressive ray marching strategies to save computation, and from mesh-based differentiable renderers by operating directly on continuous implicit representations without discretization [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** Camera parameters (intrinsic matrix $K$, extrinsic rotation $R$, translation $T$), a neural network $f_\theta$ representing the SDF $f: \mathbb{R}^3 \to \mathbb{R}$, and optional bounding volumes (axis-aligned box or sphere) [S1][S3, unofficial].
- **Outputs:** Rendered image (RGB), depth, surface normals, opacity, and gradients with respect to network parameters $\theta$ and camera pose [S1][S3, unofficial].

**Data Structures:**
- **Ray Positions:** Tensor of shape $(H, W, 3)$ storing the current 3D position of each ray [S3, unofficial].
- **Convergence Mask:** Boolean tensor indicating rays where `|SDF| < convergence_threshold` [S3, unofficial].
- **Foreground Mask:** Boolean tensor indicating if a ray is within the valid viewing volume [S3, unofficial].
- **SDF Values:** Tensor of shape $(H, W, 1)$ storing $f(p)$ at current positions [S3, unofficial].

**Parameters:**
- `num_iterations`: Maximum marching steps. Typical value: 2000 [S3, unofficial].
- `convergence_threshold`: Distance threshold for surface hit. Typical value: $10^{-3}$ [S3, unofficial] or $5 \times 10^{-5}$ [S2, unofficial].
- `bounding_radius`: Optional spherical bound radius [S3, unofficial].
- `march_step`: Number of steps per scale in coarse-to-fine rendering. Default: 50 [S2, unofficial].

**Algorithm Steps:**

1. **Initialization:**
   - Initialize iteration counter $n=0$.
   - Initialize accumulated distance $d^{(0)} = 0$ [S1].
   - Initialize current position $p^{(0)} = \mathbf{c}$ (camera center) for all pixels [S1].
   - Initialize `converged` mask to False and `foreground_masks` to True for all finite ray positions [S1][S3, unofficial].
   - If a bounding radius is provided, compute intersection with the sphere:
     $$ a = \mathbf{v} \cdot \mathbf{v}, \quad b = 2 \mathbf{v} \cdot \mathbf{p}, \quad c_{\text{quad}} = \mathbf{p} \cdot \mathbf{p} - r^2 $$
     $$ t = \frac{-b - \sqrt{b^2 - 4ac_{\text{quad}}}}{2a} $$
     Update positions if hit: `ray_positions = ray_positions + ray_directions * t` where valid [S3, unofficial].

2. **Ray Marching Loop:**
   - Loop for `num_iterations`:
     - **Query SDF:** Compute signed distances $\mathbf{b}^{(n)} = f_\theta(\mathbf{p}^{(n)})$ for all active rays [S1].
     - **Check Convergence:** Determine if rays have hit the surface:
       $$ \text{converged} = |\mathbf{b}^{(n)}| < \text{threshold} $$
       Update `foreground_masks` by intersecting with bounding volume constraints if applicable [S3, unofficial].
     - **Update Position:** For rays not yet converged and within foreground:
       $$ \mathbf{p}^{(n+1)} = \mathbf{p}^{(n)} + \mathbf{b}^{(n)} \mathbf{v} $$
       where $\mathbf{v}$ is the ray direction [S1][S3, unofficial].
     - **Termination:** Break if all rays are either out of foreground or converged [S3, unofficial].

3. **Gradient Computation (Backward Pass):**
   - The naive backward pass requires storing the entire computational graph for all SDF queries, which is prohibitive [S1]. Instead, an efficient gradient approximation is used:
     - Detach ray positions from the graph and enable gradients: $\mathbf{p} = \mathbf{p}.\text{detach}(); \mathbf{p}.\text{requires\_grad} = \text{True}$ [S3, unofficial].
     - Compute the gradient of the SDF with respect to position:
       $$ \nabla_\mathbf{p} f = \nabla_\mathbf{p} f_\theta(\mathbf{p}) $$
       using automatic differentiation [S3, unofficial].
     - Compute the dot product of the SDF gradient with the ray direction:
       $$ g_p = \nabla_\mathbf{p} f \cdot \mathbf{v} $$
     - Compute the dot product of the output gradient (from the loss) with the ray direction:
       $$ g_o = \nabla_\text{loss} \cdot \mathbf{v} $$
     - Compute the gradient with respect to the SDF output:
       $$ \nabla_f = -\frac{g_o}{g_p} $$
       Clamp $g_p$ to avoid division by zero (e.g., clamp to $\pm 10^{-6}$) [S3, unofficial].
     - Zero out gradients for unconverged points: $\nabla_f = \nabla_f \cdot \text{converged}$ [S3, unofficial].
     - Compute gradients with respect to network parameters $\theta$:
       $$ \nabla_\theta = \nabla_\theta f_\theta(\mathbf{p}) $$
       using the computed $\nabla_f$ as the upstream gradient [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(a):
    return math.sqrt(sum(x * x for x in a))

def differentiable_sphere_tracing(sdf_net, cam_pos, cam_rot, cam_inv_k, img_shape, num_iterations=2000, threshold=1e-3, bounding_radius=None):
    H, W = img_shape
    # 1. Generate rays
    rays = []
    ray_positions = []
    for y in range(H):
        for x in range(W):
            homo = [float(x), float(y), 1.0]
            cam_space = [sum(cam_inv_k[i][j] * homo[j] for j in range(3)) for i in range(3)]
            world_ray = [sum(cam_rot[i][j] * cam_space[j] for j in range(3)) for i in range(3)]
            n = norm(world_ray)
            if n > 1e-8:
                world_ray = [v / n for v in world_ray]
            rays.append(world_ray)
            ray_positions.append(list(cam_pos))

    converged = [False] * (H * W)
    foreground = [True] * (H * W)

    # Bounding sphere intersection
    if bounding_radius is not None:
        for i in range(H * W):
            r = rays[i]
            p = ray_positions[i]
            a = dot(r, r)
            b_val = 2 * dot(r, p)
            c_quad = dot(p, p) - bounding_radius ** 2
            disc = b_val ** 2 - 4 * a * c_quad
            if disc >= 0:
                t = (-b_val - math.sqrt(disc)) / (2 * a)
                ray_positions[i] = [p[j] + r[j] * t for j in range(3)]
                foreground[i] = True
            else:
                foreground[i] = False

    # 2. Marching Loop
    for i in range(num_iterations):
        sdf_vals = [sdf_net(p) for p in ray_positions]
        for idx in range(H * W):
            if not converged[idx] and foreground[idx]:
                if abs(sdf_vals[idx]) < threshold:
                    converged[idx] = True
                if bounding_radius is not None and norm(ray_positions[idx]) > bounding_radius:
                    foreground[idx] = False
                if not converged[idx] and foreground[idx]:
                    step = sdf_vals[idx]
                    ray_positions[idx] = [ray_positions[idx][j] + step * rays[idx][j] for j in range(3)]
        if all(not f or c for f, c in zip(foreground, converged)):
            break

    # 3. Backward Pass
    # Detach positions from computational graph and enable gradients
    grad_pos = []
    for p in ray_positions:
        # Compute gradient of SDF w.r.t position via autograd
        grad_pos.append([0.0, 0.0, 0.0]) # Placeholder for actual gradient computation

    # Upstream gradient from loss (provided by caller)
    grad_outputs = [1.0] * (H * W)

    grad_sdf_output = []
    for idx in range(H * W):
        g_o = grad_outputs[idx]
        g_p = dot(grad_pos[idx], rays[idx])
        if abs(g_p) < 1e-6:
            g_p = 1e-6 if g_p > 0 else -1e-6
        grad_sdf_output.append(-g_o / g_p)

    # Zero out for unconverged
    for idx in range(H * W):
        if not converged[idx]:
            grad_sdf_output[idx] = 0.0

    # Compute gradients w.r.t network parameters
    grad_parameters = [] # Placeholder for actual gradient computation

    return ray_positions, grad_parameters
```

## Subtopics

### [Instant-NSR-PL Forward Pass](2540-instant-nsr-pl-forward-pass.md)
Renders scenes by marching rays through a neural SDF and accumulating color, normals, depth, and opacity. It computes composite RGB images by querying the geometry network for SDF values and gradients, setting itself apart by focusing on full photometric rendering with normal-based edge detection.

### [Differentiable Silhouette Rendering](4322-differentiable-silhouette-rendering.md)
Renders binary silhouettes of 3D shapes represented by SDFs by computing a "soft" silhouette value based on the minimum absolute SDF encountered along a ray. It sets itself apart by focusing specifically on silhouette supervision rather than full photometric rendering.

### [SDF Direct Diffuse Integrator](4467-sdf-direct-diffuse-integrator.md)
Computes direct illumination for SDF scenes by incorporating a boundary integral term evaluated at grazing points. It sets itself apart by explicitly handling visibility discontinuities at object boundaries using a relaxed boundary formulation.

### [Single-View Depth Shape Completion](5426-single-view-depth-shape-completion.md)
Recovers 3D shape from a single depth image by optimizing a latent code. It sets itself apart by combining a Directional Distance Function (DDF) for ray intersection with an SDF for loss computation, avoiding standard sphere tracing iterations.

### [Multi-View Photometric Shape Prediction](5427-multi-view-photometric-shape-prediction.md)
Predicts 3D shape from multiple color images by minimizing cross-view photometric consistency loss. It sets itself apart by optimizing a latent code for a specific instance rather than training a network to predict vertex coordinates.

### [Camera Pose Optimization via Depth and Silhouette](5667-camera-pose-optimization-via-depth-and-silhouette.md)
Optimizes camera pose by minimizing gradients from 2D depth and binary silhouette observations. It sets itself apart by keeping the shape fixed and updating only the camera pose.

### [Reparameterization for Differentiable SDF Rendering](7868-reparameterization-for-differentiable-sdf-rendering.md)
Computes correct gradients w.r.t geometric scene parameters by reparameterizing the pixel integral to handle primary visibility discontinuities. It sets itself apart by eliminating the need for per-view masks and volumetric approximations.

### [Forward Rendering Pipeline with Closed-Form SG Integration](19274-forward-rendering-pipeline-with-closed-form-sg-integration.md)
Performs differentiable forward rendering of SDF scenes with Spherical Gaussian (SG) approximations for appearance. It sets itself apart by explicitly modeling the specular component via SGs for relighting [G].

## Operating characteristics
- **Time Complexity:** $O(N \cdot I \cdot C)$, where $N$ is the number of pixels, $I$ is the number of marching iterations, and $C$ is the cost of a neural network forward pass [S1]. The coarse-to-fine approach reduces computation at initial steps [S1].
- **Memory Complexity:** $O(N \cdot I)$ if storing the full computational graph for all steps, which is prohibitive [S1]. The optimized backward pass reduces memory consumption by using a gradient approximation that bypasses the full computational graph [S1].
- **Performance:** Efficient on commodity GPUs due to batched operations and gradient approximation [S1].
- **Strengths:** Fully differentiable, supports inverse graphics optimization, handles complex geometry via neural SDFs [S1].
- **Limitations:** Computationally expensive compared to rasterization; sensitive to initialization; requires careful tuning of marching steps and thresholds [S1].

## Background
Differentiable Sphere Tracing was introduced by Liu et al. in 2020 [S1]. It bridges the gap between inverse graphics methods and deep learning-based implicit signed distance functions [S1]. The method addresses the prohibitive computational and memory costs of naive sphere tracing with neural networks by optimizing both forward and backward passes [S1]. It has been used in various inverse graphics tasks, including 3D shape prediction from single and multi-view images [S1].

## Sources
[S1] DIST: Rendering Deep Implicit Signed Distance Function With Differentiable Sphere Tracing, https://doi.org/10.1109/cvpr42600.2020.00209, fetched 2026-10-26
[S2] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S3] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S4] YueJiang-nj/CVPR2020-SDFDiff, https://github.com/YueJiang-nj/CVPR2020-SDFDiff, fetched 2026-10-27 (unofficial)

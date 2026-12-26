# NeRF Pose and Appearance Optimization

Also called: UP-NeRF, Unconstrained Pose-prior-Free Neural Radiance Fields

## Overview
This method jointly optimizes camera poses and neural scene representations for unconstrained image collections (varying illumination, transient occluders) without camera pose priors [S1, unofficial]. It sets itself apart from standard NeRF optimization by introducing a **candidate head** to handle "hard-pose" images and a **loss scheduling** mechanism to transition from candidate-specific to shared scene representations [S1, unofficial]. Unlike [RoDynRF](11988-rodynrf.md) which focuses on dynamic scenes, or [VMRF](12630-vmrf-view-matching-neural-radiance-fields.md) which uses view matching, this method explicitly decouples transient/hard-pose appearance from the global geometry via surrogate tasks [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ unconstrained images $\{I_i\}_{i=1}^N$ with unknown poses $\{p_i\}$, and known intrinsics (focal length $f$, resolution $W \times H$) [S1, unofficial]. Ground-truth colors $C(r)$ are used for photometric loss, while deep feature maps $F$ can be used for training the neural field [S1, unofficial]. The final training pipeline uses features instead of colors [S1, unofficial].
*   **Outputs:** Optimized NeRF parameters $\Theta$ (shared MLPs), candidate embeddings $\{\ell_i\}$, and camera poses $\{p_i\}$ [S1, unofficial].

**Data Structures:**
1.  **Shared NeRF:** Two MLPs, $\Pi_{\theta_1}$ and $\Pi_{\theta_2}$, parameterizing the scene [S1, unofficial].
    *   $\Pi_{\theta_1}$: Input $\gamma_x(r(t))$ (positional encoded 3D point), Output $[\sigma(t), z(t)]$ (density, intermediate feature) [S1, unofficial].
    *   $\Pi_{\theta_2}$: Input $[z(t), \gamma_d(d)]$ (feature, positional encoded direction), Output $c(t)$ (color) [S1, unofficial].
2.  **Candidate Head:** MLP $\Pi_{\theta_3}$ [S1, unofficial].
    *   Input $[z(t), \ell_i]$ (shared feature, image-specific embedding), Output $[\sigma_i(t), c_i(t)]$ (candidate density, candidate color) [S1, unofficial].
3.  **Camera Pose:** Each pose $p_i$ is parameterized as 6 degrees of freedom using the $se(3)$ Lie algebra [S1, unofficial].
4.  **Candidate Embeddings:** Vector $\ell_i$ for each image $i$, sized based on pose difficulty [S1, unofficial].

**Numbered Steps:**

1.  **Ray Casting:** For each pixel $(u,v)$ in image $i$, compute ray origin $\hat{o}_i$ and direction $\hat{d}_i$ using current pose estimate $p_i$, intrinsics, and focal length $f$ [G].
    $$ \hat{o}_i = t_i $$
    $$ \hat{d}_i = R_i \begin{pmatrix} (u - W/2)/f \\ -(v - H/2)/f \\ -1 \end{pmatrix} $$
    where $p_i = (R_i, t_i)$ [G].

2.  **Sampling:** Sample $K$ points $t_k$ along the ray $r(t) = \hat{o}_i + t\hat{d}_i$ using hierarchical sampling (coarse stratified, fine biased) [S1, unofficial].

3.  **Shared Feature Extraction:** For each sample point $t_k$:
    $$ [\sigma(t_k), z(t_k)] = \Pi_{\theta_1}(\gamma_x(r(t_k))) $$
    $$ c(t_k) = \Pi_{\theta_2}(z(t_k), \gamma_d(\hat{d}_i)) $$

4.  **Candidate Feature Extraction:** For each sample point $t_k$:
    $$ [\sigma_i(t_k), c_i(t_k)] = \Pi_{\theta_3}(z(t_k), \ell_i) $$

5.  **Joint Volumetric Rendering:** Compute candidate rendered color $\hat{C}_i(r)$ by combining shared and candidate densities/colors [S1, unofficial]:
    $$ \hat{C}_i(r) = \sum_{k=1}^K T_i(t_k) \left[ \alpha(\sigma(t_k)\delta_k) c(t_k) + \alpha(\sigma_i(t_k)\delta_k) c_i(t_k) \right] $$
    where opacity $\alpha(\sigma \delta) = 1 - \exp(-\sigma \delta)$, distance $\delta_k = t_{k+1} - t_k$, and transmittance:
    $$ T_i(t_k) = \exp\left( -\sum_{k'=1}^{k-1} (\sigma(t_{k'}) + \sigma_i(t_{k'})) \delta_{k'} \right) $$

6.  **Shared Rendering:** Compute shared rendered color $\hat{C}(r)$ using only shared parameters (standard NeRF rendering) [S1, unofficial]:
    $$ \hat{C}(r) = \sum_{k=1}^K T(t_k) \alpha(\sigma(t_k)\delta_k) c(t_k) $$
    where $T(t_k) = \exp\left( -\sum_{k'=1}^{k-1} \sigma(t_{k'}) \delta_{k'} \right)$ [S1, unofficial].

7.  **Loss Scheduling:** Calculate training progress $l \in [0, 1]$. Compute weight $w_{u,v}(l)$ using hyperparameters $u, v \in [0, 1]$ [S1, unofficial]:
    $$ w_{u,v}(l) = \begin{cases} 0 & \text{if } l < u \\ \frac{1 - \cos(\pi(l - u)/(v - u))}{2} & \text{if } u \le l < v \\ 1 & \text{if } l \ge v \end{cases} $$

8.  **Total Loss:** Compute photometric loss $\mathcal{L}_{rgb}$ (MSE between ground truth $C(r)$ and rendered color) [S1, unofficial]:
    $$ \mathcal{L} = w_{u,v} \mathcal{L}_{rgb}(\hat{C}|C) + (1 - w_{u,v}) \mathcal{L}_{rgb}(\hat{C}_i|C) $$
    *   If $l < u$: $\mathcal{L} = \mathcal{L}_{rgb}(\hat{C}_i|C)$ (Candidate only) [S1, unofficial].
    *   If $l \ge v$: $\mathcal{L} = \mathcal{L}_{rgb}(\hat{C}|C)$ (Shared only) [S1, unofficial].

9.  **Optimization:** Update $\Theta$, $\{\ell_i\}$, and $\{p_i\}$ using an optimizer (e.g., Adam) minimizing $\mathcal{L}$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def positional_encoding(x, num_freq_bands=10):
    """Standard NeRF positional encoding."""
    encoded = []
    for x_val in x:
        for i in range(num_freq_bands):
            freq = 2.0 ** i
            encoded.extend([math.sin(2 * math.pi * x_val * freq), math.cos(2 * math.pi * x_val * freq)])
    return encoded

def get_rays(pose, resolution, focal_length):
    """Compute ray origins and directions from camera pose, intrinsics, and focal length."""
    R, t = pose
    W, H = resolution
    rays_o, rays_d = [], []
    for u in range(W):
        for v in range(H):
            o = list(t)
            d = [
                R[0][0] * (u - W/2)/focal_length + R[0][1] * -(v - H/2)/focal_length + R[0][2] * (-1),
                R[1][0] * (u - W/2)/focal_length + R[1][1] * -(v - H/2)/focal_length + R[1][2] * (-1),
                R[2][0] * (u - W/2)/focal_length + R[2][1] * -(v - H/2)/focal_length + R[2][2] * (-1)
            ]
            norm = math.sqrt(d[0]**2 + d[1]**2 + d[2]**2)
            d = [x / norm for x in d]
            rays_o.append(o)
            rays_d.append(d)
    return rays_o, rays_d

def sample_points(num_samples):
    """Uniform sampling along ray from t=0 to t=1."""
    return [k / num_samples for k in range(num_samples)]

def concat(a, b):
    """Concatenate two lists."""
    return a + b

def compute_candidate_rendering(ray_origin, ray_direction, candidate_embedding, shared_mlp1, shared_mlp2, candidate_mlp, num_samples):
    t = sample_points(num_samples)
    points = [[ray_origin[d] + t[k] * ray_direction[d] for d in range(3)] for k in range(num_samples)]
    encoded_points = [positional_encoding(p) for p in points]
    sigma_shared, z = shared_mlp1(encoded_points)
    encoded_dirs = [positional_encoding(ray_direction)] * num_samples
    color_shared = [shared_mlp2(concat(z[k], encoded_dirs[k])) for k in range(num_samples)]
    candidate_density, candidate_color = [candidate_mlp(concat(z[k], candidate_embedding)) for k in range(num_samples)]
    deltas = [1.0 / num_samples] * num_samples
    alpha_shared = [1.0 - math.exp(-sigma_shared[k] * deltas[k]) for k in range(num_samples)]
    alpha_candidate = [1.0 - math.exp(-candidate_density[k] * deltas[k]) for k in range(num_samples)]
    combined_density = [sigma_shared[k] + candidate_density[k] for k in range(num_samples)]
    cum_density_delta = [0.0]
    for k in range(num_samples):
        cum_density_delta.append(cum_density_delta[-1] + combined_density[k] * deltas[k])
    T = [math.exp(-c) for c in cum_density_delta[:-1]]
    rendered_color = [0.0, 0.0, 0.0]
    for k in range(num_samples):
        shared_term = [T[k] * alpha_shared[k] * color_shared[k][d] for d in range(3)]
        cand_term = [T[k] * alpha_candidate[k] * candidate_color[k][d] for d in range(3)]
        rendered_color = [rendered_color[d] + shared_term[d] + cand_term[d] for d in range(3)]
    return rendered_color

def compute_shared_rendering(ray_origin, ray_direction, shared_mlp1, shared_mlp2, num_samples):
    t = sample_points(num_samples)
    points = [[ray_origin[d] + t[k] * ray_direction[d] for d in range(3)] for k in range(num_samples)]
    encoded_points = [positional_encoding(p) for p in points]
    sigma, z = shared_mlp1(encoded_points)
    encoded_dirs = [positional_encoding(ray_direction)] * num_samples
    color = [shared_mlp2(concat(z[k], encoded_dirs[k])) for k in range(num_samples)]
    deltas = [1.0 / num_samples] * num_samples
    alpha = [1.0 - math.exp(-sigma[k] * deltas[k]) for k in range(num_samples)]
    cum_density_delta = [0.0]
    for k in range(num_samples):
        cum_density_delta.append(cum_density_delta[-1] + sigma[k] * deltas[k])
    T = [math.exp(-c) for c in cum_density_delta[:-1]]
    rendered_color = [0.0, 0.0, 0.0]
    for k in range(num_samples):
        term = [T[k] * alpha[k] * color[k][d] for d in range(3)]
        rendered_color = [rendered_color[d] + term[d] for d in range(3)]
    return rendered_color

def train_step(images, gt_colors, poses, embeddings, shared_mlp1, shared_mlp2, candidate_mlp, u, v, progress, num_samples=64, focal_length=1.0):
    total_loss = 0.0
    num_images = len(images)
    for i in range(num_images):
        img = images[i]
        gt_color = gt_colors[i]
        pose = poses[i]
        embedding = embeddings[i]
        ray_origins, ray_directions = get_rays(pose, img.shape, focal_length)
        cand_colors = [compute_candidate_rendering(o, d, embedding, shared_mlp1, shared_mlp2, candidate_mlp, num_samples) for o, d in zip(ray_origins, ray_directions)]
        shared_colors = [compute_shared_rendering(o, d, shared_mlp1, shared_mlp2, num_samples) for o, d in zip(ray_origins, ray_directions)]
        pixel_loss = 0.0
        num_pixels = len(gt_color)
        for p in range(num_pixels):
            loss_cand = sum((gt_color[p][d] - cand_colors[p][d])**2 for d in range(3)) / 3.0
            loss_shared = sum((gt_color[p][d] - shared_colors[p][d])**2 for d in range(3)) / 3.0
            if progress < u:
                w = 0.0
            elif progress >= v:
                w = 1.0
            else:
                w = (1.0 - math.cos(math.pi * (progress - u) / (v - u))) / 2.0
            pixel_loss += w * loss_shared + (1.0 - w) * loss_cand
        total_loss += pixel_loss / num_pixels
    return total_loss / num_images
```

**Parameters:**
*   $u, v$: Loss scheduling hyperparameters. Typical values not given in sources.
*   $\ell_i$ size: Adjustable based on pose difficulty [S1, unofficial].
*   Learning rates: Separate or combined optimizers, often different rates for pose vs weights [G].

**Edge Cases and Pitfalls:**
*   **Hard-pose images:** Images with little overlap or unique details may converge to wrong poses if not handled by the candidate head [S1, unofficial].
*   **Transient occluders:** The candidate head helps block their influence on pose estimation [S1, unofficial].
*   **Precision:** Standard floating-point precision issues in ray marching and transmittance computation apply [G].

## Subtopics

### Coarse-to-Fine Positional Encoding
Following BARF, the method parameterizes camera poses with the $se(3)$ Lie algebra and uses a coarse-to-fine strategy for pose optimization [S1, unofficial]. It sets apart from unconstrained methods by progressively revealing high-frequency details, chosen when pose initialization is poor [S1, unofficial].

### Feature-based Training
Using deep feature maps $F$ instead of just color $C$ for training, allowing selective editing and robustness [S1, unofficial]. It sets apart from color-only methods by decoupling appearance from geometry, chosen when illumination varies significantly [S1, unofficial].

## Operating characteristics
*   **Memory Complexity:** Increased by storing candidate embeddings $\ell_i$ for each image and the candidate head parameters [S1, unofficial].
*   **Strengths:** Handles unconstrained internet photo collections (e.g., Phototourism dataset) with varying illumination and transient occluders without pose priors [S1, unofficial].
*   **Limitations:** Requires careful tuning of $u, v$ and candidate embedding sizes.
*   **When to use:** When camera poses are unknown and images are unconstrained (transients, lighting changes) [S1, unofficial].

## Background
Originated in the paper "UP-NeRF: Unconstrained Pose-Prior-Free Neural Radiance Fields" [S1, unofficial]. It addresses limitations of prior NeRF pose estimation methods (like BARF) which struggle with unconstrained images containing transient occluders or varying illumination [S1, unofficial]. It builds on the concept of surrogate tasks and separate modules for transients [S1, unofficial].

## Sources
[S1] UP-NeRF: Unconstrained Pose-Prior-Free Neural Radiance Fields, https://arxiv.org/abs/2311.03784v2, fetched 2026-10-26 (unofficial)

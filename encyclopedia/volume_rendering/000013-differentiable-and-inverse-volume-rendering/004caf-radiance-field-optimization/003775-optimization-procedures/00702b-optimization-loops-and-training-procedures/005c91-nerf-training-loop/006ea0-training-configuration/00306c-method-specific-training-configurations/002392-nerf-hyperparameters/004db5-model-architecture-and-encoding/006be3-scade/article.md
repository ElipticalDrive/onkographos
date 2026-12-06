# SCADE

Also called: Space Carving with Ambiguity-Aware Depth Estimates

## Overview
SCADE is a NeRF reconstruction approach that regularizes optimization with multimodal depth estimates from an ambiguity-aware prior, resolving ambiguities via a space carving loss that fuses estimates across views to achieve globally consistent 3D reconstruction [S1]. Unlike Dense Depth Prior (DDP) which uses a unimodal Gaussian prior and 2D supervision on moments, SCADE uses a multimodal prior and 3D supervision on the full distribution [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ images with known camera poses (obtained via SfM [S1]), and a pretrained ambiguity-aware depth estimation model initialized with LeReS weights [S1].
*   **Output:** A NeRF model (MLP) predicting density $\sigma$ and RGB color, optimized to minimize the space carving loss and photometric reconstruction loss [S1].

**Data Structures:**
*   **Ambiguity-Aware Prior:** A neural network that outputs $M$ depth estimates for a given image [S1]. The model is trained on Taskonomy [S1] using cIMLE to handle inconsistently labeled data (e.g., depth through glass, on glass, or mixture) [S1].
*   **Depth Estimates:** For each ray, the prior provides $M$ depth values [S1]. In experiments, $M=20$ [S1].

**Numbered Steps:**
1.  **Ray Sampling:** For each pixel, generate a ray $r(\lambda) = o_{world} + \lambda d_{world}$ [S1].
2.  **Depth Estimation:** Pass the input image to the ambiguity-aware prior to obtain $M$ depth estimates for the corresponding pixel [S1].
3.  **Space Carving Loss Calculation:**
    *   Compute the ray termination distance distribution from the NeRF's predicted density $\sigma$ [S1].
    *   The loss supervises the full distribution of ray termination distances rather than just moments [S1].
    *   The loss function encourages the probability density of points in front of the estimated depth to decrease, effectively "carving" empty space [S1].
    *   Specifically, to move a sample from the ray termination distance distribution farther in depth, the loss decreases the probability density of all points in front of it [S1].
4.  **Optimization:** Minimize the total loss, which includes the space carving loss and the photometric reconstruction loss [S1]. The exact mathematical formulation of the total loss is not given in the sources [S1].

**Formulas:**
*   **Ray Parameterization:** $r(\lambda) = o_{world} + \lambda d_{world}$ [S1].
*   **Camera-space direction:** $d_{cam} = (\frac{i - c_x}{f_x}, \frac{j - c_y}{f_y}, 1)$ [S1].
*   **World-space direction:** $d_{world} = R d_{cam}$ [S1].
*   **World-space origin:** $o_{world} = t$ [S1].
*   **Normalized direction:** $d = \frac{d_{world}}{\|d_{world}\|}$ [S1].
*   **Position samples:** $x = o_{world} + \lambda_k d_{world}$ for $k=1,...,N$ [S1].

**Parameters:**
*   $M = 20$: Number of depth estimates used [S1].
*   $N_{samples}$: Not given in the sources.
*   Sampling range: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Non-opaque surfaces:** Reflective or transparent surfaces (e.g., glass, mirrors) cause ambiguity in depth estimation [S1]. The ambiguity-aware prior handles this by modeling multiple modes [S1].
*   **Sparsity:** Performance degrades with very few views, but SCADE outperforms DDP even with sparse views (e.g., 18 views with 1.87 avg visible) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def normalize(v):
    l = math.sqrt(sum(x * x for x in v))
    return [x / l for x in v]

def scade_step(image, camera_pose, nerf_model, depth_prior, M=20, N_samples=128):
    # 1. Generate rays for each pixel
    rays = []
    for j in range(image.height):
        for i in range(image.width):
            d_cam = [(i - camera_pose.cx) / camera_pose.fx,
                     (j - camera_pose.cy) / camera_pose.fy, 1.0]
            d_cam = normalize(d_cam)
            d_world = [
                camera_pose.R[0][0]*d_cam[0] + camera_pose.R[0][1]*d_cam[1] + camera_pose.R[0][2]*d_cam[2],
                camera_pose.R[1][0]*d_cam[0] + camera_pose.R[1][1]*d_cam[1] + camera_pose.R[1][2]*d_cam[2],
                camera_pose.R[2][0]*d_cam[0] + camera_pose.R[2][1]*d_cam[1] + camera_pose.R[2][2]*d_cam[2]
            ]
            o_world = [camera_pose.t[0], camera_pose.t[1], camera_pose.t[2]]
            rays.append({'origin': o_world, 'direction': d_world, 'pixel': (i, j)})

    # 2. Get multimodal depth estimates from prior
    depth_estimates = depth_prior(image) # Shape: (H, W, M)

    # 3. Sample points along rays
    # Standard NeRF stratified sampling [G]
    t_vals = sorted([k / N_samples + (random.random() / N_samples) for k in range(N_samples)])
    # Near/far planes not given in sources [G]
    t_vals = [t * (far - near) + near for t in t_vals]

    # 4. Query NeRF for density and color
    densities = []
    colors = []
    for ray in rays:
        ray_d = normalize(ray['direction'])
        ray_samples = []
        for t in t_vals:
            x = [ray['origin'][k] + t * ray_d[k] for k in range(3)]
            # Hierarchical positional encoding and MLP forward pass [G]
            d, c = nerf_model(x, ray_d)
            ray_samples.append((d, c))
        densities.append(ray_samples)
        colors.append(ray_samples)

    # 5. Compute ray termination distribution (Alpha compositing)
    termination_probs = []
    rendered_colors = []
    for idx, ray in enumerate(rays):
        transmittance = 1.0
        prob = []
        r_color = [0.0, 0.0, 0.0]
        for d, c in densities[idx]:
            alpha = 1.0 - math.exp(-d * (t_vals[1] - t_vals[0]) if len(t_vals) > 1 else 1.0)
            prob.append(alpha * transmittance)
            r_color = [r_color[k] + alpha * transmittance * c[k] for k in range(3)]
            transmittance *= (1.0 - alpha)
        termination_probs.append(prob)
        rendered_colors.append(r_color)

    # 6. Compute Space Carving Loss
    # Supervises the full distribution of ray termination distances
    # Encourages decreasing probability density of points in front of depth estimates
    space_carving_loss = 0.0
    for idx, ray in enumerate(rays):
        for m in range(M):
            depth_val = depth_estimates[idx][m]
            for k, t in enumerate(t_vals):
                if t < depth_val:
                    space_carving_loss += termination_probs[idx][k]
    space_carving_loss /= (len(rays) * M)

    # 7. Compute photometric loss
    photometric_loss = sum((rendered_colors[i][k] - image.data[i][k])**2 for i in range(len(rays)) for k in range(3))
    photometric_loss /= (len(rays) * 3)

    # 8. Total loss
    total_loss = photometric_loss + space_carving_loss
    return total_loss
```

## Operating characteristics
*   **Performance:** On ScanNet, SCADE achieves PSNR 21.54, SSIM 0.732, LPIPS 0.292, outperforming Vanilla NeRF (19.03, 0.670, 0.398) and DDP (19.29, 0.695, 0.368) [S1]. On in-the-wild iPhoneX data, SCADE achieves PSNR 22.82, SSIM 0.743, LPIPS 0.347, outperforming Vanilla NeRF (20.46, 0.713, 0.398) and DDP (21.28, 0.727, 0.366) [S1].
*   **Ablation:** MonoSDF supervision yields PSNR 20.13; DDP prior single sample yields 20.85; DDP prior multiple samples yields 21.00; SCADE prior single sample yields 21.22; SCADE (Ours) yields 21.54 [S1].
*   **Sparsity:** With 18 views (1.87 avg visible), DDP/SCADE PSNR is 19.35/21.66. With 24 views (2.2 avg visible), DDP/SCADE PSNR is 23.56/24.84 [S1].
*   **Strengths:** Handles non-opaque surfaces (glass, mirrors) better than unimodal priors. Provides 3D supervision, clearing "dust" in space. Robust to domain gaps between prior training data (Taskonomy) and target data (ScanNet, in-the-wild) [S1].
*   **Limitations:** Requires a pretrained depth estimation model.

## Background
SCADE was introduced in the paper "SCADE: NeRFs from Space Carving with Ambiguity-Aware Depth Estimates" [S1]. It addresses the underconstrained nature of NeRF reconstruction with a modest number of in-the-wild views by regularizing optimization with multimodal depth estimates [S1]. The ambiguity-aware prior is trained on the Taskonomy dataset [S1] using cIMLE to model multiple possible outputs even with single ground truth labels [S1]. The method was initialized with the pretrained LeReS model [S1].

## Sources
[S1] SCADE: NeRFs from Space Carving with Ambiguity-Aware Depth Estimates, https://doi.org/10.1109/cvpr52729.2023.01585, fetched 2026-10-29

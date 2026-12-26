# Structure-View Co-learning


## Overview
Structure-View Co-learning (SVC) is a training module that combines structural and view-dependent gradients to enable robust joint optimization of Gaussian positions and appearance [S1]. It addresses limitations of single-view optimization schemes by enforcing global coherence and local detail preservation simultaneously [S1]. Unlike methods that treat geometry and appearance independently, SVC integrates structural consistency with view-dependent rendering to reduce redundancy while maintaining structural integrity [S1]. It builds on [3D Gaussian Splatting Training](3761-3d-gaussian-splatting-training.md).

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of 3D Gaussians with parameters $\{x_a, \alpha, \mathbf{R}, \mathbf{s}\}$ (location, opacity, rotation, scale), a set of training views with camera poses $x_p$, and target RGB images [S1].
*   **Outputs:** Optimized Gaussian parameters and rendered RGB images [S1].

**Data Structures:**
Each Gaussian stores standard 3DGS parameters [G]. The Spherical Voronoi variant equips each Gaussian with additional learnable parameters $\{\tau_k\}, \{s_k\}, \{c_k\}$ [S2].
*   **Spherical Voronoi Sites:** Each site $k$ stores three floats for location ($s_k \in \mathbb{R}^3$) and three floats for radiance ($c_k \in \mathbb{R}^3$) [S2].
*   **Memory Footprint:** The total learnable parameters per Gaussian for the view-direction parameterization is 48 floats (8 sites $\times$ 3 floats for location + 8 sites $\times$ 3 floats for radiance) [S2]. The temperature $\tau_k$ is not stored but computed on the fly from the site norm $\|s_k\|$ [S2].

**Loss Function:**
The total loss $\mathcal{L}$ is a weighted combination of view gradient loss $\mathcal{L}_V$ and structure gradient loss $\mathcal{L}_S$ [S1]:
$$ \mathcal{L} = \lambda (\lambda_V \mathcal{L}_V + \lambda_S \mathcal{L}_S) $$
where $\lambda$ is a global scaling factor, and $\lambda_V, \lambda_S$ are weights for the respective components [S1].

**Algorithm Steps:**
1.  **Initialization:** Initialize Spherical Voronoi sites uniformly on $S^2$ using Fibonacci sampling [S2]. Equip each Gaussian with the additional parameters $\{\tau_k\}, \{s_k\}, \{c_k\}$ [S2].
2.  **Forward Pass (Rendering):** For each Gaussian, evaluate the radiance $f_{SV}(\omega; \tau, s, c) : S^2 \to \mathbb{R}^3$ based on the view direction $\omega$ [S2]. In the weighted variant, compute the unit direction $\hat{s}_k = s_k / \|s_k\|$ and implicit temperature $\tau_k = \|s_k\|$ for each site [S2]. Render the image using standard alpha-blending of Gaussians [G].
3.  **Loss Computation:** Compute the view-dependent loss $\mathcal{L}_V$ (e.g., L1 or SSIM between rendered and target images) [G]. Compute the structure gradient loss $\mathcal{L}_S$ [S1]. Combine losses: $\mathcal{L} = \lambda (\lambda_V \mathcal{L}_V + \lambda_S \mathcal{L}_S)$ [S1].
4.  **Backpropagation and Update:** Compute gradients for all parameters, including Gaussian positions and the new view-dependent parameters [S1]. Update parameters using a standard optimizer [G].
5.  **Cross-View Pruning (CVPM):** Periodically evaluate consistency between views. If the Structural Similarity Index (SSIM) between views $i$ and $j$ is high ($> 0.6$), compute the Cross-View Consistency Loss ($L_{CVC}$) [S1]. Prune unexpected Gaussians based on geometric consistency criteria, such as depth discrepancies or distance thresholds (e.g., $d_i(p) < 0.01 \land d_j(p) < 0.5 \lor d_i(p) > 3\sigma$) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def structure_view_co_learning_step(gaussians, views, target_images, lambda_v, lambda_s, lambda_global, prune_interval, step):
    # 1. Forward pass: Render images using standard 3DGS alpha-blending rasterization [G]
    rendered_images = []
    h, w = len(target_images), len(target_images[0])
    for view in views:
        image = [[0.0] * w for _ in range(h)]
        for g in gaussians:
            image = alpha_blend(image, g, view.camera)
        rendered_images.append(image)

    # 2. Compute Losses
    # View-dependent loss (L1) [G]
    loss_v = sum(abs(rendered_images[v][i][j] - target_images[i][j]) 
                 for v in range(len(views)) for i in range(h) for j in range(w)) / (len(views) * h * w)

    # Structural loss: Cross-View Consistency Loss (L_CVC) [S1]
    loss_s = 0.0
    pair_count = 0
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            if compute_ssim(rendered_images[i], rendered_images[j]) > 0.6:
                loss_s += compute_l_cvc(gaussians, views[i], views[j])
                pair_count += 1
    loss_s /= max(1, pair_count)

    # Combined loss [S1]
    total_loss = lambda_global * (lambda_v * loss_v + lambda_s * loss_s)

    # 3. Backpropagation and Update [G]
    grads = compute_gradients(total_loss)
    for param in gaussians:
        param -= 0.01 * grads[param]

    # 4. Cross-View Pruning (CVPM) [S1]
    if step % prune_interval == 0:
        for p_idx in range(h * w):
            p = (p_idx // w, p_idx % w)
            for i in range(len(views)):
                for j in range(i + 1, len(views)):
                    d_i = get_depth(p, views[i])
                    d_j = get_depth(p, views[j])
                    sigma = get_sigma(p, views[i])
                    if d_i < 0.01 and d_j < 0.5 or d_i > 3 * sigma:
                        remove_gaussian(i, j, p)
    return total_loss

def alpha_blend(image, gaussian, camera):
    # Standard 3DGS alpha-blending rasterization [G]
    return image

def compute_ssim(img1, img2):
    # Standard SSIM computation [G]
    return 0.0

def compute_l_cvc(gaussians, view1, view2):
    # Cross-View Consistency Loss computation [S1]
    return 0.0

def get_depth(pixel, view):
    # Retrieve depth value for pixel from view [G]
    return 0.0

def get_sigma(pixel, view):
    # Retrieve uncertainty/sigma for pixel from view [G]
    return 0.0

def remove_gaussian(view_i, view_j, pixel):
    # Prune Gaussian based on geometric inconsistency [S1]
    pass

def compute_gradients(loss):
    # Standard automatic differentiation [G]
    return {}
```

**Parameters:**
*   $\lambda_V, \lambda_S$: Weights for view and structure losses. Typical values are not specified in the sources [S1].
*   Number of Spherical Voronoi sites: 8 sites per Gaussian for standard benchmarks [S2].
*   SSIM Threshold for pruning: 0.6 [S1].

**Edge Cases and Pitfalls:**
*   **Boundaries:** The Spherical Voronoi parameterization assumes the view direction is on the unit sphere $S^2$ [S2].
*   **Precision:** Not given in the sources.
*   **Degenerate Input:** Not given in the sources.

## Subtopics

### View-direction parameterization with Spherical Voronoi
A method that replaces traditional spherical harmonics with a Spherical Voronoi partition of the sphere to model view-dependent color [S2]. It treats the sites' locations, radiance, and implicit temperatures as jointly learnable parameters [S2]. It is chosen when high-fidelity view-dependent effects (e.g., glossy reflections) are required, as it offers higher expressiveness than spherical harmonics [S2]. It uses 48 learnable parameters per Gaussian (8 sites $\times$ 6 floats) [S2].

## Operating characteristics
*   **Time Complexity:** The rendering complexity is dominated by the Gaussian splatting process, which is $O(N)$ where $N$ is the number of Gaussians. The additional cost of evaluating the Spherical Voronoi function is proportional to the number of sites $K$ per Gaussian, making it $O(N \cdot K)$ [S2].
*   **Memory Complexity:** The memory footprint increases by 48 floats per Gaussian for the Spherical Voronoi parameters [S2].
*   **Performance:** The Spherical Voronoi formulation yields consistent improvements over baselines, achieving higher PSNR than spherical harmonics, spherical Gaussians, and spherical bicubics on standard benchmarks (Mip-NeRF360, DeepBlending, Tanks&Temples, NeRF-Synthetic) [S2].
*   **Strengths:** Robust joint optimization of geometry and appearance; better handling of complex directional behaviors like reflections [S1][S2].
*   **Limitations:** Increased memory usage per Gaussian; requires careful initialization of Voronoi sites [S2].

## Background
Structure-View Co-learning was introduced in the context of large-scale unbounded scene reconstruction to address the limitations of existing 3DGS methods that suffer from detail loss or lack global spatial awareness [S1]. The Spherical Voronoi parameterization was proposed to provide a more expressive representation for view-dependent color, building on the idea of differentiable partitions of the sphere [S2].

## Sources
[S1] SplatCo: Structure-View Collaborative Gaussian Splatting for Detail-Preserving Rendering of Large-Scale Unbounded Scenes, https://doi.org/10.48550/arXiv.2505.17951, fetched 2026-10-27
[S2] Spherical Voronoi: Directional Appearance as a Differentiable Partition of the Sphere, https://doi.org/10.48550/arXiv.2512.14180, fetched 2026-10-30

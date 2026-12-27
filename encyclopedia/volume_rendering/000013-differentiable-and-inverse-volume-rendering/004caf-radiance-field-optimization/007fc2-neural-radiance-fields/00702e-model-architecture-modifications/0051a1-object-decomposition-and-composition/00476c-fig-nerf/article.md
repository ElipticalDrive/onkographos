# Fig-NeRF
Also called: FigNeRF
## Overview
Fig-NeRF is a scene composition model designed for object interpolation and amodal segmentation by decomposing a scene into distinct foreground and background components [S1]. It differs from single-NeRF approaches by maintaining two separate radiance field models, allowing for explicit manipulation of object shapes and appearances independently of the background [S1].
## How it works
**Inputs and Outputs:**
*   **Inputs:** Multi-view images of a scene containing a specific object category; a latent code $z$ representing the object instance [S1][S2, unofficial].
*   **Outputs:** Rendered images of the foreground object, the background, and the composite scene; segmented masks for amodal segmentation [S1][S2, unofficial].

**Data Structures:**
1.  **Foreground Model:** A deformable NeRF (based on Nerfies [S1]) parameterized by an MLP. It takes 3D coordinates $\mathbf{x}$, viewing direction $\mathbf{d}$, and a latent code $z$ as input [S1].
2.  **Background Model:** An appearance NeRF conditioned on latent codes [S1]. It takes 3D coordinates $\mathbf{x}$ and viewing direction $\mathbf{d}$ as input [S1].
3.  **Latent Code $z$:** A low-dimensional vector that conditions both the template shape deformation and the appearance [S2, unofficial].

**Steps:**
1.  **Template Deformation:** The latent code $z$ defines a deformation field that maps a canonical template shape of the object category to the specific instance shape [S2, unofficial].
2.  **Foreground Rendering:** The deformable NeRF evaluates the density $\sigma_f$ and color $\mathbf{c}_f$ at sampled points along rays [S1].
3.  **Background Rendering:** The background NeRF evaluates density $\sigma_b$ and color $\mathbf{c}_b$ at sampled points [S1].
4.  **Composition:** The final density and color are computed by combining foreground and background contributions [S1].
5.  **Loss Calculation:** Two photometric losses are computed: one comparing the rendered foreground to the ground-truth foreground, and one for the background [S1].
6.  **Optimization:** The models are optimized to minimize these losses [S1].

**Formulas:**
*   Deformation: $\mathbf{x}' = \mathbf{x} + \Delta(\mathbf{x}, z)$, where $\Delta$ is the deformation field conditioned on $z$ [S2, unofficial].
*   Photometric Loss: $\mathcal{L} = \mathcal{L}_{fg} + \mathcal{L}_{bg}$, where $\mathcal{L}_{fg}$ and $\mathcal{L}_{bg}$ are reconstruction errors for foreground and background respectively [S1].

**Parameters:**
*   Latent dimension: Not given in the sources.
*   Deformation network depth/width: Not given in the sources.

**Edge Cases:**
*   **Amodal Segmentation:** The model handles occluded objects by learning the full shape via the latent code, even if parts are not visible in the input views [S1].
*   **Category Generalization:** The template shape allows generalization across instances of the same category [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_points_along_ray(origin, direction, num_samples, near, far):
    points = []
    for i in range(num_samples):
        t = near + (far - near) * i / (num_samples - 1)
        points.append([origin[j] + direction[j] * t for j in range(3)])
    return points

def deform_template(points, latent_code, deformation_net):
    deformed = []
    for p in points:
        disp = deformation_net(p, latent_code)
        deformed.append([p[j] + disp[j] for j in range(3)])
    return deformed

def mse_loss(pred, target):
    return sum((p - t) ** 2 for p, t in zip(pred, target)) / len(pred)

def fig_nerf_forward(ray_origins, ray_directions, latent_code_z, fg_mlp, bg_mlp, deformation_net, num_samples, near, far):
    points = sample_points_along_ray(ray_origins, ray_directions, num_samples, near, far)
    deformed_points = deform_template(points, latent_code_z, deformation_net)

    sigma_f, color_f = fg_mlp(deformed_points, ray_directions, latent_code_z)
    sigma_b, color_b = bg_mlp(points, ray_directions)

    # Standard volume rendering composition [G]
    deltas = []
    for d in ray_directions:
        length = math.sqrt(sum(x**2 for x in d))
        deltas.append(length * (far - near) / num_samples)

    alpha_f = [1.0 - math.exp(sigma_f[i] * deltas[i]) for i in range(len(sigma_f))]
    alpha_b = [1.0 - math.exp(sigma_b[i] * deltas[i]) for i in range(len(sigma_b))]

    alpha_total = [alpha_f[i] + (1.0 - alpha_f[i]) * alpha_b[i] for i in range(len(alpha_f))]
    color_total = []
    for i in range(len(alpha_f)):
        row = []
        for j in range(3):
            row.append((alpha_f[i] * color_f[i][j] + (1.0 - alpha_f[i]) * alpha_b[i] * color_b[i][j]) / alpha_total[i])
        color_total.append(row)
    return color_total, sigma_f, sigma_b, color_f, color_b

def compute_losses(rendered_fg, rendered_bg, gt_fg, gt_bg):
    return mse_loss(rendered_fg, gt_fg) + mse_loss(rendered_bg, gt_bg)
```
## Subtopics

### Deformable NeRF (Nerfies)
The foundation for the foreground model, allowing shape deformation [S1]. [Nerfies](13525-nerfies.md)

### Latent Code Conditioning
The mechanism for controlling object appearance and shape [S2, unofficial]. [Latent NeRF](13525-latent-nerf.md)

## Operating characteristics
*   **Performance:** Achieves good results for amodal segmentation and object interpolation on datasets like ShapeNet, Gelato, and Objectron [S1].
*   **Strengths:** Enables explicit object manipulation and interpolation; handles amodal segmentation [S1].
*   **Limitations:** Requires a deformable NeRF backbone for the foreground; may be complex to train due to multiple loss terms [S1].

## Background
Fig-NeRF was introduced in April 2021 [S1]. It focuses on scene composition, specifically object interpolation and amodal segmentation [S1]. It builds on the Nerfies model for deformable rendering [S1]. It was evaluated on ShapeNet, Gelato, and Objectron datasets [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)

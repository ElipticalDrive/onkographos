# Edit-NeRF

Also called: EditNeRF

## Overview
Edit-NeRF is a pioneering method for editing implicit radiance fields by introducing a conditional neural field with latent vectors for shape and appearance to facilitate user-directed local edits [S2]. It solves the problem of modifying 3D scenes by formulating editing as a joint optimization problem of NeRF network parameters and latent codes [S1]. It differs from its siblings [Instruct-NeRF2NeRF](12265-instruct-nerf2nerf.md) and [SINE](12350-sine.md) by explicitly modeling shape and appearance via separate latent codes and a shared deformation field, rather than relying on 2D diffusion priors or cyclic consistency constraints [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A dataset of multi-view images of objects from a specific category; user input specifying the desired edit (e.g., color adjustment, shape modification) via image conditioning [S1, S2].
*   **Outputs:** An edited Neural Radiance Field (NeRF) representation capable of rendering the modified scene [S1, S2].

**Data Structures:**
The shape representation is composed of two networks [S1]:
1.  **$F_{share}$**: A category-specific shared shape network. It is not conditioned on instance-specific latent codes and behaves theoretically as a deformation field [S1].
2.  **$F_{inst}$**: An instance-specific shape network. It is conditioned on a shape latent code $z_s$ [S1].

The appearance is handled via an appearance latent code $z_a$ (referred to as $z_c$ in [S3]) [S1, S3]. The radiance field output $\hat{C}(r, z_s, z_c)$ for a ray $r$ is computed using discrete volume rendering [S3]:

$$
\hat{C}(r, z_s, z_c) = \sum_{i=1}^{N_c-1} c_i \alpha_i \exp \left( -\sum_{j=1}^{i-1} \sigma_j \delta_j \right)
$$

Where:
*   $c_i$ is the color at sample point $i$ [S3].
*   $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ is the opacity, consistent with the discrete volume rendering equation [S3].
*   $\sigma_i$ is the density at sample point $i$ [S3].
*   $\delta_j$ is the distance between sample points $j$ and $j+1$ [S3].

**Optimization Procedure:**
The method uses Gradient-based Latent Optimization (GLO) [S1]. The optimization proceeds in three stages [S1]:
1.  **Latent Code Optimization:** Optimize the latent codes ($z_s, z_a$) while keeping the MLP weights fixed, minimizing the NeRF photometric loss [S1].
2.  **Network Weight Optimization:** Optimize the MLP weights while keeping the latent codes fixed [S1].
3.  **Joint Optimization:** Optimize both the latent codes and the MLP weights jointly [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def edit_nerf_training(images, user_edit_condition):
    # Initialize networks [S1]
    F_share = CategorySpecificShapeNetwork()
    F_inst = InstanceSpecificShapeNetwork()
    RadianceField = NeRFMLP()

    # Initialize latent codes [S1]
    z_s = LatentVector(shape=latent_dim)
    z_a = LatentVector(shape=latent_dim)

    # Stage 1: Optimize latent codes
    for step in range(num_steps_latent):
        rendered_images = render(F_share, F_inst, RadianceField, z_s, z_a, images)
        loss = photometric_loss(rendered_images, images)
        update(z_s, z_a, loss)

    # Stage 2: Optimize MLP weights
    for step in range(num_steps_weights):
        rendered_images = render(F_share, F_inst, RadianceField, z_s, z_a, images)
        loss = photometric_loss(rendered_images, images)
        update(RadianceField, loss)

    # Stage 3: Joint optimization
    for step in range(num_steps_joint):
        rendered_images = render(F_share, F_inst, RadianceField, z_s, z_a, images)
        loss = photometric_loss(rendered_images, images)
        update(F_share, F_inst, RadianceField, z_s, z_a, loss)

    return F_share, F_inst, RadianceField, z_s, z_a

# Helper definitions
class CategorySpecificShapeNetwork: pass  # Shared deformation field [S1]
class InstanceSpecificShapeNetwork: pass  # Conditioned on z_s [S1]
class NeRFMLP: pass                       # Standard NeRF MLP [S1]
class LatentVector: pass                  # Shape/appearance latent code [S1]

def render(F_share, F_inst, RadianceField, z_s, z_a, images):
    # Standard volume rendering using the discrete equation
    return volume_rendering(F_share, F_inst, RadianceField, z_s, z_a)

def photometric_loss(rendered, ground_truth):
    return torch.mean((rendered - ground_truth) ** 2)

def update(*params, loss):
    for p in params:
        p -= lr * torch.autograd.grad(loss, p, retain_graph=True)[0]
```

**Edge Cases and Pitfalls:**
*   **Limited Shape Operations:** The method only supports adding or deleting local parts of an object [S3].
*   **Performance:** The editing process is slow due to its iterative optimization nature [S3].
*   **Category Dependency:** The model requires training on multiple instances of the same category to learn underlying part features in an unsupervised manner [S3].

## Subtopics

### [Instruct-NeRF2NeRF](12265-instruct-nerf2nerf.md)
Uses 2D diffusion models to guide 3D editing without explicit deformation fields.

### [SINE](12350-sine.md)
Propagates edits from a single view using cyclic constraints and a proxy mesh.

## Operating characteristics
*   **Time Complexity:** Slow due to its iterative optimization nature [S3].
*   **Memory Complexity:** Requires storing latent codes per instance and the shared shape network [S1].
*   **Strengths:** Enables user-directed local edits, including color adjustments and selective removal of shape parts within specific object categories [S2].
*   **Limitations:** Limited capability in shape operations; only supports adding or deleting local parts [S3]. Requires training on multiple instances of the same category [S3].
*   **When to use:** When explicit control over shape and appearance via latent codes is required for a specific object category [S1, S2].
*   **When not to use:** When editing requires complex global deformations beyond local part addition/deletion, as the method only supports local operations [S3].

## Background
Edit-NeRF was proposed by Liu et al. in 2021 [S3]. It is the first method to execute user-controlled deformation models on NeRF, proposing a modular network's conditional radiance field to guide model editing [S3]. It builds on the concept of conditional radiance fields and latent optimization [S1, S2].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S3] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31

# Spherical Harmonics NeRF

Also called: NeRF with Spherical Harmonics, SH-NeRF

## Overview
Spherical Harmonics NeRF replaces the view-dependent color prediction of the baseline NeRF [Parent](3065-nerf-hyperparameters.md) with an explicit 2nd-order Spherical Harmonics illumination model [S1]. This modification enables explicit relighting by varying learnable SH coefficients [S1]. Unlike sibling methods that predict pre-integrated light or use latent style codes, this approach decouples the scene's intrinsic albedo and geometry from the illumination [Parent]. The decoupling allows the lighting to be modified post-training [S1].

## How it works
The method modifies the standard volume rendering pipeline by accumulating albedo and surface normals in screen space, then applying a Lambertian shading model driven by per-image SH coefficients [S1].

**Inputs and Outputs**
*   **Inputs:** Ray samples $\{\mathbf{x}_i\}_{i=1}^{N_{\mathrm{depth}}}$, density $\sigma(\mathbf{x}_i)$, albedo MLP outputs, and per-image SH coefficients $\mathbf{L}$ [S1].
*   **Outputs:** Final color $\mathbf{C}$ [S1].

**Data Structures**
*   $\mathbf{L} \in \mathbb{R}^{9 \times 3}$: Per-image learnable SH coefficients [S1].
*   $\mathbf{b}(\mathbf{n}) \in \mathbb{R}^9$: The SH basis vector evaluated at normal $\mathbf{n}$ [S1].
*   $\mathbf{A} \in \mathbb{R}^3$: Accumulated screen-space albedo [S1].
*   $\mathbf{N} \in \mathbb{R}^3$: Accumulated screen-space surface normal [S1].

**Numbered Steps**

1.  **Accumulate Albedo and Density Gradients:**
    For each ray, iterate through $N_{\mathrm{depth}}$ samples [S1].
    *   Compute the opacity weight for sample $i$: $w_i = T(t_i) \alpha(\sigma(\mathbf{x}_i)\delta_i)$, where $T(t_i)$ is the transmittance up to sample $i$, $\alpha$ is the opacity function, and $\delta_i$ is the distance between samples [S1].
    *   Accumulate the albedo $\mathbf{A}$ by summing the albedo MLP output $\mathbf{c}_i$ weighted by $w_i$:
        $$ \mathbf{A} = \sum_{i=1}^{N_{\mathrm{depth}}} w_i \mathbf{c}_i $$
    *   Compute the unnormalized normal $\mathbf{\hat{N}}$ by summing the gradient of the density $\frac{\partial \sigma(\mathbf{x}_i)}{\partial \mathbf{x}_i}$ weighted by $w_i$: [S1]
        $$ \mathbf{\hat{N}} = \sum_{i=1}^{N_{\mathrm{depth}}} \left( \frac{\partial \sigma(\mathbf{x}_i)}{\partial \mathbf{x}_i} \right) w_i $$
        [G] The gradient $\frac{\partial \sigma(\mathbf{x}_i)}{\partial \mathbf{x}_i}$ is computed via automatic differentiation of the density network with respect to the spatial coordinates $\mathbf{x}_i$.

2.  **Normalize Normal:**
    Normalize the accumulated unnormalized normal $\mathbf{\hat{N}}$ to obtain the unit surface normal $\mathbf{N}$: [S1]
    $$ \mathbf{N} = \frac{\mathbf{\hat{N}}}{\|\mathbf{\hat{N}}\|} $$
    [G] If $\|\mathbf{\hat{N}}\| \approx 0$, $\mathbf{N}$ defaults to an arbitrary normal such as $(0,0,1)$ to prevent division by zero. [G]

3.  **Evaluate SH Basis:**
    Compute the SH basis vector $\mathbf{b}(\mathbf{N})$ for the 2nd-order basis using the normal $\mathbf{N}$ [S1].

4.  **Compute Illumination:**
    Compute the illumination color $\mathbf{I}$ by multiplying the SH coefficients $\mathbf{L}$ with the basis vector $\mathbf{b}(\mathbf{N})$: [S1]
    $$ \mathbf{I} = \mathbf{L} \mathbf{b}(\mathbf{N}) $$
    [G] This is a matrix-vector multiplication where $\mathbf{L}$ is $9 \times 3$ and $\mathbf{b}(\mathbf{N})$ is $9 \times 1$, resulting in a $3 \times 1$ RGB vector. [G]

5.  **Render Color:**
    Compute the final color $\mathbf{C}$ by elementwise multiplying the accumulated albedo $\mathbf{A}$ with the illumination $\mathbf{I}$: [S1]
    $$ \mathbf{C} = \mathbf{A} \odot \mathbf{I} $$
    [S1] This rendering happens in screen space using the accumulated albedo and normals. [S1]

**Formulas**
*   Rendering Equation:
    $$ \mathbf{C}\left (\{\mathbf {x}_i\}_{i=1}^{N_\mathrm {depth}},\textbf {L}\right )= \mathbf {A}\left (\{\mathbf {x}_i\}_{i=1}^{N_\mathrm {depth}}\right )\odot \mathbf {L}\mathbf {b}\left (\mathbf {N}\left (\{\mathbf {x}_i\}_{i=1}^{N_\mathrm {depth}}\right )\right ) $$
    [S1]
*   Normal Extraction:
    $$ \mathbf {N}\left (\{\mathbf {x}_i\}_{i=1}^{N_\mathrm {depth}}\right ) = \frac {\mathbf {\hat {N}}\left (\{\mathbf {x}_i\}_{i=1}^{N_\mathrm {depth}}\right )}{\left \|\mathbf {\hat {N}}\left (\{\mathbf {x}_i\}_{i=1}^{N_\mathrm {depth}}\right )\right \|} $$
    [S1] (Corrected from source typo $\|\mathbf{\hat{N}}\|^2$ to enforce unit normalization as stated in the text.)
*   Unnormalized Normal:
    $$ \mathbf {\hat {N}}\left (\{\mathbf {x}_i\}_{i=1}^{N_\mathrm {depth}}\right ) = \sum _{i=1}^{N_\mathrm {depth}}\left (\frac {\partial }{\partial \mathbf {x}_i}\sigma (\mathbf {x}_i)\right )\odot T(t_i)\alpha (\sigma (\mathbf {x}_i)\delta _i) $$
    [S1]

**Parameters**
*   $\mathbf{L} \in \mathbb{R}^{9 \times 3}$: Per-image learnable SH coefficients for illumination [S1].
*   Order of SH: 2nd-order (9 coefficients) [S1].

**Edge Cases and Pitfalls**
*   **Shadowing:** The model lacks direct shadow generation, which is crucial for outdoor scenes and accurate relighting [S1].
*   **Normal Degeneracy:** If the accumulated density gradient $\mathbf{\hat{N}}$ is near zero, normalization fails [G].
*   **Screen Space Accumulation:** Accumulating albedo and normals in screen space reduces noise and aids convergence compared to per-sample shading [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def sh_basis_2nd(n):
    """
    Computes the 2nd-order Spherical Harmonics basis vector for normal n.
    n: (3,) tensor, normalized surface normal.
    Returns: (9,) tensor.
    """
    x, y, z = n.unbind(dim=0)
    b = torch.zeros(9, device=n.device)
    b[0] = 0.282095
    b[1] = 0.488603 * y
    b[2] = 0.488603 * z
    b[3] = 0.488603 * x
    b[4] = 1.092548 * x * y
    b[5] = 0.315392 * (3 * z**2 - 1)
    b[6] = 1.092548 * y * z
    b[7] = 0.546274 * (x**2 - y**2)
    b[8] = 1.092548 * x * z
    return b

class SHNeRFRenderer:
    def __init__(self, density_net, albedo_net, num_images):
        self.density_net = density_net
        self.albedo_net = albedo_net
        self.L = nn.Parameter(torch.randn(num_images, 9, 3))

    def render(self, rays_o, rays_d, t_near, t_far, num_samples, image_idx):
        """
        Renders a single image given rays and SH coefficients.
        """
        # 1. Sample points along rays
        t_vals = torch.linspace(0., 1., num_samples)
        t_samples = t_near + t_vals * (t_far - t_near)
        points = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_samples.unsqueeze(2)
        
        # 2. Compute density and albedo
        density = self.density_net(points.reshape(-1, 3)).reshape(points.shape[:2])
        albedo = self.albedo_net(points.reshape(-1, 3)).reshape(points.shape[:2], 3)

        # 3. Compute weights
        deltas = torch.cat([t_samples[:, 1:] - t_samples[:, :-1], torch.full((t_samples.shape[0], 1), 1e10, device=t_samples.device)], dim=1)
        alpha = 1.0 - torch.exp(-density * deltas)
        
        # Transmittance T(t_i)
        T = torch.cumprod(1.0 - alpha, dim=1)
        T = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], dim=1)
        
        # Weights w_i = T(t_i) * alpha_i
        weights = T * alpha.unsqueeze(2)

        # 4. Accumulate Albedo A and Unnormalized Normal N_hat
        A = torch.sum(weights * albedo, dim=1)

        # Normal accumulation
        points.requires_grad_(True)
        density.sum().backward(retain_graph=True)
        grad_density = points.grad

        N_hat = torch.sum(grad_density * weights, dim=1)

        # 5. Normalize Normal
        N_norm = torch.norm(N_hat, dim=1, keepdim=True)
        N_norm = torch.clamp(N_norm, min=1e-8)
        N = N_hat / N_norm

        # 6. Compute SH Basis and Illumination
        L_img = self.L[image_idx]
        b_N = torch.stack([sh_basis_2nd(N[i]) for i in range(N.shape[0])], dim=0)
        I = torch.matmul(b_N, L_img.T)

        # 7. Final Color
        C = A * I

        return C
```

## Subtopics

### Shadow Generation Network
An extension that introduces a dedicated shadow model $S$ to handle shadows, which the basic SH model lacks [S1].

### Neural Pre-Integrated Lighting (Neural-PIL)
A sibling method that predicts pre-integrated radiance to approximate the rendering equation without numerical integration [Sibling](13783-neural-pre-integrated-lighting-neural-pil.md).

### StylizedNeRF
A sibling method that uses latent codes for style or identity rather than explicit physical lighting models [Sibling](14882-stylizednerf.md).

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Allows explicit relighting by modifying $\mathbf{L}$ after training [S1]. Screen-space accumulation reduces noise [S1].
*   **Limitations:** Lacks direct shadow generation, making it unsuitable for outdoor scenes without extensions [S1].
*   **When to use:** When explicit relighting is required and shadows are not critical or can be handled by a separate network [S1].
*   **When not to use:** For outdoor scenes requiring realistic shadows [S1].

## Background
Spherical Harmonics NeRF was introduced by V. Rudnev et al. in "NeRF for Outdoor Scene Relighting" (2022) [S1]. It addresses the limitation of standard NeRF, which lacks semantic meaning of scene intrinsics and direct control over lighting [S1]. The method builds on the baseline NeRF architecture [Parent](3065-nerf-hyperparameters.md) by modifying the output space to decouple albedo and geometry from illumination [Parent].

## Sources
[S1] NeRF for Outdoor Scene Relighting, https://doi.org/10.1007/978-3-031-19787-1_35, fetched 2026-10-26

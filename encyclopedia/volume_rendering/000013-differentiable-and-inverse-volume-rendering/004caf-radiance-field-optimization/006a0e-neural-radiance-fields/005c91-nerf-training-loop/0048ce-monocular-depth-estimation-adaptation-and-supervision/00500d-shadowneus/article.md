# ShadowNeuS

Also called: Neural SDF Reconstruction by Shadow Ray Supervision

## Overview
ShadowNeuS reconstructs a neural Signed Distance Field (SDF) of a scene from single-view images under multiple lighting conditions by supervising shadow rays rather than standard camera rays [S1]. It solves the problem that NeRF does not model rays from the scene to the light source, missing shadow information which contains geometry cues via light visibility [S1]. Unlike NeRF which uses multi-view cameras as ray sensors, this method uses a single-view camera and shadow rays to provide supervision, making it applicable to real capture setups with limited views [S1]. It differs from concurrent works by proposing fully differentiable shadow ray supervision that optimizes both the shadow ray samples and the surface point, whereas other methods compute shadows at non-differentiable surface points located by root finding [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Single-view RGB images or binary shadow images captured under multiple known light directions [S1]. For point lights, the light location and intensity are known [S1].
*   **Outputs:** A neural SDF network $f(\mathbf{x})$ representing the scene geometry, and optionally a material network for RGB inputs [S1].

**Data Structures:**
*   **SDF Network:** A Multi-Layer Perceptron (MLP) $f: \mathbb{R}^3 \rightarrow \mathbb{R}$ regressing the signed distance at input 3D position $\mathbf{x}$ [S1].
*   **Material Network:** An MLP $g$ that regresses material properties (diffuse albedo $\rho_d$ and specular coefficients $\mathbf{y}$) given the surface location $\mathbf{x}$ and normal $\mathbf{n}$ [S1].
*   **Light Source Model:** Supports directional lights (uniform direction $\mathbf{l}$ and intensity $L$) and point lights (location $\mathbf{q}$, scalar intensity $L_p$) [S1].

**Numbered Steps:**

1.  **Camera Ray Intersection:** For each camera ray $\mathbf{o}$ with direction $\mathbf{v}$, use ray marching to compute the intersection point $\mathbf{x}$ at the current SDF [S1]. If the camera ray does not intersect the SDF, set it to intersect with the ground plane to bound the scene [S1].
2.  **Differentiable Intersection:** To make the intersection point $\mathbf{x}$ differentiable for backpropagation, apply implicit differentiation [S1]:
    $$ \tilde{\mathbf{x}} = \mathbf{x} - \frac{\mathbf{v}}{\mathbf{n} \cdot \mathbf{v}} f(\mathbf{x}) $$
    where $\mathbf{n} = \nabla_{\mathbf{x}} f(\mathbf{x})$ is the surface normal derived from the SDF network [S1].
3.  **Boundary Detection:** Identify boundary pixels using a surface walk procedure from reference [56] to obtain a pixel subset $\Omega$ (surface boundaries) and a differentiable area ratio $w$ for each boundary pixel [S1]. At surface boundaries, a pixel spans disconnected regions at different depths [S1].
4.  **Shadow Ray Sampling:** Illuminate the scene with a light source (directional or point) [S1]. Sample shadow rays starting at the current surface estimation $\tilde{\mathbf{x}}$ [S1]. The sampled locations are differentiable to the geometry representation [S1].
    *   For **directional lights**, the light direction $\mathbf{l}$ and intensity $L$ are known and uniform [S1].
    *   For **point lights**, calculate the light direction and intensity at point $\mathbf{x}$:
        $$ L = \frac{L_p}{\|\mathbf{q} - \mathbf{x}\|_2^2}, \quad \mathbf{l} = \frac{\mathbf{q} - \mathbf{x}}{\|\mathbf{q} - \mathbf{x}\|_2} $$
        where $L_p$ is the scalar point light intensity and $\mathbf{q}$ is the light location [S1].
5.  **Incoming Radiance Computation:** Compute the incoming irradiance for the shadow ray using volume rendering along the light direction [S1]. The opacity $\alpha_i$ at sample $t_i$ is derived from the SDF using the CDF of the SDF values at adjacent samples $t_i$ and $t_{i+1}$:
    $$ \alpha_i = \max \left( 1 - \frac{\Phi_s(f(\mathbf{x}(t_{i+1})))}{\Phi_s(f(\mathbf{x}(t_i)))}, 0 \right) $$
    where $\Phi_s(x) = (1 + e^{-sx})^{-1}$ is the sigmoid function and $s$ is a learnable scalar [S1].
    
    The estimated radiance at the camera (for camera rays) is:
    $$ C(\mathbf{o}, \mathbf{v}) = \sum_{i=1}^{N} T_i \alpha_i c_i $$
    where $T_i$ is the accumulated transmittance [S1].
    
    The incoming irradiance for a shadow ray is:
    $$ I_{\text{shadow}}(\mathbf{x}, \mathbf{l}) = L \prod_{i=1}^{N} (1 - \alpha_i) $$
    where $L$ is the light intensity [S1].
6.  **Boundary Handling:** For boundary pixels $\mathbf{p} \in \Omega$, locate two intersections $\mathbf{x}_n$ (near) and $\mathbf{x}_f$ (far) at different depths within the pixel [S1]. Compute their incoming radiance $I_{\text{shadow}}(\tilde{\mathbf{x}}_n, \mathbf{l})$ and $I_{\text{shadow}}(\tilde{\mathbf{x}}_f, \mathbf{l})$ [S1]. Average them weighted by the area ratio $w$:
    $$ I_{\text{pixel}} = \begin{cases} I_{\text{shadow}}(\tilde{\mathbf{x}}, \mathbf{l}) & \mathbf{p} \notin \Omega \\ w I_{\text{shadow}}(\tilde{\mathbf{x}}_n, \mathbf{l}) + (1-w) I_{\text{shadow}}(\tilde{\mathbf{x}}_f, \mathbf{l}) & \mathbf{p} \in \Omega \end{cases} $$
    This handles the issue where sampling only one shadow ray at a boundary leads to incorrect gradients due to abrupt depth changes [S1].
7.  **Outgoing Radiance (RGB Only):** For RGB inputs, decompose the incoming radiance using inverse rendering [S1]. Model the non-Lambertian BRDF as a diffuse component $\rho_d$ and a specular component $\rho_s$ [S1]. Regress material properties $(\rho_d, \mathbf{y})$ using MLP $g$ at surface location $\mathbf{x}$ [S1]. The specular component uses spherical Gaussian basis: $\rho_s = \mathbf{y}^T D(\mathbf{h}, \mathbf{n})$, where $\mathbf{h} = \frac{\mathbf{l} - \mathbf{v}}{\|\mathbf{l} - \mathbf{v}\|}$ is the half-vector and $D$ is the specular basis [S1]. The outgoing radiance is:
    $$ C(\mathbf{x}, -\mathbf{v}) = (\rho_d + \rho_s) I_{\text{shadow}}(\mathbf{x}, \mathbf{l}) (\mathbf{l} \cdot \mathbf{n}) $$
    This allows reconstruction without needing explicit shadow segmentation [S1].
8.  **Loss Calculation:**
    *   **Eikonal Loss:** Regularize the network to output valid SDF:
        $$ \mathcal{L}_{\text{eik}} = \frac{1}{M} \sum_{i}^{M} (\|\nabla f(\mathbf{x}_i)\|_2 - 1)^2 $$
    *   **Shadow Loss (Binary Inputs):**
        $$ \mathcal{L}_{\text{shadow}} = \| I_{\text{pixel}} - I_{\text{shadow\_gt}} \|_1 $$
    *   **RGB Loss (RGB Inputs):**
        $$ \mathcal{L}_{\text{rgb}} = \| \widehat{C} - I_{\text{rgb\_gt}} \|_1 $$
    The total loss combines the Eikonal loss with either the shadow or RGB loss depending on the input type [S1].

**Parameters:**
*   **Samples per image:** 256 pixel positions are sampled as supervision signals [S1].
*   **Batch size:** 4 images randomly selected in each batch [S1].
*   **Light sampling:** 100 directional lights and 100 point lights selected randomly on the upper hemisphere [S1].
*   **Training iterations:** 150k [S1].
*   **SDF transition parameter:** A learnable scalar $s$ controlling the transition between volume and surface rendering [S1].

**Pitfalls:**
*   The iterative updating strategy is insufficient to derive correct gradients at surface boundaries with abrupt depth changes [S1].
*   At surface boundaries, a pixel spans disconnected regions at different depths [S1]. Sampling only one shadow ray leads to incorrect gradients [S1]. This is handled by averaging incoming radiance from two intersections (near and far) weighted by the differentiable area ratio $w$ [S1].
*   Camera rays that do not intersect with the SDF are set to intersect with the ground plane to bound the scene [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ShadowNeuS:
    def __init__(self, sdf_net, mat_net, s_init=10.0):
        self.sdf_net = sdf_net
        self.mat_net = mat_net
        self.s = nn.Parameter(torch.tensor(s_init))

    def sigmoid_cdf(self, sdf_val):
        """Phi_s(x) = (1 + exp(-s*x))^-1"""
        return 1.0 / (1.0 + torch.exp(-self.s * sdf_val))

    def compute_alpha(self, sdf_curr, sdf_next):
        """Compute opacity from SDF values at adjacent samples [S1]."""
        cdf_curr = self.sigmoid_cdf(sdf_curr)
        cdf_next = self.sigmoid_cdf(sdf_next)
        ratio = cdf_next / (cdf_curr + 1e-8)
        return torch.clamp(1.0 - ratio, min=0.0)

    def ray_march_sdf(self, ray_o, ray_d, num_samples=256):
        """
        Ray march to find intersection with SDF [S1].
        Returns: intersection_point, sdf_values_at_samples, transmittance
        # Exact marching step size and termination criteria are not given in the sources.
        """
        t = torch.linspace(0.0, 2.0, num_samples, device=ray_o.device)
        x_samples = ray_o.unsqueeze(1) + t.unsqueeze(0).unsqueeze(-1) * ray_d.unsqueeze(1)
        sdf_vals = self.sdf_net(x_samples)
        
        # Find first zero-crossing for intersection
        signs = torch.sign(sdf_vals)
        zero_cross_mask = signs[:-1] != signs[1:]
        # Fallback to last sample if no crossing found
        zero_cross_t = torch.where(zero_cross_mask, t[:-1], t[-1])
        x_intersect = ray_o + zero_cross_t.unsqueeze(-1) * ray_d
        
        # Compute transmittance for volume rendering
        alpha = self.compute_alpha(sdf_vals[:-1], sdf_vals[1:])
        transmittance = torch.cumprod(1.0 - alpha, dim=0)
        return x_intersect, sdf_vals, transmittance

    def implicit_differentiation(self, ray_d, x_intersect):
        """
        Compute differentiable intersection point using implicit differentiation [S1].
        x_tilde = x - (v / (n . v)) * f(x)
        """
        sdf_val = self.sdf_net(x_intersect)
        grad = torch.autograd.grad(sdf_val.sum(), x_intersect, create_graph=True)[0]
        normal = grad / (torch.norm(grad, dim=-1, keepdim=True) + 1e-8)
        dot_nv = torch.sum(normal * ray_d, dim=-1, keepdim=True)
        dot_nv = torch.clamp(dot_nv, min=1e-8)
        x_tilde = x_intersect - (ray_d / dot_nv) * sdf_val
        return x_tilde, normal

    def compute_shadow_irradiance(self, x_start, light_dir, light_intensity, num_samples=256):
        """
        Compute incoming irradiance along shadow ray [S1].
        I_shadow = L * product(1 - alpha_i)
        """
        t = torch.linspace(0.0, 2.0, num_samples, device=x_start.device)
        x_samples = x_start.unsqueeze(1) + t.unsqueeze(0).unsqueeze(-1) * light_dir.unsqueeze(1)
        sdf_vals = self.sdf_net(x_samples)
        alpha = self.compute_alpha(sdf_vals[:-1], sdf_vals[1:])
        transmittance = torch.cumprod(1.0 - alpha, dim=0)
        return light_intensity * transmittance[-1]

    def handle_boundaries(self, x_intersect, ray_d, light_dir, light_intensity, is_boundary, w, x_near, x_far):
        """
        Compute pixel irradiance handling boundaries [S1].
        """
        x_diff, _ = self.implicit_differentiation(ray_d, x_intersect)
        if not is_boundary:
            return self.compute_shadow_irradiance(x_diff, light_dir, light_intensity)
        else:
            x_diff_near, _ = self.implicit_differentiation(ray_d, x_near)
            x_diff_far, _ = self.implicit_differentiation(ray_d, x_far)
            irr_near = self.compute_shadow_irradiance(x_diff_near, light_dir, light_intensity)
            irr_far = self.compute_shadow_irradiance(x_diff_far, light_dir, light_intensity)
            return w * irr_near + (1 - w) * irr_far

    def render_rgb(self, x_intersect, normal, light_dir, light_intensity, view_dir):
        """
        Render RGB using inverse rendering [S1].
        C = (rho_d + rho_s) * I_shadow * (l . n)
        """
        # Material network g regresses (rho_d, y) at x [S1].
        # features = self.sdf_net(x_intersect) # 256-dim
        # rho_d, y = self.mat_net(features, x_intersect, normal)
        rho_d = torch.ones_like(x_intersect[..., :1])
        y = torch.ones_like(x_intersect[..., :1])
        
        # Specular component uses spherical Gaussian basis [S1]
        h = (light_dir - view_dir) / (torch.norm(light_dir - view_dir, dim=-1, keepdim=True) + 1e-8)
        # D(h, n) is the specular basis; simplified to dot product for structure
        rho_s = y * torch.clamp(torch.sum(h * normal, dim=-1, keepdim=True), min=0.0)
        
        # Compute shadow irradiance at surface point
        I_shadow = self.compute_shadow_irradiance(x_intersect, light_dir, light_intensity)
        
        # Diffuse term
        diffuse_term = torch.clamp(torch.sum(light_dir * normal, dim=-1, keepdim=True), min=0.0)
        
        # Final color
        return (rho_d + rho_s) * I_shadow * diffuse_term

    def forward(self, ray_o, ray_d, light_sources, gt_image, is_shadow_input):
        """
        Main training step [S1].
        """
        # 1. Ray March Camera Rays
        x_intersect, sdf_vals, transmittance = self.ray_march_sdf(ray_o, ray_d)
        
        # 2. Implicit Differentiation for Shadow Ray Start
        x_diff, normal = self.implicit_differentiation(ray_d, x_intersect)
        
        # 3. Boundary Detection (Surface Walk) [S1]
        # Surface walk procedure from reference [56] to obtain boundary mask, area ratio w, and near/far intersections [S1].
        # is_boundary, w, x_near, x_far = self.surface_walk(ray_o, ray_d, x_intersect)
        
        # 4. Compute Shadow Irradiance
        # For each light source in batch:
        #   light_dir, light_intensity = self.get_light_params(light_source, x_diff)
        #   I_shadow = self.handle_boundaries(x_diff, ray_d, light_dir, light_intensity, is_boundary, w, x_near, x_far)
        
        # 5. Compute Loss
        # if is_shadow_input:
        #     loss = F.l1_loss(I_shadow, gt_image)
        # else:
        #     C = self.render_rgb(x_diff, normal, light_dir, light_intensity, -ray_d)
        #     loss = F.l1_loss(C, gt_image)
        
        # 6. Eikonal Loss
        # random_points = torch.rand(1000, 3, device=ray_o.device) * 2.0
        # grad = torch.autograd.grad(self.sdf_net(random_points).sum(), random_points)[0]
        # eikonal_loss = torch.mean((torch.norm(grad, dim=-1) - 1.0)**2)
        
        # return loss + eikonal_loss
        pass
```

## Operating characteristics
*   **Time Complexity:** Training takes approximately 24 hours on a single RTX 2080Ti for 150k iterations [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** Evaluated on synthetic datasets (800x800 resolution) and real capture setups [S1]. It significantly improves shape reconstruction compared to previous single-view methods [S1].
*   **Strengths:**
    *   Reconstructs geometry from scratch using shadows, not limited by camera line of sight [S1].
    *   Fully differentiable shadow ray supervision allows optimization of both shadow ray samples and surface points [S1].
    *   Handles RGB inputs without explicit shadow segmentation by modeling material and surface orientation [S1].
*   **Limitations:**
    *   Requires multiple lighting conditions (multiple images with different light directions) [S1].
    *   Assumes a known ground plane to bound the scene [S1].
    *   Iterative updating strategy is insufficient for correct gradients at surface boundaries with abrupt depth changes, requiring the additional boundary handling mechanism [S1].
    *   Does not model transparency or inter-reflections [S1].

## Background
ShadowNeuS was proposed in the paper "ShadowNeuS: Neural SDF Reconstruction by Shadow Ray Supervision" [S1]. It addresses the limitation of NeRF, which models camera rays but not shadow rays (rays from the scene to the light source) [S1]. The method draws inspiration from NeuS [43], adapting its SDF representation and volume rendering with a sigmoid CDF for opacity [S1]. It contrasts with previous works that reconstruct geometry using multi-view stereo and then compute shadows with fixed geometry, or concurrent works that compute shadows at non-differentiable surface points [S1].

## Sources
[S1] ShadowNeuS: Neural SDF Reconstruction by Shadow Ray Supervision, https://doi.org/10.1109/cvpr52729.2023.00025, fetched 2026-10-26

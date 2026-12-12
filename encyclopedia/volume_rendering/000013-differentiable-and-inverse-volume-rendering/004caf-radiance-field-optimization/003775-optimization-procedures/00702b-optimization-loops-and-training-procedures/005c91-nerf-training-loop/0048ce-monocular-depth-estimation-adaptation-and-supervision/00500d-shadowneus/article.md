# ShadowNeuS

Also called: Neural SDF Reconstruction by Shadow Ray Supervision

## Overview
ShadowNeuS reconstructs a neural Signed Distance Field (SDF) of a scene from single-view images under multiple lighting conditions by supervising shadow rays rather than standard camera rays [S1]. It solves the problem that NeRF does not model rays from the scene to the light source, missing shadow information which contains geometry cues via light visibility [S1]. Unlike NeRF which uses multi-view cameras as ray sensors, this method uses a single-view camera and shadow rays to provide supervision, making it applicable to real capture setups with limited views [S1]. It differs from concurrent works by proposing fully differentiable shadow ray supervision that optimizes both the shadow ray samples and the surface point, whereas other methods compute shadows at non-differentiable surface points located by root finding [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Single-view RGB images or binary shadow images captured under multiple known light directions. The camera intrinsics and extrinsics are known. For point lights, the light location and intensity are known. The ground plane position and orientation are assumed known to resolve scale ambiguity [S1].
*   **Outputs:** A neural SDF network $f(\mathbf{x})$ representing the scene geometry, and optionally a material network for RGB inputs.

**Data Structures:**
*   **SDF Network:** A Multi-Layer Perceptron (MLP) $f: \mathbb{R}^3 \rightarrow \mathbb{R}$ regressing the signed distance at input 3D position $\mathbf{x}$. For RGB inputs, it outputs an extra 256-dimensional feature vector [S1].
*   **Material Network:** An MLP $g$ that regresses material properties (diffuse albedo $\rho_d$ and specular coefficients $\mathbf{y}$) given the surface location $\mathbf{x}$ and normal $\mathbf{n}$ [S1].
*   **Light Source Model:** Supports directional lights (uniform direction $\mathbf{l}$ and intensity $L$) and point lights (location $\mathbf{q}$, scalar intensity $L_p$) [S1].

**Parameters:**
*   **Samples per image:** 256 pixel positions are sampled as supervision signals [S1].
*   **Batch size:** 4 images randomly selected in each batch [S1].
*   **Light sampling:** 100 directional lights and 100 point lights selected randomly on the upper hemisphere [S1].
*   **Training iterations:** 150k [S1].
*   **SDF transition parameter:** A learnable scalar $s$ controlling the transition between volume and surface rendering [S1].

**Step-by-Step Method:**

1.  **Camera Ray Intersection:** For each camera ray $\mathbf{o}$ with direction $\mathbf{v}$, use ray marching to compute the intersection point $\mathbf{x}$ at the current SDF. If the camera ray does not intersect the SDF, set it to intersect with the known ground plane to bound the scene [S1].

2.  **Differentiable Intersection:** To make the intersection point $\mathbf{x}$ differentiable for backpropagation, apply implicit differentiation [S1]:
    $$ \tilde{\mathbf{x}} = \mathbf{x} - \frac{\mathbf{v}}{\mathbf{n} \cdot \mathbf{v}} f(\mathbf{x}) $$
    where $\mathbf{n} = \nabla_{\mathbf{x}} f(\mathbf{x})$ is the surface normal derived from the SDF network [S1].

3.  **Boundary Detection:** Identify boundary pixels using a surface walk procedure [S1] to obtain a pixel subset $\Omega$ (surface boundaries) and a differentiable area ratio $w$ for each boundary pixel. At surface boundaries, a pixel spans disconnected regions at different depths [S1].

4.  **Shadow Ray Sampling:** Illuminate the scene with a light source (directional or point). Sample shadow rays starting at the current surface estimation $\tilde{\mathbf{x}}$. The sampled locations are differentiable to the geometry representation [S1].
    *   For **directional lights**, the light direction $\mathbf{l}$ and intensity $L$ are known and uniform [S1].
    *   For **point lights**, calculate the light direction and intensity at point $\mathbf{x}$:
        $$ L = \frac{L_p}{\|\mathbf{q} - \mathbf{x}\|_2^2}, \quad \mathbf{l} = \frac{\mathbf{q} - \mathbf{x}}{\|\mathbf{q} - \mathbf{x}\|_2} $$
        where $L_p$ is the scalar point light intensity and $\mathbf{q}$ is the light location [S1].

5.  **Incoming Radiance Computation:** Compute the incoming irradiance for the shadow ray using volume rendering along the light direction. The opacity $\alpha_i$ at sample $t_i$ is derived from the SDF using the CDF of the SDF values at adjacent samples $t_i$ and $t_{i+1}$:
    $$ \alpha_i = \max \left( 1 - \frac{\Phi_s(f(\mathbf{x}(t_{i+1})))}{\Phi_s(f(\mathbf{x}(t_i)))}, 0 \right) $$
    where $\Phi_s(x) = (1 + e^{-sx})^{-1}$ is the sigmoid function and $s$ is a learnable scalar [S1].
    
    The estimated radiance at the camera (for camera rays) is:
    $$ C(\mathbf{o}, \mathbf{v}) = \sum_{i=1}^{N} T_i \alpha_i c_i $$
    where $T_i$ is the accumulated transmittance [S1].
    
    The incoming irradiance for a shadow ray is:
    $$ I_{\text{shadow}}(\mathbf{x}, \mathbf{l}) = L \prod_{i=1}^{N} (1 - \alpha_i) $$
    where $L$ is the light intensity [S1].

6.  **Boundary Handling:** For boundary pixels $\mathbf{p} \in \Omega$, locate two intersections $\mathbf{x}_n$ (near) and $\mathbf{x}_f$ (far) at different depths within the pixel. Compute their incoming radiance $I_{\text{shadow}}(\tilde{\mathbf{x}}_n, \mathbf{l})$ and $I_{\text{shadow}}(\tilde{\mathbf{x}}_f, \mathbf{l})$. Average them weighted by the area ratio $w$:
    $$ I_{\text{pixel}} = \begin{cases} I_{\text{shadow}}(\tilde{\mathbf{x}}, \mathbf{l}) & \mathbf{p} \notin \Omega \\ w I_{\text{shadow}}(\tilde{\mathbf{x}}_n, \mathbf{l}) + (1-w) I_{\text{shadow}}(\tilde{\mathbf{x}}_f, \mathbf{l}) & \mathbf{p} \in \Omega \end{cases} $$
    This handles the issue where sampling only one shadow ray at a boundary leads to incorrect gradients due to abrupt depth changes [S1].

7.  **Outgoing Radiance (RGB Only):** For RGB inputs, decompose the incoming radiance using inverse rendering. Model the non-Lambertian BRDF as a diffuse component $\rho_d$ and a specular component $\rho_s$. Regress material properties $(\rho_d, \mathbf{y})$ using MLP $g$ at surface location $\mathbf{x}$. The specular component uses spherical Gaussian basis: $\rho_s = \mathbf{y}^T D(\mathbf{h}, \mathbf{n})$, where $\mathbf{h} = \frac{\mathbf{l} - \mathbf{v}}{\|\mathbf{l} - \mathbf{v}\|}$ is the half-vector and $D$ is the specular basis. The outgoing radiance is:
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
        self.ground_plane_normal = torch.tensor([0.0, 1.0, 0.0]) # Example: horizontal ground
        self.ground_plane_dist = 0.0 # Example: z=0

    def sigmoid_cdf(self, sdf_val):
        """Phi_s(x) = (1 + exp(-s*x))^-1"""
        return 1.0 / (1.0 + torch.exp(-self.s * sdf_val))

    def compute_alpha(self, sdf_near, sdf_far):
        """Compute opacity from SDF values at adjacent samples."""
        cdf_near = self.sigmoid_cdf(sdf_near)
        cdf_far = self.sigmoid_cdf(sdf_far)
        # Avoid division by zero or negative alpha
        ratio = cdf_far / cdf_near
        alpha = torch.clamp(1.0 - ratio, min=0.0)
        return alpha

    def ray_march_sdf(self, ray_o, ray_d, num_samples=256):
        """
        Ray march to find intersection with SDF.
        Returns: intersection_point, sdf_values_at_samples, transmittance
        """
        # Simplified ray marching for SDF
        # In practice, this involves stepping along ray_d and querying SDF
        # For implementation completeness, we assume a helper that returns
        # the first zero-crossing or a set of samples near the surface.
        
        # Placeholder for actual ray marching logic which queries sdf_net
        # and finds the zero level set.
        # Returns:
        # x_intersect: (3,) or (B, 3)
        # sdf_samples: (N, 1) SDF values along the ray
        # t_samples: (N,) distances along the ray
        
        # Note: The source describes using ray marching to compute intersection.
        # We assume a standard implementation that returns the intersection point
        # and samples around it for volume rendering.
        pass 

    def implicit_differentiation(self, ray_o, ray_d, x_intersect):
        """
        Compute differentiable intersection point using implicit differentiation.
        x_tilde = x - (v / (n . v)) * f(x)
        """
        # Query SDF and gradient
        sdf_val = self.sdf_net(x_intersect)
        # Compute normal n = grad_x f(x)
        # Using torch.autograd.grad for gradient
        grad = torch.autograd.grad(sdf_val.sum(), x_intersect, create_graph=True)[0]
        normal = grad / (torch.norm(grad, dim=-1, keepdim=True) + 1e-8)
        
        # Dot product n . v
        dot_nv = torch.sum(normal * ray_d, dim=-1, keepdim=True)
        
        # Avoid division by zero
        dot_nv = torch.clamp(dot_nv, min=1e-8)
        
        x_tilde = x_intersect - (ray_d / dot_nv) * sdf_val
        return x_tilde, normal

    def compute_shadow_irradiance(self, x_start, light_dir, light_intensity, num_samples=256):
        """
        Compute incoming irradiance along shadow ray.
        I_shadow = L * product(1 - alpha_i)
        """
        # Sample points along shadow ray starting from x_start in direction light_dir
        # t_samples = linspace(0, max_dist, num_samples)
        # x_samples = x_start + t_samples * light_dir
        
        # Query SDF at x_samples
        # sdf_samples = self.sdf_net(x_samples)
        
        # Compute alpha_i from sdf_samples
        # alpha_i = compute_alpha(sdf_samples[i], sdf_samples[i+1])
        
        # Compute transmittance T_i = product(1 - alpha_j) for j < i
        # Irradiance = light_intensity * T_N (or accumulated product)
        
        # Simplified:
        # alpha = self.compute_alpha(sdf_samples[:-1], sdf_samples[1:])
        # transmittance = torch.cumprod(1 - alpha, dim=0)
        # irradiance = light_intensity * transmittance[-1]
        
        # Note: The exact ray marching for shadow rays is similar to camera rays
        # but starting from the surface point.
        pass

    def handle_boundaries(self, x_intersect, light_dir, light_intensity, is_boundary, w, x_near, x_far):
        """
        Compute pixel irradiance handling boundaries.
        """
        if not is_boundary:
            x_diff = self.implicit_differentiation(ray_o=None, ray_d=None, x_intersect=x_intersect) # Simplified
            # Actually, x_intersect is already the camera ray intersection.
            # We need the differentiable version for the shadow ray start.
            # The source says: "use Cin(bx, l) as the differentiable radiance at intersection x"
            # bx is the result of implicit differentiation on the camera ray intersection.
            x_diff, _ = self.implicit_differentiation(ray_o=None, ray_d=None, x_intersect=x_intersect)
            irradiance = self.compute_shadow_irradiance(x_diff, light_dir, light_intensity)
        else:
            x_diff_near, _ = self.implicit_differentiation(ray_o=None, ray_d=None, x_intersect=x_near)
            x_diff_far, _ = self.implicit_differentiation(ray_o=None, ray_d=None, x_intersect=x_far)
            irr_near = self.compute_shadow_irradiance(x_diff_near, light_dir, light_intensity)
            irr_far = self.compute_shadow_irradiance(x_diff_far, light_dir, light_intensity)
            irradiance = w * irr_near + (1 - w) * irr_far
        return irradiance

    def render_rgb(self, x_intersect, normal, light_dir, light_intensity, view_dir):
        """
        Render RGB using inverse rendering.
        C = (rho_d + rho_s) * I_shadow * (l . n)
        """
        # Regress material properties
        # features = self.sdf_net(x_intersect) # Get 256-dim feature
        # rho_d, y = self.mat_net(features, x_intersect, normal)
        
        # Compute specular
        # h = (light_dir - view_dir) / norm(light_dir - view_dir)
        # rho_s = y^T D(h, normal)
        
        # Compute shadow irradiance at x_intersect
        # I_shadow = self.compute_shadow_irradiance(x_intersect, light_dir, light_intensity)
        
        # Diffuse term
        # diffuse_term = rho_d * (light_dir . normal)
        
        # Final color
        # C = (rho_d + rho_s) * I_shadow * (light_dir . normal)
        pass

    def forward(self, ray_o, ray_d, light_sources, gt_image, is_shadow_input):
        """
        Main training step.
        """
        # 1. Ray March Camera Rays
        # x_intersect, sdf_samples, t_samples = self.ray_march_sdf(ray_o, ray_d)
        
        # 2. Implicit Differentiation for Shadow Ray Start
        # x_diff, normal = self.implicit_differentiation(ray_o, ray_d, x_intersect)
        
        # 3. Boundary Detection (Surface Walk)
        # is_boundary, w, x_near, x_far = self.surface_walk(ray_o, ray_d, x_intersect)
        
        # 4. Compute Shadow Irradiance
        # For each light source in batch:
        #   light_dir, light_intensity = self.get_light_params(light_source, x_diff)
        #   I_shadow = self.handle_boundaries(x_diff, light_dir, light_intensity, is_boundary, w, x_near, x_far)
        
        # 5. Compute Loss
        # if is_shadow_input:
        #     loss = L1(I_shadow, gt_image)
        # else:
        #     C = self.render_rgb(x_diff, normal, light_dir, light_intensity, -ray_d)
        #     loss = L1(C, gt_image)
        
        # 6. Eikonal Loss
        # random_points = sample_random_points()
        # grad = torch.autograd.grad(self.sdf_net(random_points).sum(), random_points)[0]
        # eikonal_loss = mean((norm(grad) - 1)^2)
        
        # return loss + eikonal_loss
        pass
```

## Operating characteristics
*   **Time Complexity:** Training takes approximately 24 hours on a single RTX 2080Ti for 150k iterations [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Evaluated on synthetic datasets (800x800 resolution) and real capture setups [S1]. It significantly improves shape reconstruction compared to previous single-view methods [S1].
*   **Strengths:**
    *   Reconstructs geometry from scratch using shadows, not limited by camera line of sight [S1].
    *   Fully differentiable shadow ray supervision allows optimization of both shadow ray samples and surface points [S1].
    *   Handles RGB inputs without explicit shadow segmentation by modeling material and surface orientation [S1].
*   **Limitations:**
    *   Requires multiple lighting conditions (multiple images with different light directions) [S1].
    *   Assumes a known ground plane to bound the scene and resolve scale ambiguity [S1].
    *   Iterative updating strategy is insufficient for correct gradients at surface boundaries with abrupt depth changes, requiring the additional boundary handling mechanism [S1].
    *   Does not model transparency or inter-reflections [S1].

## Background
ShadowNeuS was proposed in the paper "ShadowNeuS: Neural SDF Reconstruction by Shadow Ray Supervision" [S1]. It addresses the limitation of NeRF, which models camera rays but not shadow rays (rays from the scene to the light source) [S1]. The method draws inspiration from NeuS, which uses an SDF representation and volume rendering with a sigmoid CDF for opacity [S1]. It contrasts with previous works that reconstruct geometry using multi-view stereo and then compute shadows with fixed geometry, or concurrent works that compute shadows at non-differentiable surface points [S1].

## Sources
[S1] ShadowNeuS: Neural SDF Reconstruction by Shadow Ray Supervision, https://doi.org/10.1109/cvpr52729.2023.00025, fetched 2026-10-26

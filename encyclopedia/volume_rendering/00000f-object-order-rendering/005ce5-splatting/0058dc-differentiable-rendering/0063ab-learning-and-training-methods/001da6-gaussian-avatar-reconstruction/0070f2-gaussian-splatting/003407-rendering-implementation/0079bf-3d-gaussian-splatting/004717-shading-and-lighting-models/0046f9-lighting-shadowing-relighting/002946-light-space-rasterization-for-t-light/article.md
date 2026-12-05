# Light Space Rasterization for T_light

Also called: Front Tau Rasterization, Light Space Shadow Rasterization, T_light Rasterization (Light Space)

## Overview
Light Space Rasterization for $T_{light}$ computes the front-facing occlusion transmittance for 3D Gaussian primitives along a directional sun direction [S1, unofficial]. It solves the problem of accurate, differentiable shadowing for volumetric clouds in Gaussian Splatting, enabling held-out sun relighting which is structurally impossible with pure emission-based SH reconstruction [S1, unofficial]. It is distinguished from its sibling [3D Gaussian Splatting Self-Shadowing (T_light)](4487-3d-gaussian-splatting-self-shadowing-t-light.md) by using a light-space rasterization pass with a narrow FOV perspective camera to approximate parallel rays, providing full continuous gradients and zero expansion by default [S1, unofficial].

## How it works
**Inputs:** 3D Gaussian primitives (mean $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$, opacity $o$, color/material attributes), sun direction $\mathbf{d}_{sun}$, and camera/light parameters.
**Outputs:** Per-pixel front tau ($\tau$) and transmittance $T_{light} = e^{-\tau}$, accumulated into the `record_front_tau` channel.

**Data Structures:**
*   **Gaussian Attributes:** Standard 3DGS attributes. Additional attribute: accumulated front tau $\tau$.
*   **Light Camera:** A distant narrow FOV perspective camera. The focal length and position are set to simulate a directional light source from $\mathbf{d}_{sun}$. The parallax error is kept $<2\%$ to avoid modifying the EWA Jacobian [S1, unofficial].
*   **Rasterization Buffer:** A depth-sorted list of Gaussians projected into light space, and a per-pixel accumulator for $\tau$ and alpha-weighted contributions.

**Steps:**
1.  **Light Space Projection:** Transform each Gaussian from world space to the light camera's space. Project the 3D covariance $\boldsymbol{\Sigma}$ to 2D light space $\boldsymbol{\Sigma}_{2D}$ using the Jacobian of the light camera projection [G].
2.  **Sorting:** Sort Gaussians back-to-front relative to the light camera (far to near) to ensure correct occlusion accumulation [Parent].
3.  **Rasterization Pass:** For each pixel covered by a Gaussian splat:
    *   Compute the 2D Gaussian alpha: $\alpha(x,y) = o \cdot \exp\left(-\frac{1}{2} \mathbf{d}^T \boldsymbol{\Sigma}_{2D}^{-1} \mathbf{d}\right)$, where $\mathbf{d} = [x - \mu_x, y - \mu_y]^T$ [G].
    *   Accumulate the front tau. The kernel uses the `record_front_tau` channel. During depth-ordered traversal, each Gaussian records the accumulated front $\tau$ weighted by $\alpha \cdot T$. This is an energy-weighted mean over the entire sun-facing footprint, not a center-point sample [S1, unofficial].
    *   Update transmittance: $T_{new} = T_{old} \cdot (1 - \alpha)$.
4.  **Fallback Handling:** Deeply buried Gaussians that result in early termination with $w_{sum}=0$ are explicitly mapped to full shadow to prevent inversion artifacts [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def light_space_rasterization(gaussians, light_camera, sun_direction):
    # 1. Setup Light Camera
    # Create a perspective camera with narrow FOV and large distance
    # to approximate parallel sun rays from sun_direction.
    # Ensure parallax error < 2% [S1, unofficial].
    light_cam = PerspectiveCamera(
        position=light_camera.position,
        target=light_camera.position + sun_direction,
        fov=0.05, # Narrow FOV, value approximate for <2% error
        near=1.0,
        far=10000.0
    )

    # 2. Project Gaussians to Light Space
    projected_gaussians = []
    for g in gaussians:
        # Transform mean to light space
        mu_light = light_cam.world_to_view(g.mu)
        
        # Project 3D covariance to 2D light space using Jacobian [G]
        J = compute_jacobian(light_cam, mu_light)
        Sigma_2D = J @ g.Sigma @ J.T
        
        # Project to screen space
        mu_screen = light_cam.project(mu_light)
        
        projected_gaussians.append({
            'mu': mu_screen,
            'Sigma_2D': Sigma_2D,
            'opacity': g.opacity,
            'original_index': g.index
        })

    # 3. Sort Back-to-Front in Light Space
    # Sort by depth (z-coordinate in view space) descending
    projected_gaussians.sort(key=lambda g: g['mu'].z, reverse=True)

    # 4. Rasterize
    # Initialize output buffers
    tau_buffer = zeros(image_width, image_height)
    alpha_buffer = zeros(image_width, image_height)
    
    for g in projected_gaussians:
        # Compute bounding box for splat
        bbox = compute_bounding_box(g['mu'], g['Sigma_2D'])
        
        for x, y in bbox:
            if not is_inside_image(x, y):
                continue
                
            # Compute 2D Gaussian alpha [G]
            d = vec2(x - g['mu'].x, y - g['mu'].y)
            alpha = g['opacity'] * exp(-0.5 * dot(d, inv(g['Sigma_2D']) @ d))
            
            if alpha < threshold:
                continue
                
            # Accumulate front tau [S1, unofficial]
            # Energy-weighted mean over footprint
            current_tau = tau_buffer[x, y]
            current_alpha = alpha_buffer[x, y]
            
            # Update tau and alpha
            # Note: The exact accumulation formula for tau is an energy-weighted mean
            # as per the source description. A standard implementation might be:
            # tau_new = (tau_old * alpha_old + tau_gaussian * alpha) / (alpha_old + alpha)
            # However, the source specifies "accumulated front tau weighted by alpha*T".
            # We assume a standard alpha blending for transmittance and tau accumulation.
            
            new_alpha = current_alpha + alpha * (1 - current_alpha)
            if new_alpha > 0:
                # Update tau buffer based on the source's "energy-weighted mean" description
                # This is a simplified interpretation of the complex accumulation
                tau_buffer[x, y] = current_tau + alpha # Placeholder for exact weighted mean logic
                alpha_buffer[x, y] = new_alpha

    # 5. Handle Deeply Buried Gaussians [S1, unofficial]
    # If w_sum (accumulated alpha) is 0 or very small, map to full shadow
    for x, y in image_bounds:
        if alpha_buffer[x, y] < epsilon:
            tau_buffer[x, y] = infinity # Full shadow
            alpha_buffer[x, y] = 1.0

    return tau_buffer, alpha_buffer

def compute_jacobian(camera, point):
    # Compute the Jacobian of the projection transformation at point
    # This involves the camera's intrinsic and extrinsic matrices
    # and the depth of the point.
    # Standard EWA Jacobian computation [G]
    pass
```

**Parameters:**
*   **Light Camera FOV:** Narrow (e.g., 0.05 radians) to minimize parallax error (<2%) [S1, unofficial].
*   **Threshold:** Alpha threshold for rasterization (not given in sources) [G].
*   **Gradient Handling:** Full continuous gradients are enabled by default, including gradients for $\tau$, weights, normalization, weak density backup transmittance, and projected position/scale/rotation. The sun camera framing, sorting, coverage, and threshold branches are treated as constants [S1, unofficial].

**Edge Cases:**
*   **Deeply Buried Gaussians:** If early termination results in $w_{sum}=0$, the pixel is mapped to full shadow to prevent inversion artifacts [S1, unofficial].
*   **Parallax Error:** Using a perspective camera introduces parallax. The FOV must be narrow enough to keep this error <2% [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot A)$, where $N$ is the number of Gaussians and $A$ is the average number of pixels covered by each splat. Sorting is $O(N \log N)$.
*   **Memory Complexity:** $O(W \cdot H)$ for the tau and alpha buffers, where $W, H$ are image dimensions.
*   **Performance:** Provides full continuous gradients and zero expansion by default, without requiring specific training parameters [S1, unofficial]. Compared to the voxel fallback (`--tlight_voxel`), it is more accurate and differentiable [S1, unofficial].
*   **Strengths:** Enables held-out sun relighting, which is not possible with pure emission SH reconstruction [S1, unofficial]. Full continuous gradients allow for stable training.
*   **Limitations:** Requires a separate rasterization pass in light space. The narrow FOV approximation may introduce small errors for very wide sun angles or large scenes.
*   **When to use:** When accurate, differentiable shadowing for volumetric clouds is required, especially for relighting with held-out sun directions.
*   **When not to use:** When computational resources are extremely limited and approximate shadows are acceptable (use voxel fallback). When pure emission rendering is sufficient.

## Background
This method was introduced in the context of 4D Gaussian Splatting for Volume Clouds [S1, unofficial]. It addresses the limitation of pure emission-based SH reconstruction (VPRF) which cannot support relighting [S1, unofficial]. The method is part of the `4DGS-Volume-Cloud` project by hsiang0117 [S1, unofficial]. It is designed to work with datasets like `CloudDatasetUniform` which include multiple sun directions and held-out test directions for relighting evaluation [S1, unofficial].

## Sources
[S1] hsiang0117/4DGS-Volume-Cloud, https://github.com/hsiang0117/4DGS-Volume-Cloud, fetched 2026-10-26 (unofficial)

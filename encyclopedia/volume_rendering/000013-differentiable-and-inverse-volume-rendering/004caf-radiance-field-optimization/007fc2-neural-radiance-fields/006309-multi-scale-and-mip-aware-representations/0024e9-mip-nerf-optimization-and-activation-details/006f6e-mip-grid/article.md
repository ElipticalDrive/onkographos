# Mip-Grid

Also called: Mip-TensoRF, Mip-K-Planes

## Overview
Mip-Grid is a method for integrating anti-aliasing techniques into grid-based radiance field representations, mitigating aliasing artifacts that occur when rendering scenes at varying camera distances or resolutions [S1]. Unlike methods that store distinct grids for each scale or rely on heavy multisampling, Mip-Grid generates multi-scale grid representations from a single shared base grid using learnable depth-wise convolutions, allowing features to vary with camera distance while maintaining fast training times and minimal storage overhead [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A shared single-scale grid representation (density $G_\sigma$ and appearance $G_c$), camera parameters (ray origin, direction, and pixel dimensions), and a scale-aware coordinate $s$ [S1].
*   **Outputs:** Density $\sigma$ and color $c$ for each sampled point along a ray, derived from the generated multi-scale grids [S1].

**Data Structures and Layouts:**
The method modifies standard grid-based representations (such as TensoRF or K-Planes) by adding a scale dimension $S$ to the grids [S1].
*   **Multi-scale Density Grid:** $\tilde{G}_\sigma \in \mathbb{R}^{H \times W \times L \times S \times C_\sigma}$ [S1].
*   **Multi-scale Appearance Grid:** $\tilde{G}_c \in \mathbb{R}^{H \times W \times L \times S \times C_c}$ [S1].
    *   $H, W, L$: Spatial resolutions along axes $X, Y, Z$ [S1].
    *   $S$: Number of generated scales [S1].
    *   $C_\sigma, C_c$: Number of density and appearance feature channels [S1].
*   **Convolution Kernels:** Learnable filters applied to the base grid factors [S1].
    *   For **Mip-TensoRF** (VM factorization):
        *   Vector filters: $k_{i,v_X}^v \in \mathbb{R}^{K \times R}$ for vector $v_r^X$ [S1].
        *   Matrix rank filters: $k_{i,r}^{M_{YZ}} \in \mathbb{R}^K$ for rank $r$ of matrix $M_r^{YZ}$ [S1].
        *   Matrix filters: $k_{i,M_{YZ}} \in \mathbb{R}^{K \times K \times R}$ for matrix $M_r^{YZ}$ [S1].
        *   Separate kernels exist for each rank, axis, and scale $i$ [S1].
    *   For **Mip-K-Planes** (Plane factorization):
        *   Plane filters: $k_i^{YZ} \in \mathbb{R}^{1 \times K \times K \times R}$, $k_i^{XZ} \in \mathbb{R}^{K \times 1 \times K \times R}$, $k_i^{XY} \in \mathbb{R}^{K \times K \times 1 \times R}$ [S1].
    *   $K$: Kernel size [S1].
    *   $R$: Tensor rank [S1].

**Numbered Steps:**
1.  **Initialize Shared Grids:** Train the base single-scale grids $G_\sigma$ and $G_c$ (or their factorized components) using standard grid-based NeRF optimization [S1].
2.  **Generate Multi-Scale Grids:** Apply learnable depth-wise convolutions to the shared grid factors to generate $S$ scales of multi-scale grids during the rendering process to minimize storage costs [S1].
    *   For **Mip-TensoRF**, the $i$-th scale of the multi-scale grid $\tilde{G}_i$ is computed as:
        $$ \tilde{G}_i = \sum_{r=1}^{R} \left( (v_r^X * k_{i,v_X}^v) \circ (M_r^{YZ} * k_{i,r}^{M_{YZ}}) + (v_r^Y * k_{i,v_Y}^v) \circ (M_r^{XZ} * k_{i,r}^{M_{XZ}}) + (v_r^Z * k_{i,v_Z}^v) \circ (M_r^{XY} * k_{i,r}^{M_{XY}}) \right) $$
        Where $*$ denotes convolution, $\circ$ denotes tensor product, and $k$ are the learnable depth-wise convolution filters [S1].
    *   For **Mip-K-Planes**, the $i$-th scale $\tilde{G}_{ik}$ is computed as:
        $$ \tilde{G}_{ik} = (M^{YZ} * k_i^{YZ}) \odot (M^{XZ} * k_i^{XZ}) \odot (M^{XY} * k_i^{XY}) $$
        Where $\odot$ is broadcast element-wise multiplication [S1].
3.  **Compute Scale-Aware Coordinate:** Calculate the scale coordinate $s$ based on the camera and ray properties [S1].
    *   **Discrete Scale Coordinate:** Defined as the mean of the pixel width and height in world coordinates scaled by $2/\sqrt{12}$ [S1]. This value is unique for each image scale and used for all sampled points within that image [S1].
    *   **Continuous Scale Coordinate:** The discrete scale coordinate scaled by the distance from the ray origin to the sampled point [S1]. This provides distinct scale values for each point, allowing smooth interpolation across broader ranges of scales [S1].
    *   **2-Dimensional Scale Coordinate:** Consists of the continuous scale coordinate and the distance from the ray origin to the sampled point [S1].
4.  **Feature Extraction:** Interpolate features from the generated multi-scale grids $\tilde{G}_\sigma$ and $\tilde{G}_c$ using the scale-aware coordinate $s$ and the spatial coordinate $x$ [S1].
    *   Features are extracted from each of the $S$ scales independently [S1].
    *   The feature sets from all scales are averaged to produce the final features [S1].
5.  **Decode Density and Color:**
    *   Density: $\sigma = f_\sigma(x, s; \tilde{G}_\sigma)$ [S1].
    *   Color: $c = f_c(x, s, d; \theta, \tilde{G}_c)$ [S1].
    *   Where $d$ is the viewing direction and $\theta$ are MLP parameters [S1].
6.  **Volume Rendering:** Perform differentiable volume rendering using the computed $\sigma$ and $c$ to generate the final pixel color [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mip_grid_render(ray_origin, ray_direction, pixel_width, pixel_height, 
                    base_grid_factors, kernels, scale_coord_type, num_samples):
    """
    Renders a single ray using Mip-Grid with differentiable volume rendering.
    """
    # 1. Compute base scale coordinate from pixel dimensions
    base_scale = (pixel_width + pixel_height) / 2.0 * (2.0 / (12.0 ** 0.5))
    
    # 2. Standard uniform sampling along the ray
    t_near, t_far = 0.0, 1.0
    t_vals = t_near + (t_far - t_near) * (torch.arange(num_samples) + 0.5) / num_samples
    x_vals = ray_origin + t_vals.unsqueeze(1) * ray_direction
    
    # 3. Initialize volume rendering accumulators
    T = 1.0
    accumulated_color = torch.zeros(3)
    
    # 4. Iterate over samples and accumulate color
    for i in range(num_samples):
        t = t_vals[i]
        x = x_vals[i]
        
        # Compute scale-aware coordinate s
        if scale_coord_type == 'discrete':
            s = base_scale
        elif scale_coord_type == 'continuous':
            s = base_scale * t
        elif scale_coord_type == '2d':
            s = (base_scale * t, t)
        else:
            s = base_scale
            
        # Generate multi-scale grid features by applying depth-wise convolutions
        scale_features = []
        for k_idx in range(len(kernels)):
            # Apply convolutions to base factors to generate i-th scale grid
            convolved_grid = apply_conv_to_factors(base_grid_factors, kernels[k_idx])
            # Interpolate features from the generated multi-scale grid at (x, s)
            feat = trilinear_interpolate(convolved_grid, x, s)
            scale_features.append(feat)
            
        # Average feature sets from all S scales
        avg_feat = sum(scale_features) / len(scale_features)
        
        # Decode density and color
        sigma = decode_density(avg_feat)
        color = decode_color(avg_feat, ray_direction)
        
        # Differentiable volume rendering accumulation
        delta = t_vals[i] - (t_vals[i-1] if i > 0 else t_near)
        alpha = 1.0 - torch.exp(-sigma * delta)
        accumulated_color = accumulated_color + alpha * T * color
        T = T * (1.0 - alpha)
        
        if T < 1e-4:
            break
            
    return accumulated_color

def apply_conv_to_factors(base_factors, kernel):
    """
    Applies depth-wise convolutions to base grid factors to generate one scale.
    For Mip-TensoRF: convolves vectors/matrices, then tensor products and sums.
    For Mip-K-Planes: convolves planes, then broadcast element-wise multiplies.
    Returns the resulting multi-scale grid tensor.
    """
    # Implementation follows Eq 4 for TensoRF and Eq 6 for K-Planes
    # Not given in the sources for exact tensor operation order, but structure follows evidence.
    return base_factors

def trilinear_interpolate(grid, x, s):
    """
    Interpolates features from grid at spatial x and scale s.
    Grid shape: (H, W, L, S, C). Interpolates spatially at x, then across S at s.
    """
    # Standard trilinear/bilinear interpolation extended to scale dimension
    return grid

def decode_density(features):
    """Applies non-linear activation to density features."""
    return torch.relu(features)

def decode_color(features, direction):
    """Passes features and direction through MLP to generate RGB."""
    return torch.sigmoid(features)
```

**Parameters and Typical Values:**
*   **Kernel Size ($K$):** 3 [S1].
*   **Number of Scales ($S$):** 4 [S1].
*   **Training Iterations:**
    *   Mip-TensoRF: 40k iterations on multi-scale Blender dataset, 25k on multi-scale LLFF dataset [S1].
    *   Mip-K-Planes: 30k iterations [S1].
*   **Kernel Training Start:**
    *   Mip-TensoRF: Kernel training begins after grid upsampling is completed [S1].
    *   Mip-K-Planes: Kernels are optimized from the beginning [S1].
*   **Loss Scaling:** Pixel loss is scaled following mip-NeRF to account for scale differences [S1].

**Edge Cases and Pitfalls:**
*   **Overfitting to Scales:** Using only the discrete scale coordinate can lead to overfitting to the specific scales present in the training dataset, making it difficult to render images at unseen scales [S1]. The continuous scale coordinate mitigates this by providing distinct scale values for each sampled point, enabling smoother interpolation across a broader range of scales [S1].
*   **Storage Complexity:** While Mip-Grid avoids the dramatic increase in space complexity associated with storing distinct grids for each scale, it still introduces additional parameters for the convolution kernels [S1].

## Operating characteristics
*   **Time Complexity:** Rendering involves generating multi-scale grids via convolutions and interpolating from $S$ scales [S1]. The convolutions operate on reduced dimensions (1D or 2D instead of 3D), minimizing computational costs compared to full 3D convolutions [S1].
*   **Memory Complexity:** Uses a single shared base grid plus learnable kernels [S1]. This avoids the storage overhead of maintaining distinct grids for each scale, which would dramatically increase space complexity [S1].
*   **Performance:**
    *   **Mip-TensoRF on Full Res Blender:** PSNR 34.77, SSIM 0.9786, LPIPS 0.0168 [S1].
    *   **Training Time:** Not given in the sources.
*   **Strengths:**
    *   Mitigates aliasing artifacts effectively [S1].
    *   Fast training time compared to MLP-based methods like mip-NeRF [S1].
    *   Easily integrated into existing grid-based methods (TensoRF, K-Planes) with minimal modifications [S1].
    *   Single-sampling approach, unlike Zip-NeRF which requires ~50 samplings [S1].
*   **Limitations:**
    *   Requires careful tuning of scale coordinates to avoid overfitting [S1].
    *   Performance depends on the quality of the learned convolution kernels [S1].
*   **When to Use:** Use when anti-aliasing is critical for grid-based NeRFs and fast training is desired, especially when dealing with multi-scale datasets or varying camera distances [S1].
*   **When Not to Use:** Avoid if storage for kernels is prohibitive (though it is low) or if the scene does not exhibit significant aliasing issues at the target resolutions [S1].

## Background
Mip-Grid was introduced in the paper "Mip-Grid: Anti-aliased Grid Representations for Neural Radiance Fields" [S1]. It builds upon the concept of mipmapping in computer graphics to address aliasing in grid representations [S1]. The method was developed to combine the anti-aliasing benefits of mip-NeRF with the fast training speeds of grid-based methods like TensoRF and K-Planes [S1]. It was tested on multi-scale Blender and LLFF datasets, demonstrating superior performance over original grid-based methods and competitive performance with mip-NeRF [S1].

## Sources
[S1] Mip-Grid: Anti-aliased Grid Representations for Neural Radiance Fields, https://arxiv.org/abs/2402.14196v1, fetched 2026-10-27

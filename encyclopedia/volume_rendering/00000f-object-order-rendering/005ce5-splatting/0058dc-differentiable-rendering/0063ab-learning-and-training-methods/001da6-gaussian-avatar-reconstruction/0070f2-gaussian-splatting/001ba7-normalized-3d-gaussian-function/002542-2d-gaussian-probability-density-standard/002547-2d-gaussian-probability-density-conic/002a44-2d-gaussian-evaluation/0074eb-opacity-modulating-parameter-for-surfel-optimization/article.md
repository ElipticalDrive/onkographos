# Opacity Modulating Parameter for Surfel Optimization

Also called: translucent-to-opaque surfel evolution

## Overview
This method solves the non-differentiability of optimizing opaque surfel geometry directly from image color loss by introducing a gradual opacity modulation parameter $w_i$ that evolves translucent surfels into opaque ones [S1]. It differs from standard 2D Gaussian Evaluation by using $w_i$ to control the transition from a soft Gaussian profile to a hard-edged circular disc, enabling gradient flow through semi-transparent regions during early training [S1].

## How it works
**Inputs:**
- Surfel geometry parameters (position, rotation, scale, color) initialized from SfM points [S1].
- Initial opacity modulating parameter $w_i = 0.1$ for all surfels [S1].
- Training views for optimization [S1].

**Outputs:**
- Optimized surfel geometry parameters [S1].
- Final opacity modulating parameters $w_i$ (set to 255 at termination) [S1].

**Data Structures:**
- **Surfel $S_i$**: Contains position $\mathbf{p}_i$, rotation matrix $\mathbf{R}_i$, scale $\mathbf{s}_i$, color $\mathbf{c}_i$, and opacity modulating parameter $w_i$ [S1].
- **Local Coordinates**: For a surfel, points $(x, y)$ are defined on the XY-plane in its local coordinate system [S1].

**Formulas:**
The opacity $\alpha_i(x, y)$ for a point $(x, y)$ on a surfel is defined as [S1]:
$$
\alpha_i(x, y) = \min(1, w_i G(x, y))
$$
where the Gaussian term is [S1]:
$$
G(x, y) = \exp\left(-\frac{x^2 + y^2}{2}\right)
$$
The opacity is clamped to 0 when [S1]:
$$
\min(\alpha_i(x, y), G(x, y)) < 1/255
$$
The loss function used for optimization is [S1]:
$$
\mathcal{L}_{rgb} = (1 - \lambda)\mathcal{L}_1 + \lambda\mathcal{L}_{D-SSIM}
$$
where $\lambda = 0.2$ [S1]. $\mathcal{L}_1$ is the L1 loss and $\mathcal{L}_{D-SSIM}$ is the D-SSIM loss [S1].

**Parameters:**
- $w_i$: Opacity modulating parameter, range $[0, 255]$ [S1].
- $w_i < 1$: Surfel behaves as a 2D Gaussian [S1].
- $w_i = 255$: Surfel becomes a uniform circular disc with radius $r = \sqrt{2 \log(255)} \approx 3.3$ where opacity is 1, and 0 outside [S1].
- Supersampling factor: $4\times$ used when $w_i > 30$ for all surfels [S1].
- Pruning thresholds: $S_{thresh} = 16$ for real scenes, $S_{thresh} = 4$ for synthetic scenes [S1].

**Numbered Steps:**

1. **Initialization**: Initialize surfel positions and colors from SfM points. Set scaling to the distance to the nearest neighbor. Generate random rotations. Set initial $w_i = 0.1$ for all surfels [S1].
2. **Early Optimization ($w_i < 30$)**: Perform tile-based sorting of surfels based on center depth, similar to 3DGS. Render surfels using $\alpha$-blending with the current $w_i$. Compute loss $\mathcal{L}_{rgb}$ and backpropagate gradients to update geometry and $w_i$. Apply densification and pruning strategies from [Yu et al. 2024a] for the first 10K iterations [S1].
3. **Transition Phase ($w_i \ge 30$)**: Once all surfels have $w_i > 30$, enable $4\times$ supersampling to obtain more gradients in semi-transparent regions and achieve anti-aliasing. Perform tile-based sorting as before. For each pixel, compute accurate pixel-level depths for all surfels covering it. Select the surfel with the minimum depth (frontmost) for the first blending computation. Do not adjust the blending order of the remaining surfels; use the tile-based order for subsequent blending. This approximates accurate $\alpha$-blending while reducing time and memory overhead [S1].
4. **Surfel Optimization Schedule**: At iteration 10K, discard surfels with $w_i < 0.8$ (record their positions for subsequent 3D Gaussian initialization), increase $w_i$ of remaining surfels to no smaller than 30, keep $w_i$ from optimization, and disable densification and pruning. At iteration 18K, increase $w_i$ of each surfel to no smaller than 60. At iteration 19K, increase $w_i$ of each surfel to no smaller than 90. At iteration 20K, set $w_i = 255$ for all surfels and terminate surfel geometry optimization [S1].
5. **Surfel Pruning (after 15K iterations)**: Disable densification. For each surfel $S_i$ and each training view $j$, compute $N_{i,j}$, the number of pixels where $S_i$ is the frontmost surfel covering them. Compute the covering score $S_i = \max_{j} N_{i,j}$, where $J$ is the number of training views. Prune all surfels with $S_i < S_{thresh}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def opacity_modulating_parameter_for_surfel_optimization(surfels, training_views, scene_type, num_iterations=20000):
    # Initialization [S1]
    for surfel in surfels:
        surfel.w_i = 0.1
        # Initialize position, color from SfM points [S1]
        # Initialize scale to distance to nearest neighbor [S1]
        # Initialize rotation randomly [S1]

    lambda_loss = 0.2
    for iteration in range(1, num_iterations + 1):
        # Schedule adjustments [S1]
        if iteration == 10000:
            new_surfels = []
            for surfel in surfels:
                if surfel.w_i < 0.8:
                    # Record position for 3D Gaussian initialization [S1]
                    pass
                else:
                    surfel.w_i = max(surfel.w_i, 30)
                    new_surfels.append(surfel)
            surfels = new_surfels
            # Disable densification and pruning [S1]
        elif iteration == 18000:
            for surfel in surfels:
                surfel.w_i = max(surfel.w_i, 60)
        elif iteration == 19000:
            for surfel in surfels:
                surfel.w_i = max(surfel.w_i, 90)
        elif iteration == 20000:
            for surfel in surfels:
                surfel.w_i = 255
            break

        # Pruning after 15K iterations [S1]
        if iteration > 15000:
            # Disable densification [S1]
            for surfel in surfels:
                max_pixels = 0
                for view in training_views:
                    # Compute N_{i,j}: pixels where surfel is frontmost [S1]
                    # Implementation requires projecting surfel, checking coverage, 
                    # and comparing depth against other surfels at each pixel [G]
                    n_ij = 0
                    if n_ij > max_pixels:
                        max_pixels = n_ij
                surfel.covering_score = max_pixels
            thresh = 16 if scene_type == "real" else 4
            surfels = [s for s in surfels if s.covering_score >= thresh]

        # Rendering loop [S1]
        all_w_i_above_30 = all(s.w_i > 30 for s in surfels)
        for view in training_views:
            # Supersampling when all w_i > 30 [S1]
            if all_w_i_above_30:
                view = supersample_view(view, factor=4)

            # Tile-based sorting by center depth [S1]
            sorted_surfels = sorted(surfels, key=lambda s: s.projected_center_depth(view))

            # Blending [S1]
            rendered_image = zeros_like(view.gt_image)
            for pixel in view.pixels:
                covering = [s for s in sorted_surfels if s.cover_pixel(pixel)]
                if not covering:
                    continue
                if all_w_i_above_30:
                    # Compute accurate pixel-level depths for covering surfels [S1]
                    depths = [s.compute_depth_at_pixel(pixel) for s in covering]
                    frontmost_idx = depths.index(min(depths))
                    frontmost = covering[frontmost_idx]
                    # Blend frontmost first [S1]
                    alpha = min(1.0, frontmost.w_i * exp(-(pixel.x**2 + pixel.y**2)/2))
                    if min(alpha, frontmost.w_i * exp(-(pixel.x**2 + pixel.y**2)/2)) >= 1/255:
                        rendered_image[pixel] = blend(rendered_image[pixel], frontmost.color, alpha)
                    # Blend rest in tile-based order [S1]
                    for idx in range(len(covering)):
                        if idx == frontmost_idx:
                            continue
                        s = covering[idx]
                        alpha = min(1.0, s.w_i * exp(-(pixel.x**2 + pixel.y**2)/2))
                        if min(alpha, s.w_i * exp(-(pixel.x**2 + pixel.y**2)/2)) >= 1/255:
                            rendered_image[pixel] = blend(rendered_image[pixel], s.color, alpha)
                else:
                    # Standard tile-based alpha blending [S1]
                    for s in covering:
                        alpha = min(1.0, s.w_i * exp(-(pixel.x**2 + pixel.y**2)/2))
                        if min(alpha, s.w_i * exp(-(pixel.x**2 + pixel.y**2)/2)) >= 1/255:
                            rendered_image[pixel] = blend(rendered_image[pixel], s.color, alpha)
            view.rendered_image = rendered_image

        # Loss computation and gradient update [S1]
        loss = compute_loss(rendered_images, training_views, lambda_loss)
        # Standard optimizer step (e.g., Adam) to update geometry and w_i [G]
        apply_gradients(surfels, loss)

    return surfels

def compute_alpha(w_i, x, y):
    g = exp(-(x**2 + y**2)/2)
    alpha = min(1.0, w_i * g)
    if min(alpha, g) < 1/255:
        return 0.0
    return alpha

def blend(current_color, surfel_color, alpha):
    return current_color * (1.0 - alpha) + surfel_color * alpha

def compute_loss(rendered_images, training_views, lambda_loss):
    l1 = 0.0
    d_ssim = 0.0
    for rendered, gt in zip(rendered_images, training_views):
        l1 += mean_absolute_error(rendered, gt)
        d_ssim += d_ssim_metric(rendered, gt)
    return (1 - lambda_loss) * l1 + lambda_loss * d_ssim

def apply_gradients(surfels, loss):
    # Standard optimizer step (e.g., Adam) to update geometry and w_i [G]
    pass
```

## Operating characteristics
- **Time Complexity**: Tile-based sorting is $O(N)$ where $N$ is the number of surfels [S1]. Accurate pixel-level depth computation for the frontmost surfel adds limited overhead [S1].
- **Memory Complexity**: The approximate blending strategy for $w_i > 30$ reduces memory overhead compared to full accurate sorting [S1].
- **Performance**: The approximation maintains rendering quality consistent with z-buffer-based opaque rendering while reducing time and memory overhead [S1].
- **Strengths**: Enables gradient flow through semi-transparent regions for geometry optimization; efficient approximation for opaque surfels; avoids interleaving artifacts [S1].
- **Limitations**: Requires careful scheduling of $w_i$; avoids non-differentiable direct optimization at the cost of a multi-stage process [S1].
- **When to use**: When optimizing surfel-based radiance fields where opaque surfels are desired for final rendering, but translucent initialization is needed for stable optimization [S1].

## Background
The method was introduced in "When Gaussian Meets Surfel: Ultra-fast High-fidelity Radiance Field Rendering" [S1]. It addresses the challenge that directly optimizing opaque surfels from image color loss is difficult because the forward process is non-differentiable, yielding either no color change or sudden changes [S1]. The technique builds on 2D Gaussian Splatting [Huang et al. 2024] and 3DGS [Kerbl et al. 2023] concepts, extending them to surfel-based representations [S1].

## Sources
[S1] When Gaussian Meets Surfel: Ultra-fast High-fidelity Radiance Field Rendering, https://doi.org/10.1145/3730925, fetched 2026-10-26

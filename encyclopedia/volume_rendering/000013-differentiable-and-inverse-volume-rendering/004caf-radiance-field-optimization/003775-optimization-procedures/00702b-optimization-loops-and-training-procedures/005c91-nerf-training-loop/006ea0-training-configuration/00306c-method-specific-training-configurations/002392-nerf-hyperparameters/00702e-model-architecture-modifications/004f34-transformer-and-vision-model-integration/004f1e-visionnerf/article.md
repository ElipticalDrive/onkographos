# VisionNeRF

Also called: Vision Transformer for NeRF

## Overview
VisionNeRF is a novel view synthesis method that infers a 3D representation from a single unposed input image by combining global features learned from a Vision Transformer (ViT) and local appearance features extracted from a 2D CNN, rendered via a NeRF-based MLP [S1]. Unlike sibling methods such as [ViT-NeRF](13878-vit-nerf.md) which may focus on different architectural integrations, VisionNeRF specifically addresses the degradation of rendering quality in occluded regions by using self-attention to retrieve relevant features from distant parts of the source view, rather than querying features along the ray corresponding to the visible surface [S1]. It differs from [TransNeRF](13907-transnerf.md) by adopting a radiance field representation with per-pixel information from feature maps, providing an explicit mapping between the input image and 3D point queries, whereas SRT learns 3D scene information as a set of latent codes decoded by a transformer [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A single unposed image $I_s$ at camera $s$. No camera pose information is required [S1].
*   **Output:** A rendered image for a target viewpoint defined by a ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [S1].

**Data Structures:**
1.  **Feature Tokens:** A sequence of vectors obtained by lifting the input image into patches and processing them through the ViT [S1].
2.  **Multi-level Feature Maps:** 2D tensor grids at multiple resolutions, derived from unflattened and resampled ViT tokens, capturing global information in a coarse-to-fine manner [S1].
3.  **Local Feature Maps:** 2D tensor grids extracted from a 2D CNN, capturing local details and appearance [S1].
Exact tensor dimensions and bit-packing layouts are not given in the sources.

**Numbered Steps:**
1.  **Global Feature Extraction:** Lift the input 2D image $I_s$ into feature tokens and apply a Vision Transformer (ViT) to learn global information [S1].
2.  **Feature Map Resampling:** Unflatten the ViT feature tokens and resample them into multi-level feature maps to capture global information in a coarse-to-fine manner [S1].
3.  **Local Feature Extraction:** Extract local features from the input image $I_s$ using a 2D convolutional neural network (CNN) to capture details and appearance [S1].
4.  **3D Representation Conditioning:** For a query 3D point $\mathbf{x}$ and viewing direction $\mathbf{d}$, condition a Multi-Layer Perceptron (MLP) on the learned 3D representation [S1]. This representation is formed by combining the global features (from the multi-level feature maps) and local features (from the CNN) [S1].
5.  **Volume Rendering:** Use the MLP to predict volume density $\sigma$ and view-dependent color $\mathbf{c}$ for the query point, then integrate these values along the ray using standard volume rendering equations [S1].

**Formulas:**
The network implements $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$, where $\mathbf{x} \in \mathbb{R}^3$ is the spatial position, $\mathbf{d} \in \mathbb{R}^3$ is the viewing direction, $\sigma \in \mathbb{R}$ is the volume density, and $\mathbf{c} \in \mathbb{R}^3$ is the view-dependent color [G]. Rendering integrates these outputs along a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ using standard volume rendering [G]:
$$C(\mathbf{r}) = \sum_{i=1}^N T_i \left(1 - e^{-\sigma_i \delta_i}\right) \mathbf{c}_i, \quad T_i = e^{-\sum_{j=1}^{i-1} \sigma_j \delta_j}$$
where $N$ is the number of samples per ray, $\delta_i$ is the distance between adjacent samples, $\sigma_i$ and $\mathbf{c}_i$ are the density and color at sample $i$, and $T_i$ is the accumulated transmittance [G].

**Parameters and Typical Values:**
*   **Dataset:** ShapeNet (13 object categories) and real-world images [S1].
*   **Performance (ShapeNet):** LPIPS: 0.09, PSNR: 21.03 [S1].
*   **Comparison Baseline (PixelNeRF on ShapeNet):** LPIPS: 0.20, PSNR: 21.85 [S1].

**Edge Cases and Pitfalls:**
*   **Self-occlusion:** In standard image-conditioned models, when a target view pixel is invisible from the input view, the model incorrectly uses features from other visible surfaces (e.g., using window features to render a wheel) [S1]. VisionNeRF mitigates this by using self-attention to find long-range dependencies, allowing it to retrieve relevant features from distant parts of the source view for occluded regions [S1].
*   **Coordinate System:** The method uses a viewer-centered coordinate system and does not enforce constraints like symmetry or canonical coordinate systems [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vision_nerf_render(input_image, ray_origin, ray_direction, num_samples):
    # Step 1: Global Feature Extraction via Vision Transformer
    # Lift image to patches and process through ViT
    patches = reshape(input_image, (num_patches, patch_size, patch_size, channels))
    tokens = linear_projection(patches)  # [G] Standard patch embedding
    for block in transformer_blocks:
        tokens = layer_norm(tokens)
        tokens = tokens + multi_head_self_attention(tokens)
        tokens = tokens + feed_forward(layer_norm(tokens))
        
    # Step 2: Feature Map Resampling
    # Unflatten tokens and resample to multi-level feature maps
    h, w = input_image.height, input_image.width
    grid = reshape(tokens, (h, w, dim))
    global_maps = [grid, bilinear_resize(grid, scale=0.5), bilinear_resize(grid, scale=0.25)]
    
    # Step 3: Local Feature Extraction via CNN
    # Extract local features capturing details and appearance
    local_maps = conv_layer(input_image)  # [G] Standard CNN forward pass
    
    # Step 4 & 5: 3D Representation Conditioning and Volume Rendering
    color = 0.0
    depth = 0.0
    transmittance = 1.0
    step_size = (far - near) / num_samples
    for i in range(num_samples):
        t = ray_origin + ray_direction * (near + i * step_size)
        # Sample features at query point
        u, v = project_3d_to_2d(t)  # [G] Standard projection or learned mapping
        g_feats = interpolate(global_maps, u, v)
        l_feats = interpolate(local_maps, u, v)
        # Condition MLP
        x = concatenate(g_feats, l_feats, ray_direction)
        for layer in mlp_layers:
            x = layer(x)
        sigma = activation(x[:, 0])
        c = activation(x[:, 1:])
        # Standard volume rendering integration
        alpha = 1.0 - exp(-sigma * step_size)
        weight = transmittance * alpha
        color += weight * c
        depth += weight * t
        transmittance *= (1.0 - alpha)
    return color, depth
```

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On the ShapeNet dataset, the method achieves LPIPS: 0.09 and PSNR: 21.03 for novel views, compared to PixelNeRF's LPIPS: 0.20 and PSNR: 21.85 [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Renders richer details and more accurate structure in occluded regions compared to existing approaches like PixelNeRF [S1]. Generalizes across multiple object categories using a single model [S1].
*   **Limitations:** Performance on PSNR is slightly lower than PixelNeRF on ShapeNet (21.03 vs 21.85), though LPIPS is significantly better (0.09 vs 0.20), indicating superior perceptual quality [S1].
*   **When to use:** When novel view synthesis from a single unposed image is required, particularly when occluded regions need to be rendered with high fidelity [S1].
*   **When not to use:** When camera pose information is available and precise PSNR is prioritized over perceptual quality in non-occluded regions, as PixelNeRF may offer higher PSNR [S1].

## Background
VisionNeRF was introduced to address the problem of novel view synthesis from a single unposed image, where existing approaches using local image features often render blurry predictions at viewpoints distant from the source view due to self-occlusion [S1]. The method leverages advances in Vision Transformers (ViT) and Neural Radiance Fields (NeRF) to learn a better 3D representation by integrating global and local information [S1]. It was trained and evaluated on the ShapeNet dataset including 13 object categories, as well as real-world images [S1]. The work was done while the authors were interning at Google or at Google [S1].

## Sources
[S1] Vision Transformer for NeRF-Based View Synthesis from a Single Input Image, https://doi.org/10.1109/wacv56688.2023.00087, fetched 2026-10-27

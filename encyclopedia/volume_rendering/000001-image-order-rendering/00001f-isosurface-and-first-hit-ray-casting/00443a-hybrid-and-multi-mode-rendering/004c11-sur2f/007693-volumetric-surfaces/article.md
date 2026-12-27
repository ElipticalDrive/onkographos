# Volumetric Surfaces


## Overview
Volumetric Surfaces is a real-time view synthesis method that represents objects as semi-transparent multi-layer meshes rendered in a fixed order [S1]. It solves the problem of efficiently modeling fuzzy geometries by bounding the number of sampling locations per ray and eliminating the computational overhead of empty-space skipping and primitive sorting found in volume rendering and splatting, respectively [S1].

## How it works
**Inputs:** Not given in the sources.
**Outputs:** Not given in the sources.

**Data Structures:** Not given in the sources.

**Parameters:**
*   $N$: Number of layers. Typical range: 3 to 9 [S1]. A 7-layer configuration is noted as optimal for balancing quality and speed [S1].
*   Spacing: The distance between adjacent SDF shells is learned during training [S1].

**Algorithm Steps:**
1. Initialize training with a single opaque Signed Distance Function (SDF) shell to prevent degenerate solutions [S1].
2. Iteratively add multiple SDF shells to the representation, learning the optimal spacing between them during training [S1].
3. Apply hierarchical sampling during training to focus samples around the depth values along rays [S1].
4. Apply Eikonal loss to enforce the SDF property and curvature loss to ensure smooth, non-intersecting layers [S1].
5. Minimize the rendering loss between predicted and ground-truth images [S1].
6. After training converges, bake the learned SDF shells into explicit triangle meshes [S1].
7. Fit UV textures to the baked meshes to encode color and opacity information [S1].
8. Simplify the multi-layer meshes using established techniques to ensure they are lightweight and suitable for hardware-accelerated rasterization [S1].
9. During inference, rasterize the baked meshes in the fixed learned order to find sampling locations along rays, then composite the layers in that fixed order to produce the final image [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_volumetric_surfaces(images, poses, target_layers=7):
    # Step 1: Initialize with a single opaque SDF shell [S1]
    layers = [SDFShell(opaque=True)]
    
    # Step 2: Iteratively add layers with learned spacing [S1]
    while len(layers) < target_layers:
        layers.append(SDFShell(spacing=learned_spacing(layers[-1])))
        
    # Step 3-5: Optimization loop [S1]
    for epoch in range(1000): # Not given in sources [G]
        for image, pose in zip(images, poses):
            # Hierarchical sampling around ray depths [S1]
            samples = sample_around_depth(layers, pose)
            
            # Render and composite layers [S1]
            rendered_image = composite_layers(layers, samples, pose)
            
            # Compute losses [S1]
            eikonal_loss = mean(abs(grad(layers) - 1.0))
            curvature_loss = mean(curvature(layers))
            image_loss = mse(rendered_image, image)
            
            total_loss = image_loss + eikonal_loss + curvature_loss
            layers = gradient_descent(layers, total_loss)
            
    return layers

def render_volumetric_surfaces(layers, camera_pose):
    # Step 9: Rasterize baked meshes in fixed order to find sampling locations [S1]
    # Composite layers in fixed order, eliminating sorting [S1]
    color_accum = 0.0
    alpha_accum = 0.0
    
    for layer in layers:
        depth_map, uv_map = rasterize_mesh(layer, camera_pose)
        tex_color, tex_alpha = texture_sample(layer.uv_map, uv_map)
        
        alpha = tex_alpha
        color = tex_color
        color_accum = color_accum * (1 - alpha) + color * alpha
        alpha_accum = alpha_accum * (1 - alpha) + alpha
        
        if alpha_accum >= 1.0:
            break
            
    return color_accum
```

**Edge Cases and Pitfalls:**
*   **Degenerate Solutions:** Training with multiple layers from the start can lead to degenerate geometries; initialization with a single opaque SDF is required [S1].
*   **Intersection:** Without Eikonal and curvature losses, layers may intersect, breaking the fixed-order rendering assumption [S1].
*   **Mesh Simplification:** Simplification is applied to ensure lightweight meshes for rasterization, but excessive simplification may degrade visual quality [S1].

## Operating characteristics
*   **Time Complexity:** Rendering is dominated by rasterization of $N$ layers, avoiding the unbounded sampling cost of volume rendering and the sorting overhead of splatting [S1].
*   **Memory Complexity:** Baked meshes and UV textures are compact, keeping the memory footprint manageable for mobile hardware [S1].
*   **Performance:** Enables real-time rendering on low-power laptops and smartphones [S1]. A 7-layer configuration offers an optimal balance of image quality and speed [S1].
*   **Strengths:** Bounded sampling, sorting-free rendering, and efficient representation of fuzzy geometries [S1].
*   **Limitations:** Requires a training phase to learn layer positions and spacings, making it less flexible for dynamic scene changes without retraining [S1].

## Background
Volumetric Surfaces was introduced by Stefano Esposito, Anpei Chen, Christian Reiser, et al. in 2024 [S1]. It bridges the gap between the fidelity of volume-based methods and the speed of surface-based methods, specifically targeting real-time view synthesis on mobile hardware [S1]. It builds on concepts from neural rendering and SDFs, differing from surface-based alternatives by explicitly baking the representation into rasterizable meshes rather than relying on implicit fields or unsorted primitives [S1].

## Sources
[S1] Volumetric Surfaces: Representing Fuzzy Geometries with Layered Meshes, https://www.emergentmind.com/papers/2409.02482, fetched 2026-10-26

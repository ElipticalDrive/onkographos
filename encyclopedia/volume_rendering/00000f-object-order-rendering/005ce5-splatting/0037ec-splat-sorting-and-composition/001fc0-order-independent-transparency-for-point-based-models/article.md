# Order Independent Transparency for Point-Based Models

Also called: Depth-peeling for splats, Multi-pass splatting transparency

## Overview
This method renders transparent point-based models on GPUs in an order-independent manner by extending depth-peeling techniques to deferred-shaded multi-pass splatting [S1]. It solves visual popping artifacts caused by incorrect depth sorting in standard alpha blending by iteratively reconstructing transparent layers from closest to farthest [S1]. Unlike [Back-to-Front Splat Rendering](13646-back-to-front-splat-rendering.md), which requires explicit sorting, this approach performs the ordering internally through depth comparisons against previously reconstructed layers [S1].

## How it works
The method operates in two main phases: opaque rendering and iterative transparent layer reconstruction [S1].

**Inputs:**
*   Point cloud splats with position, normal, color, and opacity attributes [S1].
*   Camera parameters [S1].
*   $n$: The number of transparent layers to reconstruct (typically 3 or 4) [S1].

**Outputs:**
*   Final composited image [S1].

**Data Structures:**
*   Depth buffers: Store the depth of the closest opaque object and each reconstructed transparent layer [S1].
*   Attribute buffers: Store accumulated surface attributes (color, normal) for deferred shading [S1].
*   Layer textures: Store the final color of each reconstructed transparent layer [S1].

**Algorithm Steps:**

1.  **Opaque Rendering:**
    Render opaque objects using the standard three-pass splatting approach: visibility, attribute accumulation, and deferred shading [S1]. Store the resulting depth in a depth buffer [S1].

2.  **Iterative Transparent Layer Reconstruction (for $k = 0$ to $n-1$):**
    For each layer $k$, perform the following sub-steps:

    *   **2.1. Bind Previous Depth:**
        Bind the depth buffer from the previous iteration as a read-only depth texture [S1]. For the first pass ($k=0$), bind the depth buffer containing the opaque objects [S1].

    *   **2.2. Clear Buffers:**
        Clear the destination attribute buffer and the new depth buffer for the current layer [S1].

    *   **2.3. Visibility Splatting (Pass 1):**
        Render all transparent splats. In the fragment shader, perform a depth comparison against the bound previous depth texture; only fragments with a depth greater than (behind) the previous layer's depth pass the test [S1].
        *   *Exception for Last Layer ($k=n-1$):* Skip this pass entirely to reduce rendering time [S1].

    *   **2.4. Attribute Accumulation (Pass 2):**
        Render all transparent splats again. In the fragment shader, perform two additional depth comparisons: one against the depth of the previous transparent layer and one against the depth of the opaque objects; only visible splats behind both pass [S1]. Accumulate the splat attributes (color, normal) into the attribute buffer [S1]. The opacity contribution is calculated as $\alpha_i = \alpha \cdot G(x)$, where $\alpha$ is the splat's opacity attribute and $G(x)$ is the projected 2D Gaussian PDF value at the pixel [S1].

    *   **2.5. Normalization and Deferred Shading (Pass 3):**
        Normalize the accumulated attributes in the attribute buffer [S1]. Perform deferred shading to compute the final color for this layer [S1]. Store the result in a layer texture [S1].
        *   *Exception for Last Layer ($k=n-1$):* Switch to per-splat lighting instead of deferred shading [S1]. Blending surface attributes from different surfaces in the last layer is physically incorrect, and per-pixel lighting quality is equivalent due to the small size of distant splats [S1].

    *   **2.6. Last Layer Modulation (Heuristic):**
        For the last layer ($k=n-1$), modulate the splatting weights using the transparency coefficients [S1]. This ensures that more opaque surfaces have greater importance in the final accumulation, mitigating artifacts from unreconstructed layers [S1].

3.  **Final Compositing:**
    Combine all reconstructed layer textures with the final image by drawing them with alpha-blending in the inverse order of their construction (from farthest layer $n-1$ to closest layer $0$) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_oit_point_cloud(splats, camera, n_layers):
    # 1. Opaque Rendering: visibility, attribute accumulation, deferred shading [S1]
    opaque_depth = compute_depth(splats, camera, is_opaque=True)
    opaque_color = compute_color(splats, camera, is_opaque=True)
    layer_colors = []
    prev_depth = opaque_depth

    for k in range(n_layers):
        attr_accum = create_buffer()
        current_depth = create_buffer()

        # 2.3 Visibility Splatting (skip for last layer) [S1]
        if k < n_layers - 1:
            for s in splats:
                if s.depth > prev_depth:
                    attr_accum += s.attr
                    current_depth = max(current_depth, s.depth)

        # 2.4 Attribute Accumulation: two depth comparisons [S1]
        for s in splats:
            if s.depth > prev_depth and s.depth > opaque_depth:
                attr_accum += s.attr
                current_depth = max(current_depth, s.depth)

        # 2.5 Normalization and Deferred Shading [S1]
        if k < n_layers - 1:
            norm_attr = attr_accum / max(sum(attr_accum), 1e-6)
            layer_color = deferred_shade(norm_attr, camera)
        else:
            # Last layer: switch to per-splat lighting [S1]
            layer_color = per_splat_lighting(attr_accum, camera)
            # Modulate splatting weights with transparency coefficients [S1]
            layer_color = modulate_weights(layer_color, splats)

        layer_colors.append(layer_color)
        prev_depth = current_depth

    # 3. Final Compositing: inverse order [S1]
    final_img = opaque_color
    for k in range(n_layers - 1, -1, -1):
        final_img = alpha_blend(final_img, layer_colors[k])

    return final_img

def compute_depth(splats, camera, is_opaque):
    # Implements visibility pass for opaque splats [S1]
    return 0.0

def compute_color(splats, camera, is_opaque):
    # Implements attribute accumulation and deferred shading for opaque splats [S1]
    return 0.0

def deferred_shade(attr, camera):
    # Computes lighting from accumulated surface attributes [S1]
    return attr

def per_splat_lighting(attr, camera):
    # Computes lighting per splat for the last layer [S1]
    return attr

def modulate_weights(color, splats):
    # Modulates splatting weights using transparency coefficients [S1]
    return color

def alpha_blend(bg, fg):
    # Standard alpha compositing: fg is pre-multiplied alpha [S1]
    return fg + bg * (1.0 - fg.a)
```

**Edge Cases and Pitfalls:**
*   **Layer Limit:** If the viewpoint contains more than $n$ visible transparent layers, color information from unreconstructed layers is lost [S1]. The heuristic for the last layer mitigates but does not eliminate this artifact [S1].
*   **Memory Usage:** Each layer requires storage for depth and color attributes, requiring significant video memory to store the layers [S1]. Bounding $n$ is critical for memory efficiency [S1].
*   **Lighting:** Deferred shading is invalid for the last layer due to attribute blending from different surfaces; per-splat lighting must be used [S1].

## Subtopics

### [Order Independent Transparency Approaches](3611-order-independent-transparency-approaches.md)
General techniques for rendering transparent objects without explicit sorting. This method is a specific implementation for point-based models using depth-peeling.

## Operating characteristics
*   **Time Complexity:** Not explicitly given, but scales linearly with $n$ passes over the scene [S1].
*   **Memory Complexity:** Scales linearly with $n$, requiring video memory to store $n$ layer textures [S1].
*   **Performance:** On a GeForce 7800, rendering 27 transparent spheres with 6 layers achieved 21 fps. With 3 layers, performance improved to 45 fps without the heuristic and 49 fps with the heuristic [S1].
*   **Strengths:** Order-independent; avoids sorting artifacts; integrates with deferred shading [S1].
*   **Limitations:** Computationally intensive; limited by the number of layers $n$; memory heavy; artifacts if $n$ is exceeded [S1].
*   **When to use:** When physical correctness is required for transparent point-based models and sorting is too expensive or prone to artifacts [S1].
*   **When not to use:** When performance is critical, the number of visible layers exceeds $n$, or simpler non-physical algorithms are preferred [S1].

## Background
This method was introduced in the paper "Splat/Mesh Blending, Perspective Rasterization and Transparency for Point-Based Rendering" [S1]. It extends depth-peeling techniques, originally developed for polygonal geometry, to deferred-shaded multi-pass splatting for point-based rendering [S1]. The approach addresses the limitations of standard alpha blending in point-based rendering, where explicit sorting is difficult or inefficient on GPUs [S1].

## Sources
[S1] Splat/Mesh Blending, Perspective Rasterization and Transparency for Point-Based Rendering, https://doi.org/10.2312/spbg/spbg06/049-057, fetched 2026-10-26

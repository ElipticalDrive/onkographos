# Hardware-assisted Volume Deformation

Also called: Deformed Volume Rendering via Inverse Deformation in Fragment Shaders, Shader-based volume warping

## Overview
Hardware-assisted volume deformation renders deformed volumes by integrating the deformation process directly into the rendering pipeline, rather than pre-computing the deformed volume data [S1]. It solves the performance bottleneck of 3D resampling required for non-linear geometric transformations, enabling interactive visualization of dynamic deformations [S1]. Unlike methods that pre-compute the deformed volume, this approach allows for dynamic deformations at interactive rates because the deformation is computed per-pixel in the fragment shader [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Undeformed volume data $v$ stored in a 3D texture, view-aligned proxy planes, and the inverse deformation function $u = d^{-1}$, where $d$ maps undeformed object space to deformed object space [S1].
*   **Output:** Composited image with deformed geometry [S1].

**Data Structures:**
*   **3D Texture:** Stores the scalar field of the undeformed volume $v$; coordinates in this texture correspond to undeformed object space (texture space) [S1].
*   **Proxy Geometry:** A series of polygons aligned with the image plane (view-aligned planes) used to drive the rendering process [S1].
*   **Texture Coordinates:** Assigned to each polygon fragment representing the deformed object-space coordinates for that spatial step [S1].

**Numbered Steps:**
1.  Place the undeformed volume data $v$ into a 3D texture [S1].
2.  Draw a series of polygons aligned with the image plane as proxy geometry, spaced non-uniformly in view space [S1].
3.  Assign texture coordinates to each polygon representing the deformed object-space coordinates for the corresponding spatial step [S1].
4.  In the fragment shader, for each fragment, initialize accumulated color and opacity to zero [G].
5.  For each plane (representing a sampling step):
    a. The fragment shader receives the deformed object-space coordinates as texture coordinates [S1].
    b. Apply the inverse deformation function $u$ to the deformed coordinates to obtain undeformed object-space coordinates [S1].
    c. Sample the 3D texture at the undeformed coordinates to retrieve the scalar value [S1].
    d. Apply the transfer function to the scalar value to compute color $\mathbf{c}$ and opacity $\alpha$ [S1].
    e. Composite front-to-back: $\mathbf{C}_{\text{acc}} \leftarrow \mathbf{C}_{\text{acc}} + (1 - \alpha_{\text{acc}}) \cdot \mathbf{c}$ and $\alpha_{\text{acc}} \leftarrow \alpha_{\text{acc}} + (1 - \alpha_{\text{acc}}) \cdot \alpha$ [G].
    f. If $\alpha_{\text{acc}}$ exceeds a threshold (typically 0.95 or 1.0), terminate processing for that pixel [G].
6.  Return the accumulated color and opacity to the framebuffer [G].

**Formulas:**
The deformed volume $v'$ is defined as the composition of the undeformed volume $v$ and the inverse deformation function $u$:
$$
v'(x, y, z) = (v \circ u)(x, y, z)
$$
where $u = d^{-1}$ and $d$ is the deformation mapping from undeformed to deformed object space [S1].
The front-to-back compositing equations update the accumulated color $\mathbf{C}_{\text{acc}}$ and opacity $\alpha_{\text{acc}}$ at each step $i$:
$$
\mathbf{C}_{\text{acc}, i} = \mathbf{C}_{\text{acc}, i-1} + (1 - \alpha_{\text{acc}, i-1}) \cdot \mathbf{c}_i
$$
$$
\alpha_{\text{acc}, i} = \alpha_{\text{acc}, i-1} + (1 - \alpha_{\text{acc}, i-1}) \cdot \alpha_i
$$
[G]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_deformed_volume(view_planes, volume_texture, inv_deform, transfer_func, threshold=0.95):
    # view_planes: list of plane objects, each with a 2D grid of deformed object-space coordinates
    # Initialize framebuffer accumulators
    fb_color = [[0.0, 0.0, 0.0, 0.0] for _ in range(width * height)]
    fb_alpha = [[0.0] for _ in range(width * height)]
    
    # Process planes back-to-front
    for plane in reversed(view_planes):
        for y in range(plane.height):
            for x in range(plane.width):
                idx = y * plane.width + x
                if fb_alpha[idx][0] >= threshold:
                    continue
                
                # 1. Get deformed object-space coordinates from texture coordinates
                pos_deformed = plane.coords[y, x]
                
                # 2. Apply inverse deformation to get undeformed (texture) coordinates
                pos_undeformed = inv_deform(pos_deformed)
                
                # 3. Sample undeformed volume texture (standard trilinear interpolation, clamped) [G]
                scalar = clamp_and_sample_trilinear(volume_texture, pos_undeformed)
                
                # 4. Compute color and opacity via transfer function [G]
                color, alpha = transfer_func(scalar)
                
                # 5. Front-to-back compositing
                weight = (1.0 - fb_alpha[idx][0]) * alpha
                fb_color[idx][0] += weight * color[0]
                fb_color[idx][1] += weight * color[1]
                fb_color[idx][2] += weight * color[2]
                fb_color[idx][3] += weight
                fb_alpha[idx][0] += weight
                
    return fb_color, fb_alpha

def clamp_and_sample_trilinear(tex, coords):
    # Standard hardware-supported trilinear interpolation clamped to [0,1] texture bounds [G]
    return tex.sample_trilinear(coords)

def transfer_func(scalar):
    # Maps scalar value to (color, alpha) via 1D/2D LUT or shader function [G]
    return tex1D_lookup(scalar)
```

**Parameters:**
*   **Inverse Deformation Function ($u$):** The mapping from deformed object space to undeformed object space [S1]. If only the forward deformation $d$ is provided, it must be inverted using scattered data interpolation [S1].
*   **Threshold:** Early termination opacity threshold, typically 0.95 or 1.0 [G].

**Edge Cases and Pitfalls:**
*   **Aliasing:** Point sampling in the volume texture can lead to aliasing. To correctly filter the warp, the kernel radius must be determined for the spacing of the sampling in texture space, not object space [S1].
*   **Resource Limits:** Fragment programs have limited instruction resources, making some complex deformation functions impractical to implement directly in the shader [S1].
*   **Gradient Calculation:** Shading requires the gradient of the deformed volume, which presents a computational hurdle for this method [S1].
*   **Boundary Conditions:** Deformed coordinates may map outside the undeformed volume bounds; texture sampling must clamp or handle out-of-bounds coordinates gracefully [G].

## Subtopics

### Ray Deformation
A technique where volume deforming and volume rendering are incorporated into a single process [S2, abstract only, unofficial]. It combines Free Form Deformation (FFD) and inverse ray deformation [S2, abstract only, unofficial]. Unlike standard inverse deformation which samples points, this method handles different lengths of sampled intervals in polyline segments that approximate the deformed ray, often using preintegration techniques for opacity and shading [S2, abstract only, unofficial].

### Block-based Volume Deformation with Gap Filling
A method where the volume is subdivided by hand into logical blocks [S3, book]. Each block is transformed and copied to a new location, then rendered via 3D texture-mapping hardware [S3, book]. The resulting images are composited in back-to-front order [S3, book]. Gaps that develop between displaced blocks (e.g., at bending knee joints) are filled by interpolating additional boxes in these areas along the midplane of the crack [S3, book]. This approach enables near-interactive volume deformation [S3, book].

## Operating characteristics
*   **Time Complexity:** Depends on the number of fragments rendered and the computational cost of the inverse deformation function $u$ evaluated per fragment, as fragment programs have limited instruction resources [S1].
*   **Memory Complexity:** Requires storage for the undeformed volume in 3D texture memory [S1].
*   **Strengths:** Allows for dynamic deformations at interactive rates without pre-computing the deformed volume [S1].
*   **Limitations:** Fragment program resource limits may restrict the complexity of deformation functions [S1]. Performance issues may arise due to the large number of fragments requiring deformation computation [S1].
*   **When to use:** Interactive non-linear registration, real-time volume animation, and animated deformation interaction techniques [S1].
*   **When not to use:** When the deformation function is too complex for the fragment shader's instruction limit [S1].

## Background
Applying non-linear geometric transformations to volume data is common in science and medicine for correcting imaging deformations, aligning objects, and modeling for animation [S1]. Traditionally, this required computationally expensive 3D resampling, precluding dynamic deformations [S1]. This method was introduced to leverage programmable graphics hardware for integrating spatial transformations into interactive volume visualization tools [S1].

## Sources
[S1] Integrating Dynamic Deformations into Interactive Volume Visualization, https://doi.org/10.2312/vissym.eurovis06.219-226, fetched 2026-10-31
[S2] Real Time Rendering of Deformable and Semi-Transparent Objects by Volume Rendering, https://openalex.org/W2286863887, fetched 2026-10-26 (abstract only, unofficial)
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)

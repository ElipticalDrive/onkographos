# AR mapping to 3D texture


## Overview
AR mapping to 3D texture is a volume rendering technique that maps volumetric data directly into a 3D texture object to enable hardware-accelerated rendering via parallel polygons (slices) [S1, unofficial][S2]. It solves the problem of computational overhead associated with recalculating non-linear coordinate transformations for each view rotation by establishing a fixed linear mapping between the data domain and texture coordinates [S1, unofficial]. This method sets itself apart from [Shear-warp](1354-3-pass-texture-mapping-with-compositing.md) by avoiding complex shear and warp operations, and from [3D Texture Generation via Slicing](4891-3d-texture-generation-via-slicing.md) by relying on a static, pre-defined coordinate system rather than dynamic slice generation [S1, unofficial][S2].

## How it works
**Inputs:**
*   Volumetric dataset containing colour and opacity fields [S1, unofficial].
*   3D texture dimensions $(W, H, D)$ [G].
*   Orientation of the parallel polygons (slices) [S1, unofficial].

**Outputs:**
*   A 3D texture object bound to the graphics pipeline [G].
*   Rendered image composed via linear alpha blending applied to the sampled texture data [S1, unofficial].

**Data Structures:**
*   **3D Texture:** A dense grid of texels with dimensions $(W, H, D)$ mapping spatial indices $(i, j, k)$ to normalized texture coordinates $(u, v, w)$ [G].
*   **Display List:** A precomputed cache of rendering commands representing the set of parallel polygons, used to optimize repeated drawing [S1, unofficial].

**Steps:**
1.  **Define Linear Mapping:** Establish a linear correspondence between the voxel indices $(i, j, k)$ of the input volume and the normalized texture coordinates $(u, v, w) \in [0, 1]^3$ [G]. This avoids the need for non-linear formulae during rendering [S1, unofficial].
    $$ u = \frac{i}{W-1}, \quad v = \frac{j}{H-1}, \quad w = \frac{k}{D-1} $$
2.  **Define Texture Coordinates:** Assign the texture coordinates $(u, v, w)$ to the vertices of the parallel polygons once [S1, unofficial]. Because the mapping is linear and fixed, these coordinates remain constant across rotations [S1, unofficial].
3.  **Rotate Polygons:** Rotate the set of parallel polygons to match the desired view direction [S1, unofficial]. The 3D texture remains static; only the geometric orientation of the slicing polygons changes [S1, unofficial].
4.  **Cache Geometry:** Place the set of polygons and their associated texture coordinate definitions into a display list [S1, unofficial]. This precomputes the rendering commands for efficient redrawing [S1, unofficial].
5.  **Render:** Render the rotated polygons using the bound 3D texture [G]. The rendering system applies linear alpha blending to composite the sampled volume data [S1, unofficial].

**Parameters:**
*   **Framebuffer Resolution:** A color/RGBA resolution of at least 16 bits is desirable for good quality [S2].
*   **Texture Dimensions:** Must fit within hardware limits (`maxTextureDimension3D`) [G].

**Edge Cases and Pitfalls:**
*   **Precision Loss:** The quality of the display is limited by the lack of bit accuracy in the texture mapping approach [S2].
*   **Estimation Error:** The linear estimation method is likely less accurate than Wilson's depth integration, though visualizations remain effective [S1, unofficial].
*   **Off-Axis Degradation:** Image quality may degrade at off-axis views due to interpolation artifacts [S2].

## Subtopics

### [Gradient-Isosurface Texture Packing](889-gradient-isosurface-texture-packing.md)
A data layout strategy that stores surface gradients in RGB and isovalue in Alpha, enabling hardware-accelerated normal interpolation. It differs from AR mapping by embedding shading geometry directly into the texture, whereas AR mapping uses a standard scalar/RGB layout.

### [Uniform Grid](920-uniform-grid.md)
A structured mesh mapping scalar fields to a regular lattice. It builds on AR mapping by using the same underlying grid structure but differs by defining connectivity via index arithmetic rather than relying on texture sampling for rendering [G].

### [Röttger et al. Rendering](938-r-ttger-et-al-rendering.md)
An object-order technique using 3D textures and view-port aligned slices with pre-integration. It differs from AR mapping by approximating the volume rendering integral in a 3D lookup table to support arbitrary transfer functions, whereas AR mapping typically uses linear blending.

## Operating characteristics
*   **Time Complexity:** Rendering achieves sub-second times for moderately-sized datasets [S2]. The cost is dominated by tri-linear interpolations, which increase with screen size [S2].
*   **Memory Complexity:** Requires memory proportional to $W \times H \times D$ for the 3D texture [G]. Must account for GPU memory constraints [G].
*   **Performance:** High-performance renderer with sub-second times for moderate datasets [S2].
*   **Strengths:** Avoids non-linear formulae; allows use of display lists for performance; hardware-accelerated [S1, unofficial].
*   **Limitations:** Limited quality due to lack of bit accuracy; estimation error compared to depth integration; quality degradation at off-axis views [S1, unofficial][S2].
*   **When to Use:** When sub-second rendering of moderate datasets is required and high bit-accuracy is not critical [S2].
*   **When Not to Use:** When high-fidelity rendering with arbitrary transfer functions is needed (use [Röttger et al. Rendering](938-r-ttger-et-al-rendering.md)) or when off-axis view quality is paramount [S2].

## Background
The technique is employed in high-performance volume rendering systems to achieve sub-second frame rates on moderately-sized datasets [S2]. It leverages fixed linear coordinate mappings to bypass the computational cost of recalculating transformations per rotation [S1, unofficial]. The approach remains effective for interactive visualization despite lower precision compared to integration-based methods [S1, unofficial].

## Sources
[S1] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S2] A Practical Evaluation of Popular Volume Rendering ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/PracticalEvaluationofVolumeRenderingAlgorithms.pdf, fetched 2026-10-29

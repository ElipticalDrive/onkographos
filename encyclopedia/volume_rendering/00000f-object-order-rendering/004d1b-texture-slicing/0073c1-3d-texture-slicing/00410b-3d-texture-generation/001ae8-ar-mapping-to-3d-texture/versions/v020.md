# AR mapping to 3D texture
## Overview
AR mapping to 3D texture is a volume rendering technique that maps volumetric data directly into a 3D texture object to enable hardware-accelerated rendering via parallel polygons (slices) [S1, unofficial][S2]. It solves the problem of computational overhead associated with recalculating non-linear coordinate transformations for each view rotation by establishing a fixed linear mapping between the data domain and texture coordinates [S1, unofficial].
## How it works
**Inputs:**
*   Volumetric dataset containing colour and opacity fields [S1, unofficial].
*   3D texture dimensions $(W, H, D)$ [G].
*   Target view direction for polygon rotation [G].

**Outputs:**
*   A 3D texture object bound to the graphics pipeline [G].

**Data Structures:**
*   **3D Texture:** A dense grid of texels with dimensions $(W, H, D)$ mapping spatial indices $(i, j, k)$ to normalized texture coordinates $(u, v, w)$ [G].
*   **Display List:** A precomputed cache of rendering commands representing the set of parallel polygons, used to optimize repeated drawing [S1, unofficial].

**Steps:**
1.  **Define Linear Mapping:** Establish a linear correspondence between the voxel indices $(i, j, k)$ of the input volume and the normalized texture coordinates $(u, v, w) \in [0, 1]^3$ [G]. This avoids the need for non-linear formulae during rendering [S1, unofficial].
    $$ u = \frac{i}{W-1}, \quad v = \frac{j}{H-1}, \quad w = \frac{k}{D-1} $$
2.  **Define Texture Coordinates:** Assign the texture coordinates $(u, v, w)$ to the vertices of the parallel polygons once [S1, unofficial]. Because the mapping is linear and fixed, these coordinates remain constant across rotations [S1, unofficial].
3.  **Rotate Polygons:** Rotate the set of parallel polygons to match the desired view direction [S1, unofficial]. The 3D texture remains static; only the geometric orientation of the slicing polygons changes [S1, unofficial].
4.  **Cache Geometry:** Place the set of polygons and their associated texture coordinate definitions into a display list [S1, unofficial]. This precomputes the rendering commands for efficient redrawing [S1, unofficial].
5.  **Render:** Render the rotated polygons using the bound 3D texture [G]. The rendering system uses linear alpha blending for compositing [S1, unofficial].

**Parameters:**
*   **Framebuffer Resolution:** A color/RGBA resolution of at least 16 bits is desirable for good quality [S2].
*   **Texture Dimensions:** Must fit within hardware limits (`maxTextureDimension3D`) [G].

**Edge Cases and Pitfalls:**
*   **Precision Loss:** The quality of the display is limited by the lack of bit accuracy in the texture mapping approach [S2].
*   **Estimation Error:** The linear estimation method is likely less accurate than Wilson's depth integration, though visualizations remain effective [S1, unofficial].
*   **Off-Axis Degradation:** Image quality may degrade at off-axis views due to interpolation artifacts [S2].

## Subtopics          

### [Gradient-Isosurface Texture Packing](889-gradient-isosurface-texture-packing.md)
A data layout strategy for 3D volume textures that stores surface gradients in the RGB components and the original scalar isovalue in the Alpha component. It sets itself apart from AR mapping to 3D texture by storing gradient normals alongside the isovalue in a single texture, and from Uniform Grid by leveraging hardware interpolation for shading normals. Choose it when shading normals are required without runtime gradient calculation [G].

### [Uniform Grid](920-uniform-grid.md)
A structured mesh where vertices are spaced uniformly along each axis. It maps scalar fields to a regular lattice for volume rendering, building on AR mapping to 3D texture [G]. It differs from Gradient-Isosurface Texture Packing and Röttger et al. Rendering by storing explicit scalar values on a regular lattice rather than packing gradients or using alternative rendering primitives [G]. Choose it when explicit lattice connectivity is needed [G].

### [Röttger et al. Rendering](938-r-ttger-et-al-rendering.md)
An object-order volume rendering technique that utilizes 3D textures and view-port aligned slices to achieve high-quality visualization through pre-integration. It solves the problem of high computational cost and artifacts associated with integrating arbitrary transfer functions during rendering by approximating the volume rendering integral in a pre-computed 3D lookup table. Unlike its siblings, it specifically enables hardware-accelerated interpolation along the ray within a tetrahedral cell to support arbitrary transfer functions, including isosurface effects, which linear transfer functions cannot handle without artifacts. Choose it when high-fidelity rendering with arbitrary transfer functions is required [G].

## Operating characteristics
*   **Time Complexity:** Rendering achieves sub-second times for moderately-sized datasets [S2]. The cost is dominated by tri-linear interpolations, which increase with screen size [S2].
*   **Memory Complexity:** Requires memory proportional to $W \times H \times D$ for the 3D texture [G]. Must account for GPU memory constraints [G].
*   **Measured Performance:** High-performance renderer with sub-second times for moderate datasets [S2].
*   **Scaling:** The cost for increased trilinear interpolations overtakes footprint mappings at a critical screen size [S2]. Handling higher magnifications is possible by relaxing the ray-to-resolution match, though interpolation costs increase [S2].
*   **Strengths:** Avoids non-linear formulae; allows use of display lists for performance; hardware-accelerated [S1, unofficial].
*   **Limitations:** Limited quality due to lack of bit accuracy; estimation error compared to depth integration; quality degradation at off-axis views [S1, unofficial][S2].
*   **When to Use:** When sub-second rendering of moderate datasets is required and high bit-accuracy is not critical [S2].
*   **When Not to Use:** When off-axis view quality is paramount [S2].

## Background
The technique is described in a 2002 thesis on variable-detail non-photorealistic illustration [S1, unofficial] and evaluated in a 2003 practical evaluation of volume rendering algorithms [S2]. It was developed to bypass the computational cost of recalculating transformations per rotation in high-performance volume rendering systems [S1, unofficial]. The approach remains effective for interactive visualization despite lower precision compared to integration-based methods [S1, unofficial].

## Sources
[S1] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S2] A Practical Evaluation of Popular Volume Rendering ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/PracticalEvaluationofVolumeRenderingAlgorithms.pdf, fetched 2026-10-29

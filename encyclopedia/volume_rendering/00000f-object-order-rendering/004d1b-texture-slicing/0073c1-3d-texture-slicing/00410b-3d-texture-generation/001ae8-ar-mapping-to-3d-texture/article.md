# AR mapping to 3D texture
## Overview
AR mapping to 3D texture maps scalar field data into a 3D texture using a fixed linear coordinate mapping to avoid non-linear formulae during rendering [S1, unofficial]. It sets itself apart from [3-Pass Texture Mapping with Compositing](1354-3-pass-texture-mapping-with-compositing.md) by using a single pre-mapped texture, and from [3D Texture Generation via Slicing](4891-3d-texture-generation-via-slicing.md) by relying on static texture coordinates that do not require recalculation during rotation [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar field dataset.
*   **Output:** A rendered 2D image.

**Data Structures:**
*   **3D Texture:** A hardware texture object with dimensions matching the dataset resolution. Each texel stores colour (RGB) and opacity (A) values, mapped via a linear coordinate system [S1, unofficial].
*   **Display List:** A precomputed cache of rendering commands representing the parallel polygon geometry, enabling repeated execution without redefinition [S1, unofficial].

**Steps:**
1.  **Define Texture Coordinates:** Assign linear texture coordinates once to the vertices of the parallel polygons that represent the volume slices [S1, unofficial].
2.  **Populate 3D Texture:** Map the scalar field values to the 3D texture by placing colour and opacity directly into the texture components, avoiding non-linear formulae [S1, unofficial].
3.  **Rotate Geometry:** Rotate the set of parallel polygons legally to the desired viewing angle; the texture coordinates remain fixed and do not require recalculation [S1, unofficial].
4.  **Render via Display List:** Execute the display list containing the rotated polygons to generate the final image [S1, unofficial].

**Formulas:**
The mapping is linear. For a voxel at grid index $(i, j, k)$ with dimensions $(N_x, N_y, N_z)$, the texture coordinates $(u, v, w)$ are normalized to $[0, 1]$:
$$ u = \frac{i}{N_x - 1}, \quad v = \frac{j}{N_y - 1}, \quad w = \frac{k}{N_z - 1} $$
This linear mapping places colour and opacity in the 3D texture, avoiding non-linear formulae [S1, unofficial].

**Parameters:**
*   **Framebuffer Resolution:** A colour/RGBA resolution of at least 16 bits or more is desirable for good quality [S2].

**Edge Cases and Pitfalls:**
*   **Precision:** The quality of the display is limited by a lack of bit accuracy in the texture mapping approach [S2].
*   **Accuracy vs. Speed:** The linear estimation method is likely worse than Wilson's depth integration, but visualisations remain effective [S1, unofficial].
*   **Off-Axis Views:** Image quality degrades at off-axis viewing angles [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ar_mapping_to_3d_texture(dataset, dimensions):
    Nx, Ny, Nz = dimensions
    # Step 1: Define linear texture coordinates once for parallel polygons
    u_coords = [i / (Nx - 1) for i in range(Nx)]
    v_coords = [j / (Ny - 1) for j in range(Ny)]
    w_coords = [k / (Nz - 1) for k in range(Nz)]

    # Step 2: Populate 3D texture with colour and opacity
    texture_3d = [[[None for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                scalar = dataset[i][j][k]
                # Transfer function mapping not specified in sources [G]
                colour = (scalar, scalar, scalar)
                opacity = scalar
                texture_3d[i][j][k] = (colour, opacity)

    # Step 3: Rotate polygon set legally
    # Step 4: Execute display list containing rotated polygons
    # Hardware samples 3D texture using fixed texture coordinates [G]
    display_list = [
        ("rotate_geometry", angle),
        ("render_polygons", u_coords, v_coords, w_coords, texture_3d)
    ]
    return execute_display_list(display_list)

def execute_display_list(commands):
    # Precomputed cache execution [S1, unofficial]
    for cmd in commands:
        if cmd[0] == "render_polygons":
            # Trilinear interpolation and alpha blending performed by hardware [G]
            pass
    return rendered_image
```
## Subtopics

### [Gradient-Isosurface Texture Packing](889-gradient-isosurface-texture-packing.md)
Gradient-Isosurface Texture Packing is a data layout strategy for 3D volume textures that stores surface gradients in the RGB components and the original scalar isovalue in the Alpha component. This allows a single texture to serve as both the data source for shading (via interpolated normals) and the classification source (via the isovalue), eliminating the need for a second texture copy or runtime gradient calculation. It sets itself apart from [AR mapping to 3D texture](884-ar-mapping-to-3d-texture.md) by embedding geometric shading information directly into the texture coordinates, and from [Uniform Grid](920-uniform-grid.md) by enabling hardware-accelerated normal interpolation during ray casting.

### [Uniform Grid](920-uniform-grid.md)
A uniform grid is a structured mesh where vertices are spaced uniformly along each axis, with geometry and micro-topology defined implicitly by boundary positions and vertex counts. It maps scalar fields to a regular lattice for volume rendering, building on [AR mapping to 3D texture](884-ar-mapping-to-3d-texture.md) [G]. It differs from [Gradient-Isosurface Texture Packing](889-gradient-isosurface-texture-packing.md) and [Röttger et al. Rendering](938-r-ttger-et-al-rendering.md) by storing explicit scalar values on a regular lattice rather than packing gradients or using alternative rendering primitives [G]. Unlike unstructured meshes, it derives connectivity directly from index arithmetic rather than explicit storage.

### [Röttger et al. Rendering](938-r-ttger-et-al-rendering.md)
Röttger et al. Rendering is an object-order volume rendering technique that utilizes 3D textures and view-port aligned slices to achieve high-quality visualization through pre-integration. It solves the problem of high computational cost and artifacts associated with integrating arbitrary (non-linear) transfer functions during rendering by approximating the volume rendering integral in a pre-computed 3D lookup table. Unlike its siblings, it specifically enables hardware-accelerated interpolation along the ray within a tetrahedral cell to support arbitrary transfer functions, including isosurface effects, which linear transfer functions cannot handle without artifacts.

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** Sub-second rendering times are achieved for moderately-sized datasets [S2]. The cost is dominated by trilinear interpolations and footprint mappings, with a critical screen size where interpolation costs overtake footprint mappings [S2].
*   **Memory:** Storage scales linearly with dataset resolution for the 3D texture [S2].

**Measured Performance:**
*   The method achieves sub-second rendering times for moderately-sized datasets [S2].
*   Quality is limited due to a lack of bit accuracy [S2].

**Scaling:**
*   Handling higher magnifications is possible by relaxing the ray-to-resolution match, though this increases interpolation costs [S2].
*   View frustum culling can help maintain high frame rates [S2].

**Strengths and Limitations:**
*   **Strengths:** High performance, avoids non-linear formulae during rendering, and enables display list caching for repeated geometry [S1, unofficial].
*   **Limitations:** Limited quality due to lack of bit accuracy, linear estimation is likely worse than Wilson's depth integration, and image quality degrades at off-axis views [S1, unofficial][S2].

**When to Use:**
*   Sub-second rendering is required for moderately-sized datasets [S2].
*   Hardware-accelerated texture mapping is available and bit accuracy is not critical [S2].

**When Not to Use:**
*   High bit accuracy is required [S2].
*   Frequent off-axis views are expected, as image quality degrades [S2].
## Background
**Origin:**
The method is described in the context of Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration [S1, unofficial]. It is also evaluated in A Practical Evaluation of Popular Volume Rendering Algorithms [S2].

**History and Development:**
The method leverages OpenGL display lists, a mechanism precomputed and cached for later execution [S1, unofficial]. It is compared against shear-warp and raycasting methods [S2].

**Where it is used:**
Used in high-performance renderers for moderately-sized datasets [S2].

## Sources
[S1] Volume Visualisation Via Variable-Detail Non-Photorealistic Illustration, https://uwspace.uwaterloo.ca/bitstream/10012/1104/1/jlmckinl2002.pdf, fetched 2026-10-26 (unofficial)
[S2] A Practical Evaluation of Popular Volume Rendering ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/PracticalEvaluationofVolumeRenderingAlgorithms.pdf, fetched 2026-10-29

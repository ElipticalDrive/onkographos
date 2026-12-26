# Simple Shader (3D Texture Mapping)
Also called: TMSimpleShader, vzTMSimpleShader

## Overview
The Simple Shader performs basic volume rendering of a 3D scalar field by mapping the volume texture onto polygonal geometry generated from slicing the volumetric data [S1, S2]. It visualizes voxel data by rendering the generated geometry in back-to-front order with the volume texture bound [S1]. Unlike the Tagging Shader, which uses a secondary volume as a stencil to mask regions, or the LUT Shader, which applies transfer functions via a lookup table, the Simple Shader renders the entire volume texture directly [S1]. It builds on [Voxel Volume Rendering](6488-voxel-volume-rendering.md) by utilizing the `vzTMRenderAction` infrastructure to manage the rendering pass and compositing [S1].

## How it works
The method relies on the `vzTMRenderAction` to manage the rendering pass and back-to-front compositing [S1]. The implementation involves creating the shader object, attaching the volume data, and executing the render action [S2].

**Inputs and Outputs:**
*   **Input:** A volume texture of type `vzParameterVolumeTexture` containing the scalar field data [S1, S2].
*   **Output:** A rasterized image of the volume rendered with simple alpha blending [S1].

**Data Structures:**
The core data structure is the `vzParameterVolumeTexture`, which holds the 3D texture data [S1, S2]. The shader itself is an instance of `vzTMSimpleShader`, which inherits from `vzShader` [S2]. The appearance object `vzAppearance` stores the shader and its parameters [S2].

**Steps:**
1.  **Load Volume Data:** Load the volumetric data from a file into a `vzParameterVolumeTexture` object using a loader [S2].
2.  **Create Shader:** Instantiate the `vzTMSimpleShader` [S2].
3.  **Create Appearance:** Create a `vzAppearance` object, passing the shader to its constructor [S2].
4.  **Attach Parameter:** Set the `volume` parameter on the appearance to the loaded `vzParameterVolumeTexture` [S2]. The parameter name must be exactly `"volume"` [S1, S2].
5.  **Generate Geometry:** Generate polygonal geometry from slicing the volumetric geometry as described in the base 3D texture mapping section [S1].
6.  **Render:** Execute the render action [S2]. The geometry is rendered in back-to-front order with the `"volume"` texture bound [S1].

**Formulas:**
The ray equation is $P(t) = O + t \cdot D$, where $O$ is the ray origin, $D$ is the direction, and $t$ is the distance along the ray [G]. The 3D texture is sampled at the ray position to obtain color and alpha values [G]. Front-to-back compositing updates the accumulated color $C$ and alpha $\alpha$ as:
$$C_{out} = C_{in} + (1 - \alpha_{in}) \cdot C_{tex} \cdot \alpha_{tex}$$
$$\alpha_{out} = \alpha_{in} + (1 - \alpha_{in}) \cdot \alpha_{tex}$$
where $C_{tex}$ and $\alpha_{tex}$ are the sampled color and alpha values [G].

**Parameters:**
*   `volume`: Type `vzParameterVolumeTexture`. Specifies the actual volume data to be rendered [S1]. This is the only required parameter for `vzTMSimpleShader` [S1].

**Edge Cases and Pitfalls:**
*   **Blending Order:** The geometry must be rendered in back-to-front order to ensure correct alpha blending [S1].
*   **Texture Binding:** The `"volume"` texture must be bound during the rendering pass [S1].
*   **Data Type:** The volume data must be compatible with the `vzParameterVolumeTexture` type [S1, S2].
*   **Zero Direction Components:** Division by zero occurs if a ray direction component is exactly zero; the implementation must use infinity for the inverse direction to compute correct intersection bounds [G].
*   **Step Size Selection:** A step size that is too large causes aliasing, while a step size that is too small increases computation time; typical values match the voxel spacing or half the voxel spacing [G].

**Pseudocode:**
```python
def render_volume_ray(origin, direction, volume_min, volume_max, volume_texture, step_size):
    # Compute intersection with bounding box using the slab method
    t1 = [(volume_min[i] - origin[i]) / direction[i] for i in range(3)]
    t2 = [(volume_max[i] - origin[i]) / direction[i] for i in range(3)]
    t_enter = max(min(t1[i], t2[i]) for i in range(3))
    t_exit = min(max(t1[i], t2[i]) for i in range(3))

    # If ray misses volume or points away from it
    if t_enter > t_exit or t_exit < 0.0:
        return (0.0, 0.0, 0.0, 0.0)

    # Clamp to volume bounds
    t_start = max(t_enter, 0.0)
    t_end = t_exit

    # Initialize compositing variables (front-to-back)
    r, g, b, a = 0.0, 0.0, 0.0, 0.0
    weight = 1.0

    # March along ray
    t = t_start
    while t < t_end:
        # Sample 3D texture at current position using hardware interpolation [G]
        pos = (origin[0] + t * direction[0],
               origin[1] + t * direction[1],
               origin[2] + t * direction[2])
        R, G, B, A = sample_3d_texture(pos, volume_texture)

        # Front-to-back compositing
        contribution = weight * A
        r += R * contribution
        g += G * contribution
        b += B * contribution
        a += A * weight
        weight *= (1.0 - A)

        t += step_size

    return (r, g, b, a)
```

## Subtopics

### [Tagging Shader](12615-tagging-shader.md)
The Tagging Shader performs volumetric tagging by using a second volume as a 3D stencil buffer to selectively render voxels from a primary data volume. It masks out arbitrary regions in a dataset without modifying the original volume data. Unlike the Simple Shader, which renders the entire volume, this method uses a separate tag texture to control visibility. Choose it when specific anatomical or logical regions must be isolated without altering the source data. See [Tagging Shader](12615-tagging-shader.md).

### vzTMLUTShader
The vzTMLUTShader applies transfer functions to volume data using a 1D lookup table (LUT) mapped to interpolated texel values [S1]. It solves the problem of dynamic color mapping without the overhead of pre-computing colors for each texel [S1]. Unlike the Simple Shader, which renders raw values, this shader maps scalar values to colors via a LUT [S1]. Choose it when specific tissue types or data ranges need to be highlighted via color mapping [S1]. It requires two parameters: `volume` (`vzParameterVolumeTexture`) and `lookup_table` (`vzParameterLookupTable`) [S1]. A key advantage is that when the transfer function changes, only the LUT needs to be downloaded to texture memory, which is faster than re-downloading the entire volume texture [S1]. However, the process is system-dependent in its implementation via OpenGL hardware [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The rendering time depends on the resolution of the generated polygonal geometry and the cost of back-to-front sorting [S1].
*   **Memory Complexity:** Requires storing the `vzParameterVolumeTexture` in GPU memory [S1, S2].
*   **Measured Performance:** Not given in the sources. A 256 MB CT of a human head is rendered using this shader [S1].
*   **Strengths:** Simple implementation; leverages hardware texture interpolation and blending; no custom shading logic required [S1].
*   **Limitations:** No transfer function application; limited visual control compared to LUT or gradient shaders [S1].
*   **When to use:** It is used for straightforward visualization of raw volume data without custom transfer functions [S1].
*   **When not to use:** When specific tissue types or data ranges need to be highlighted via color mapping (use `vzTMLUTShader`) or when masking specific regions is required (use `vzTMTagShader`) [S1].

## Background
The Simple Shader is part of the SGI volumetric rendering toolkit, specifically within the `TMRenderAction` framework [S1]. It is documented in the SGI HTML manual under the Texture Mapping Render Action framework [S1]. The approach builds on the general technique of 3D texture mapping for volume rendering, where the volume is sliced into polygons and rendered with 3D textures [S1]. The `vzTMSimpleShader` class is a built-in shader provided by the toolkit [S1].

## Sources
[S1] Chapter 4. Texture Mapping Render Action, https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch04.html, fetched 2026-10-27
[S2] Chapter 2. Getting Started, https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch02.html, fetched 2026-10-30

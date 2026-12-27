# Multi-Texture Performance Enhancement


## Overview
Multi-Texture Performance Enhancement is a hardware-accelerated technique that reduces the number of draw calls and frame buffer reads in 2D texture-based volume rendering by mapping multiple slice images onto a single polygon using $n$ independent multi-texture units [S1]. It sets itself apart from [Multi-Texture Interpolation](2089-multi-texture-interpolation.md) by prioritizing rendering speed over visual fidelity; while interpolation removes artifacts by computing intermediate slices, this method accepts perspective displacement artifacts in exchange for a theoretical $1/n$ reduction in rendering time and frame buffer access overhead [S1].

## How it works
**Inputs and Outputs:**
- **Input:** $n$ consecutive 2D texture slices representing volume data, where $n$ is the number of available independent multi-texture units [S1].
- **Output:** A single rendered polygon with fragments containing the combined color and alpha values of the $n$ slices, blended into the frame buffer [S1].

**Data Structures:**
- **Texture Images:** $n$ 2D textures, each representing a slice [S1].
- **Polygon:** A single quad representing the bounding box of the slices, with expanded dimensions [S1].
- **Texture Coordinates:** A set of $(s, t)$ coordinates for each of the $n$ texture units, calculated to compensate for perspective displacement [S1].

**Steps:**
1. **Polygon Expansion:** Calculate the required width $w$ and height $h$ of the slice polygon to accommodate the maximum perspective displacement of the outermost slices [S1]. The base dimensions $w_0$ and $h_0$ are increased by $2 \times d \times (n-1)$, where $d$ is the distance between adjacent slices [S1].
   $$ w = w_0 + 2 \cdot d \cdot (n-1) $$
   $$ h = h_0 + 2 \cdot d \cdot (n-1) $$
2. **View Vector Calculation:** For each corner of the slice polygon, compute the view vector $\tilde{v}$ from the camera position $\tilde{c}$ to the corner position $\tilde{b}$ [S1].
   $$ \tilde{v} = (v_x, v_y, v_z)^T = \tilde{c} - \tilde{b} $$
3. **Texture Coordinate Adaptation:** For each texture unit $i$ (where $i=0$ corresponds to the slice in the same plane as the polygon), calculate the projected width $w'_i$ and height $h'_i$ [S1]. The texture coordinates $(s, t)$ at the polygon vertices are adjusted based on the displacement caused by perspective projection [S1]. The displacement in the $s$-direction is $d \frac{v_x}{v_z}$ and in the $t$-direction is $d \frac{v_y}{v_z}$ [S1].
   The texture coordinates for a vertex are given by:
   $$ s = \frac{w'}{w} \left( 1 + \frac{h'}{d} + \frac{h' v_y}{d v_z} \right) $$
   $$ t = \frac{h'}{h} \left( 1 + \frac{w'}{d} + \frac{w' v_x}{d v_z} \right) $$
   The coordinates for the slice in the same plane as the polygon are given by $(1 + \frac{w'}{d}, 1 + \frac{h'}{d})$ at the vertex [S1].
4. **Multi-Texture Combination:** Use the graphics hardware's multi-texturing units to combine the $n$ texture images in one clock cycle [S1]. The hardware combiners compute the resulting fragment color and alpha [S1].
5. **Blending:** Blend the resulting fragment into the frame buffer [S1]. This step replaces the $n$ separate back-to-front alpha blending operations that would be required if each slice were rendered individually, reducing frame buffer reads by a factor of $1/n$ [S1].

**Parameters:**
- $n$: Number of independent multi-texture units. Typical values depend on hardware (e.g., 2 for GeForce 256 [S1]).
- $d$: Distance between adjacent slices [S1].
- $w_0, h_0$: Base width and height of a single slice [S1].

**Edge Cases and Pitfalls:**
- **Perspective Displacement:** Only the slice lying in the same plane as the polygon is drawn at the correct position [S1]. Other slices suffer from perspective displacement, leading to visual artifacts [S1].
- **Texture Coordinate Bounds:** The calculated texture coordinates can exceed the range $[0, 1]$ [S1]. Texel values for coordinates outside this range should be set to zero [S1].
- **Clamping Support:** Hardware extensions like `SGIS_texture_edge_clamp` may not be supported (e.g., on GeForce 256) [S1]. As a workaround, use standard OpenGL clamping and initialize the texture border with zero values [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_multi_texture_coords(slices, camera_pos, num_textures, slice_distance, base_width, base_height, polygon_corners_3d):
    """
    Compute texture coordinates for n slices mapped onto a single expanded polygon.
    
    Args:
        slices: List of n 2D texture images.
        camera_pos: 3D vector (cx, cy, cz) of camera position.
        num_textures: Number of available multi-texture units (n).
        slice_distance: Distance d between adjacent slices.
        base_width: Base width w0 of a single slice.
        base_height: Base height h0 of a single slice.
        polygon_corners_3d: List of 4 corner positions (x, y, z) for the polygon plane.
    
    Returns:
        texture_coords: List of n lists, each containing 4 (s, t) tuples for the polygon vertices.
    """
    # Step 1: Calculate expanded polygon dimensions
    expansion = 2 * slice_distance * (num_textures - 1)
    polygon_width = base_width + expansion
    polygon_height = base_height + expansion
    
    texture_coords = []
    
    # Step 2 & 3: Calculate texture coordinates for each texture unit and vertex
    for i in range(num_textures):
        unit_coords = []
        # Determine the z-offset of the current slice relative to the polygon plane
        slice_z_offset = i * slice_distance
        
        for corner_3d in polygon_corners_3d:
            # Vertex position in 3D space for this slice
            corner_pos = (corner_3d[0], corner_3d[1], corner_3d[2] + slice_z_offset)
            
            # Compute view vector from camera to corner
            view_vector = (
                camera_pos[0] - corner_pos[0],
                camera_pos[1] - corner_pos[1],
                camera_pos[2] - corner_pos[2]
            )
            vx, vy, vz = view_vector
            
            # Guard against division by zero [G]
            if vz == 0:
                vz = 1e-9
            
            # Use base dimensions as projected dimensions w' and h' [S1]
            w_prime = base_width
            h_prime = base_height
            
            # Calculate texture coordinates
            s = (w_prime / polygon_width) * (1 + (h_prime / slice_distance) + (h_prime * vy) / (slice_distance * vz))
            t = (h_prime / polygon_height) * (1 + (w_prime / slice_distance) + (w_prime * vx) / (slice_distance * vz))
            
            unit_coords.append((s, t))
        
        texture_coords.append(unit_coords)
    
    return texture_coords
```

## Subtopics

### [Multi-Texture Correct Blending](4767-multi-texture-correct-blending.md)
Multi-Texture Correct Blending is a hardware-accelerated technique that combines $n$ texture images onto a single polygon so that the resulting fragment blends into the frame buffer with the exact same result as rendering $n$ separate polygons with single textures. It sets itself apart from standard multi-texturing by using register combiners to explicitly compute intermediate blending terms, ensuring mathematical equivalence to sequential polygon rendering.

## Operating characteristics
- **Time Complexity:** Theoretically reduces rendering time by a factor of $1/n$ compared to rendering $n$ separate polygons, as the combination of $n$ texture images is computed in one clock cycle [S1].
- **Memory Complexity:** Reduces frame buffer reads by a factor of $1/n$ because back-to-front alpha blending is performed once for the combined fragment instead of $n$ times [S1].
- **Performance:** The actual speedup depends on the graphics hardware's ability to combine textures in a single clock cycle [S1]. On GeForce 256, this method was demonstrated with $n=2$ [S1].
- **Strengths:** Significant reduction in draw calls and frame buffer access overhead [S1].
- **Limitations:** Visual artifacts due to perspective displacement of non-planar slices [S1]. Requires hardware support for multiple independent texture units [S1].
- **When to use:** When rendering speed is prioritized over visual fidelity, and the number of available multi-texture units is greater than 1 [S1].
- **When not to use:** When high visual accuracy is required, or when the hardware does not support the required number of multi-texture units [S1].

## Background
This technique was described in the context of interactive volume rendering on standard PC graphics hardware, specifically targeting the GeForce 256 [S1]. It leverages the multi-texturing capabilities introduced in early 3D accelerators to optimize the rendering of 2D texture slices [S1].

## Sources
[S1] Interactive Volume Rendering on Standard PC Graphics Hardware, https://courses.cs.duke.edu/spring03/cps296.8/papers/VolVisforPCHardware.pdf, fetched 2026-10-28

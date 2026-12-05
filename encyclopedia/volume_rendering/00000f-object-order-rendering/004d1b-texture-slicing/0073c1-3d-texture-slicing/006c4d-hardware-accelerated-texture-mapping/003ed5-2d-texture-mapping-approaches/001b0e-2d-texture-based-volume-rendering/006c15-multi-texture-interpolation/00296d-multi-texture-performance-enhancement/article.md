# Multi-Texture Performance Enhancement

Also called: Multi-texture speedup, Multi-texture slice packing

## Overview
Multi-Texture Performance Enhancement is a hardware-accelerated technique that reduces the number of draw calls and frame buffer reads in 2D texture-based volume rendering by mapping multiple slice images onto a single polygon using $n$ independent multi-texture units [S1]. It sets itself apart from [Multi-Texture Interpolation](2089-multi-texture-interpolation.md) by prioritizing rendering speed over visual fidelity; while interpolation removes artifacts by computing intermediate slices, this method accepts perspective displacement artifacts in exchange for a theoretical $1/n$ reduction in rendering time and frame buffer access overhead [S1].

## How it works
**Inputs and Outputs:**
- **Input:** $n$ consecutive 2D texture slices (images) representing volume data, where $n$ is the number of available independent multi-texture units.
- **Output:** A single rendered polygon with fragments containing the combined color and alpha values of the $n$ slices, blended into the frame buffer.

**Data Structures:**
- **Texture Images:** $n$ 2D textures, each representing a slice.
- **Polygon:** A single quad representing the bounding box of the slices.
- **Texture Coordinates:** A set of $(s, t)$ coordinates for each of the $n$ texture units, calculated to compensate for perspective displacement.

**Steps:**
1. **Polygon Expansion:** Calculate the required width $w$ and height $h$ of the slice polygon to accommodate the maximum perspective displacement of the outermost slices. The base dimensions $w_0$ and $h_0$ are increased by $2 \times d \times (n-1)$, where $d$ is the distance between adjacent slices [S1].
   $$ w = w_0 + 2 \cdot d \cdot (n-1) $$
   $$ h = h_0 + 2 \cdot d \cdot (n-1) $$
2. **View Vector Calculation:** For each corner of the slice polygon, compute the view vector $\tilde{v}$ from the camera position $\tilde{c}$ to the corner position $\tilde{b}$:
   $$ \tilde{v} = (v_x, v_y, v_z)^T = \tilde{c} - \tilde{b} $$
3. **Texture Coordinate Adaptation:** For each texture unit $i$ (where $i=0$ corresponds to the slice in the same plane as the polygon), calculate the projected width $w'_i$ and height $h'_i$. The texture coordinates $(s, t)$ at the polygon vertices are adjusted based on the displacement caused by perspective projection. The displacement in the $s$-direction is $d \frac{v_x}{v_z}$ and in the $t$-direction is $d \frac{v_y}{v_z}$ [S1].
   
   The texture coordinates for a vertex are given by:
   $$ s = \frac{w'_i}{w} \left( 1 + \frac{h'_i}{d} + \frac{h'_i v_y}{d v_z} \right) $$
   $$ t = \frac{h'_i}{h} \left( 1 + \frac{w'_i}{d} + \frac{w'_i v_x}{d v_z} \right) $$
   Note: The source text contains garbled formulas in equation (2), but the description clarifies that coordinates are adjusted by projecting corners view-dependently [S1]. The coordinates for the slice in the same plane as the polygon are given by $(1 + \frac{w'}{d}, 1 + \frac{h'}{d})$ at the vertex [S1].
4. **Multi-Texture Combination:** Use the graphics hardware's multi-texturing units to combine the $n$ texture images in one clock cycle. The hardware combiners compute the resulting fragment color and alpha [S1].
5. **Blending:** Blend the resulting fragment into the frame buffer. This step replaces the $n$ separate back-to-front alpha blending operations that would be required if each slice were rendered individually, reducing frame buffer reads by a factor of $1/n$ [S1].

**Parameters:**
- $n$: Number of independent multi-texture units. Typical values depend on hardware (e.g., 2 for GeForce 256 [S1]).
- $d$: Distance between adjacent slices.
- $w_0, h_0$: Base width and height of a single slice.

**Edge Cases and Pitfalls:**
- **Perspective Displacement:** Only the slice lying in the same plane as the polygon is drawn at the correct position. Other slices suffer from perspective displacement, leading to visual artifacts [S1].
- **Texture Coordinate Bounds:** The calculated texture coordinates can exceed the range $[0, 1]$. Texel values for coordinates outside this range should be set to zero [S1].
- **Clamping Support:** Hardware extensions like `SGIS_texture_edge_clamp` may not be supported (e.g., on GeForce 256) [S1]. As a workaround, use standard OpenGL clamping and initialize the texture border with zero values [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_multi_texture_slices(slices, camera_pos, num_textures, slice_distance, base_width, base_height):
    """
    Render n slices using multi-texturing performance enhancement.
    
    Args:
        slices: List of n 2D texture images.
        camera_pos: 3D vector (cx, cy, cz) of camera position.
        num_textures: Number of available multi-texture units (n).
        slice_distance: Distance d between adjacent slices.
        base_width: Base width w0 of a single slice.
        base_height: Base height h0 of a single slice.
    """
    # Step 1: Calculate expanded polygon dimensions
    # The polygon must be large enough to contain the projected outermost slices
    expansion = 2 * slice_distance * (num_textures - 1)
    polygon_width = base_width + expansion
    polygon_height = base_height + expansion
    
    # Define the four vertices of the polygon in 3D space
    # Assuming the polygon is centered or positioned appropriately relative to the first slice
    # For simplicity, assume the first slice (index 0) is at z=0, and the polygon covers the expanded area
    # Vertices in local space, then transformed by view/projection matrices by the graphics API
    # Here we calculate texture coordinates for each vertex and each texture unit
    
    vertices = [
        (-polygon_width/2, -polygon_height/2),
        ( polygon_width/2, -polygon_height/2),
        ( polygon_width/2,  polygon_height/2),
        (-polygon_width/2,  polygon_height/2)
    ]
    
    # Step 2 & 3: Calculate texture coordinates for each texture unit and vertex
    texture_coords = [[None for _ in range(4)] for _ in range(num_textures)]
    
    for i in range(num_textures):
        # Determine the z-offset of the current slice relative to the polygon plane
        # Assuming slices are spaced by slice_distance
        slice_z_offset = i * slice_distance
        
        # For each vertex, calculate view vector and texture coordinates
        for v_idx, (vx_local, vy_local) in enumerate(vertices):
            # Vertex position in 3D (assuming polygon is at z=0 for the first slice plane)
            # The actual 3D position depends on the view matrix, but we need the view vector
            # to the corner of the slice. The source defines v as vector from camera to corner.
            # Let's assume the corner of the slice is at (vx_local, vy_local, slice_z_offset)
            # in a coordinate system where the camera is at camera_pos.
            
            corner_pos = (vx_local, vy_local, slice_z_offset)
            view_vector = (
                camera_pos[0] - corner_pos[0],
                camera_pos[1] - corner_pos[1],
                camera_pos[2] - corner_pos[2]
            )
            vx, vy, vz = view_vector
            
            # Avoid division by zero
            if vz == 0:
                vz = 1e-9 # [G] Guard against degenerate view vector
            
            # Calculate projected width and height for this slice
            # The source uses w' and h' which are the projected dimensions.
            # For simplicity, we assume w' and h' are proportional to the base dimensions
            # scaled by perspective. The source formula uses w' and h' directly.
            # If w' and h' are not explicitly given, they might be approximated by w0 and h0
            # scaled by the perspective factor. However, the source formula (2) uses w' and h'.
            # Let's assume w' = w0 and h' = h0 for the slice in the same plane,
            # and adjusted for others. The source is ambiguous on how w' and h' are computed
            # for slices not in the polygon plane. We will use base_width and base_height
            # as a placeholder for w' and h' if not specified, but this is a gap.
            # [G] Assuming w' and h' are the base dimensions for simplicity, 
            # though in practice they should be perspective-projected dimensions.
            w_prime = base_width
            h_prime = base_height
            
            # Calculate texture coordinates
            # Formula from source:
            # s = (w'/w) * (1 + h'/d + (h' * vy) / (d * vz))
            # t = (h'/h) * (1 + w'/d + (w' * vx) / (d * vz))
            
            s = (w_prime / polygon_width) * (1 + (h_prime / slice_distance) + (h_prime * vy) / (slice_distance * vz))
            t = (h_prime / polygon_height) * (1 + (w_prime / slice_distance) + (w_prime * vx) / (slice_distance * vz))
            
            texture_coords[i][v_idx] = (s, t)
    
    # Step 4 & 5: Bind textures and render
    # For each texture unit i, bind slices[i] and set texture coordinates
    for i in range(num_textures):
        bind_texture_unit(i, slices[i])
        set_texture_coordinates(texture_coords[i])
    
    # Draw the single polygon
    draw_polygon(vertices)
```

## Subtopics

### [Multi-Texture Correct Blending](4767-multi-texture-correct-blending.md)
A technique that ensures mathematical equivalence to sequential polygon rendering by using register combiners to explicitly compute intermediate blending terms. Choose this when visual accuracy is critical and artifacts from perspective displacement are unacceptable.

## Operating characteristics
- **Time Complexity:** Theoretically reduces rendering time by a factor of $1/n$ compared to rendering $n$ separate polygons, as the combination of $n$ texture images is computed in one clock cycle [S1].
- **Memory Complexity:** Reduces frame buffer reads by a factor of $1/n$ because back-to-front alpha blending is performed once for the combined fragment instead of $n$ times [S1].
- **Performance:** The actual speedup depends on the graphics hardware's ability to combine textures in a single clock cycle. On GeForce 256, this method was demonstrated with $n=2$ [S1].
- **Strengths:** Significant reduction in draw calls and frame buffer access overhead.
- **Limitations:** Visual artifacts due to perspective displacement of non-planar slices. Requires hardware support for multiple independent texture units.
- **When to use:** When rendering speed is prioritized over visual fidelity, and the number of available multi-texture units is greater than 1.
- **When not to use:** When high visual accuracy is required, or when the hardware does not support the required number of multi-texture units.

## Background
This technique was described in the context of interactive volume rendering on standard PC graphics hardware, specifically targeting the GeForce 256 [S1]. It leverages the multi-texturing capabilities introduced in early 3D accelerators to optimize the rendering of 2D texture slices.

## Sources
[S1] Interactive Volume Rendering on Standard PC Graphics Hardware, https://courses.cs.duke.edu/spring03/cps296.8/papers/VolVisforPCHardware.pdf, fetched 2026-10-28

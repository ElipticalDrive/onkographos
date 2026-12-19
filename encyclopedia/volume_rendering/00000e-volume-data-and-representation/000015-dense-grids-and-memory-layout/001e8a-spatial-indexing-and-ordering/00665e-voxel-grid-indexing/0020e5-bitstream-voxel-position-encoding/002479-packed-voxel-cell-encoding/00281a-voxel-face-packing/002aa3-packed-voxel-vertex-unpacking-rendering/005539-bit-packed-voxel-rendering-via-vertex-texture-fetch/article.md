# Bit-packed Voxel Rendering via Vertex Texture Fetch

Also called: Bit-packed Voxel Rendering

## Overview
Bit-packed Voxel Rendering via Vertex Texture Fetch is a technique for rendering a 128×128×128 voxel grid by packing voxel existence data into 4 separate 128×128 RGBA images, where each pixel's 32 bits represent 32 voxels along the Z-axis [S1, unofficial]. It solves the problem of efficiently rendering millions of voxels without transmitting individual vertex data for empty space, by using vertex texture fetch to sample bitmasks and discard non-existent voxels before rasterization [S1, unofficial]. It differs from standard voxel rendering by packing 3D spatial data into 2D texture bitplanes and using the vertex shader for culling rather than fragment shader ray marching [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid of resolution $N \times N \times N$ (typically $128^3$) [S1, unofficial].
*   **Output:** Rendered voxel geometry on screen [S1, unofficial].

**Data Structures:**
The 3D grid is decomposed into 2D bitplanes [S1, unofficial]. For a grid of size $N=128$, the total number of voxels is $N^3 = 2,097,152$ [S1, unofficial]. Since each pixel in an RGBA texture provides 32 bits (8 bits per channel × 4 channels), one texture image can store $128 \times 128 \times 32 = 524,288$ voxels [S1, unofficial]. Number of textures required = $\lceil 2,097,152 / 524,288 \rceil = 4$ [S1, unofficial]. Each texture is an image of size $128 \times 128$ pixels [S1, unofficial]. Each pixel $(u, v)$ in the texture stores 32 consecutive voxels along the Z-axis [S1, unofficial]. The bits within the pixel (RGBA) correspond to specific Z-coordinates [S1, unofficial].

**Vertex Attributes:**
Two approaches are described for vertex generation [S1, unofficial].
1.  **Explicit Geometry:** Create vertex and normal attributes for each voxel box [S1, unofficial]. Include a parallel attribute containing UV coordinates and bit information (effectively a 3D UV-coordinate) to sample the correct bit in the texture [S1, unofficial]. This is memory-intensive but fast [S1, unofficial].
2.  **Implicit Geometry:** Use a single 3D UV-coordinate attribute plus a vertex index stored in the `.w` component of a `vec4` attribute [S1, unofficial]. The vertex shader calculates vertex positions and normals on the fly based on the UV and index [S1, unofficial].

**Algorithm Steps:**
1.  **Texture Packing:** Convert the 3D voxel grid into 4 separate $128 \times 128$ RGBA images (e.g., PNG) [S1, unofficial]. Map each voxel $(x, y, z)$ to a specific bit in a specific texture [S1, unofficial].
    *   Texture Index $T = \lfloor z / 32 \rfloor$ [S1, unofficial].
    *   Bit Offset $B = z \pmod{32}$ [S1, unofficial].
    *   Pixel Coordinates $(u, v)$ correspond to $(x, y)$ [S1, unofficial].
    *   The bit at position $B$ in the RGBA channels of pixel $(u, v)$ in Texture $T$ indicates voxel existence [S1, unofficial].
2.  **Vertex Setup:** Generate a vertex buffer representing the 8 corners of a unit cube [S1, unofficial]. Attach the 3D UV coordinate attribute (mapping to $x, y, z$) and the vertex index [S1, unofficial].
3.  **Vertex Shader Execution:**
    *   For each vertex, extract the texture index and the specific bit position from the UV/index attributes [S1, unofficial].
    *   Perform **Vertex Texture Fetch**: Sample the corresponding texture at the UV coordinate [S1, unofficial].
    *   **Bit Extraction:** Let $P$ be the sampled pixel value (vec4) [G]. Determine which channel ($R, G, B, A$) corresponds to the bit offset $B$ [G]. Channel index $C = \lfloor B / 8 \rfloor$ [G]. Bit position within channel $b = B \pmod 8$ [G]. Extract the bit value $V_{bit}$ from the channel value $P[C]$ using floating-point division and modulo:
        $$ V_{bit} = \lfloor P[C] \times 255.0 \times 0.5^b \rfloor \pmod 2.0 $$
        [G]
    *   **Culling:**
        *   If $V_{bit} > 0.5$ (bit is set): Project the vertex normally using the standard model-view-projection matrix [S1, unofficial].
        *   If $V_{bit} \approx 0$ (bit is not set): Transform the vertex position to a location behind the near clipping plane (e.g., $z_{clip} < -1.0$ in NDC) so the WebGL pipeline culls it [S1, unofficial].
4.  **Rendering:** Draw the geometry [S1, unofficial]. Switch textures between draw calls if using a single shader loop, or bind all 4 textures and use the texture index attribute to sample the correct one in a single pass (if supported) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_texture(tex, uv):
    # [G] Standard GPU texture fetch returning normalized vec4 [r, g, b, a]
    return [0.0, 0.0, 0.0, 0.0]

def vertex_shader_logic(a_uv, a_vertex_index, voxel_textures, tex_size=128.0, voxels_per_texel=32.0):
    # 1. Determine which texture and bit to sample
    z = a_uv[2]
    texture_index = int(math.floor(z / voxels_per_texel))
    bit_offset = z % voxels_per_texel
    
    # 2. Determine channel and bit within channel
    channel_index = int(math.floor(bit_offset / 8.0))
    bit_in_channel = bit_offset % 8.0
    
    # 3. Sample texture
    uv_normalized = (a_uv[0] / tex_size, a_uv[1] / tex_size)
    pixel = sample_texture(voxel_textures[texture_index], uv_normalized)
    channel_value = pixel[channel_index]
    
    # 4. Extract bit using floating point math
    # channel_value is normalized [0, 1], representing an 8-bit integer [0, 255]
    # Using 255.0 avoids the off-by-one error when channel_value is exactly 1.0
    bit = math.floor(channel_value * 255.0 * (0.5 ** bit_in_channel)) % 2.0
    
    # 5. Culling
    if bit > 0.5:
        # Voxel exists: Project normally
        # [G] Standard cube corner lookup based on vertex index (0-7) and UV grid position
        local_pos = [a_uv[0], a_uv[1], a_uv[2]]
        return [local_pos[0], local_pos[1], local_pos[2], 1.0]
    else:
        # Voxel does not exist: Push behind near clip plane
        return [0.0, 0.0, -2.0, 1.0]
```

**Parameters:**
*   **Grid Resolution:** $128 \times 128 \times 128$ voxels (2 million points) [S1, unofficial].
*   **Texture Format:** 8-bit per channel RGBA, normalized or integer, stored in lossless PNG [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **WebGL Integer Support:** WebGL lacks native bit operations (shift, and, or) and integer support on some Mac drivers; avoid using `int` types and use floating-point sampling and manipulation instead [S1, unofficial].
*   **Vertex Texture Fetch Support:** Not universally supported in all WebGL implementations [S1, unofficial].
*   **Precision:** Floating-point extraction of bits can be sensitive to precision errors; ensure texture values are strictly 0 or 1 [G].

## Subtopics

### [RGBUVQXYZ Voxel Renderer](24590-rgbuvqxyz-voxel-renderer.md)
Encodes 3D coordinates directly into color channels to eliminate index lookups, using a two-bitplane occupancy model. Choose this for massive grid scales (up to 2TB) where memory overhead per voxel must be minimized and sparse traversal is critical.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per vertex for texture fetch and bit extraction [G].
*   **Memory Complexity:** $O(N^3 / 32)$ for texture storage [G].
*   **Performance:** Efficient for sparse grids as empty voxels are culled early; performance depends on vertex texture fetch speed [G].
*   **Strengths:** Low memory overhead for sparse data; efficient culling; simple shader logic [G].
*   **Limitations:** Requires vertex texture fetch support; bit extraction via floating-point math is less efficient than native bit operations; limited to grids where dimensions are multiples of 32 (or require padding) [G].
*   **When to use:** When rendering large, sparse voxel datasets in WebGL where vertex count is high but most voxels are empty [G].
*   **When not to use:** When dense voxel rendering is required (fragment shader ray marching may be better); when vertex texture fetch is not supported [G].

## Background
This technique was proposed in a 2012 Stack Overflow answer by MikaelEmtinger as a solution for rendering animated voxel scenes in WebGL using Three.js or GLOW [S1, unofficial]. It addresses the limitations of WebGL 1.0 regarding integer types and bit operations by leveraging floating-point texture sampling [S1, unofficial]. The method is particularly relevant for hobby projects and real-time visualization of point cloud data streamed from servers [S1, unofficial].

## Sources
[S1] Best way to render a voxel animation using WebGL?, https://stackoverflow.com/questions/12076932/best-way-to-render-a-voxel-animation-using-webgl, fetched 2026-10-28 (unofficial)

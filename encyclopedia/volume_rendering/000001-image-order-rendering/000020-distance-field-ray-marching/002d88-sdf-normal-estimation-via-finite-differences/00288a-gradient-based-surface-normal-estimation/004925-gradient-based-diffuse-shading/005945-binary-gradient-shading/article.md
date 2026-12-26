# Binary Gradient Shading


## Overview
Binary Gradient Shading calculates light intensity based on diffuse or specular reflection by approximating surface normal vectors using 6-connected (face-adjacent) neighbors of surface voxels [S1]. It operates on binary voxel data, enabling a compact 5-bit encoding of the 26 possible normal directions and hardware-accelerated lookup table (LUT) based lighting calculations [S1]. It builds on [Gradient-Based Diffuse Shading](12428-gradient-based-diffuse-shading.md) by quantizing normals to a discrete set derived from binary neighborhood topology.

## How it works
**Inputs and Outputs:**
*   **Input:** A binary voxel dataset (pre-image) where surface voxels are marked with value 1 and background voxels are 0 [S1].
*   **Output:** A rendered image with lighting intensity, where surface normals are encoded in a secondary framebuffer [S1].

**Data Structures:**
*   **Surface Normal Encoding:** Each surface voxel's normal is stored in a single byte (8 bits) [S1].
    *   **Bits 0-4 (5 bits):** Encode the surface normal vector [S1]. There are exactly 26 possible normal directions derived from the 6-connected neighborhood [S1].
    *   **Bits 5-7 (3 bits):** Store an approximation of the surface depth coordinate [S1]. This allows the lighting model to include depth cueing alongside reflection [S1].
*   **Lookup Table (LUT):** A hardware output lookup table mapping the 26 encoded normal values to final light intensity values [S1].
*   **Second Framebuffer:** Stores the encoded surface normal vector values [S1].

**Algorithm Steps:**
1.  **Identify Surface Voxels:** Determine which voxels in the binary dataset are surface voxels (value 1) [S1].
2.  **Estimate Normal Vector:** For each surface voxel, examine its 6-connected (face-adjacent) neighbors [S1]. Initialize a normal vector $\mathbf{n} = (0, 0, 0)$ [G]. For each neighbor, if the neighbor has value 1, add a component to $\mathbf{n}$ in the opposite direction [S1]. Specifically, if the neighbor is at offset $(dx, dy, dz)$ where $dx, dy, dz \in \{-1, 0, 1\}$ and only one is non-zero, add $(-dx, -dy, -dz)$ to $\mathbf{n}$ [G].
3.  **Encode Normal:** Map the resulting sign combination to one of the 26 possible discrete normal values [S1]. Assign the corresponding 5-bit code to the normal field of the output byte [S1].
4.  **Encode Depth:** Store an approximation of the surface depth coordinate in the remaining 3 bits of the byte [S1]. (Not given in the sources how the depth approximation is derived or bit-aligned [G].)
5.  **Store Normal:** Write the 8-bit encoded value (5-bit normal + 3-bit depth) to the second framebuffer [S1].
6.  **Compute Lighting:** Define a lighting function $L(\mathbf{n}, \mathbf{l})$ that computes light intensity based on the surface normal $\mathbf{n}$ and the incident light direction $\mathbf{l}$, including diffuse/specular terms and depth cueing [S1]. Pre-compute $L$ for all 26 possible normal values for the current light direction and lighting model [S1]. Load these computed intensity values into a hardware output lookup table [S1].
7.  **Render:** For each pixel, retrieve the encoded normal/depth byte from the second framebuffer and use it as an index into the LUT to fetch the final light intensity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_binary_gradient_normal(voxel_data, x, y, z):
    """
    Computes the unnormalized normal vector for a surface voxel
    by examining its 6-connected neighbors.
    """
    nx, ny, nz = 0, 0, 0
    for dx, dy, dz in [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]:
        if voxel_data[x+dx, y+dy, z+dz] == 1:
            nx -= dx
            ny -= dy
            nz -= dz
    return (nx, ny, nz)

def map_normal_to_index(normal_vec):
    """
    Maps the sign of the unnormalized normal vector to one of 26 indices.
    """
    sx = 1 if normal_vec[0] > 0 else (-1 if normal_vec[0] < 0 else 0)
    sy = 1 if normal_vec[1] > 0 else (-1 if normal_vec[1] < 0 else 0)
    sz = 1 if normal_vec[2] > 0 else (-1 if normal_vec[2] < 0 else 0)
    if sx == 0 and sy == 0 and sz == 0:
        return 0  # Fallback for isolated voxel; not a valid surface normal
    return (sx + 1) * 9 + (sy + 1) * 3 + (sz + 1) - 1

def encode_normal_and_depth(normal_vec, depth_approx):
    """
    Encodes the normal vector and depth into a single byte.
    """
    normal_index = map_normal_to_index(normal_vec)
    depth_bits = depth_approx & 0x07
    return (depth_bits << 5) | normal_index

def setup_lighting_lut(light_direction):
    """
    Pre-computes light intensity for all 26 normal directions.
    """
    lx, ly, lz = light_direction
    lut = []
    for i in range(26):
        sz = (i % 3) - 1
        sy = ((i // 3) % 3) - 1
        sx = (i // 9) - 1
        normal_vec = (sx, sy, sz)
        # Standard diffuse dot product [G]; specular terms not detailed in sources
        intensity = max(0.0, sx * lx + sy * ly + sz * lz)
        lut.append(intensity)
    return lut

def render_binary_gradient_shading(voxel_data, light_direction):
    """
    Main rendering pipeline for Binary Gradient Shading.
    """
    second_framebuffer = []
    for z in range(voxel_data.depth):
        for y in range(voxel_data.height):
            for x in range(voxel_data.width):
                if voxel_data[x, y, z] == 1:
                    normal_vec = compute_binary_gradient_normal(voxel_data, x, y, z)
                    depth = 0  # Depth approximation step not given in the sources [G]
                    encoded = encode_normal_and_depth(normal_vec, depth)
                    second_framebuffer.append(encoded)
                else:
                    second_framebuffer.append(0)

    lut = setup_lighting_lut(light_direction)

    final_image = []
    for encoded in second_framebuffer:
        normal_index = encoded & 0x1F
        intensity = lut[normal_index]
        final_image.append(intensity)

    return final_image
```

**Parameters:**
*   **Normal Encoding:** 5 bits [S1].
*   **Depth Encoding:** 3 bits [S1].
*   **Total Bits per Normal:** 8 bits (1 byte) [S1].

**Edge Cases and Pitfalls:**
*   **Light Direction Changes:** Changing the light direction or lighting model (e.g., surface reflection coefficients) requires regenerating the lookup table entries rather than recalculating per pixel [S1].
*   **Normal Ambiguity:** The method relies on 6-connected neighbors, limiting normals to 26 discrete directions [S1].
*   **Depth Precision:** Depth cueing precision is limited to 3 bits [S1].

## Operating characteristics
*   **Time Complexity:** Normal computation is $O(1)$ per surface voxel due to the fixed 6-neighbor check [G]. Lighting lookup is $O(1)$ per pixel via the LUT [G]. Total time is linear in the number of surface voxels or pixels [G].
*   **Memory Complexity:** Requires a secondary framebuffer of size equal to the image resolution, storing 1 byte per pixel [S1]. The LUT is small with 26 entries [S1].
*   **Performance:** Fast due to hardware LUT usage [S1]. Avoids per-pixel floating-point dot products [G].
*   **Strengths:** Efficient for binary data; simple hardware implementation; supports depth cueing [S1].
*   **Limitations:** Limited to 26 normal directions; lighting changes require LUT regeneration [S1].
*   **When to Use:** Binary voxel models where performance is critical and lighting changes are infrequent [G].
*   **When Not to Use:** Continuous scalar fields, dynamic lighting, or when high-quality smooth shading is required [G].

## Background
Binary Gradient Shading was introduced in the context of hardware support for binary voxel models [S1]. It is described in the paper "Hardware Support for the Display and Manipulation of Binary Voxel Models" [S1]. The method leverages the discrete nature of binary data to simplify normal estimation and lighting calculation, making it suitable for early hardware implementations with limited floating-point capabilities [G].

## Sources
[S1] Hardware Support for the Display and Manipulation of Binary Voxel Models, https://doi.org/10.2312/eggh/eggh88/103-117, fetched 2026-10-26

# Binary Gradient Shading


## Overview
Binary Gradient Shading calculates light intensity based on diffuse or specular reflection by approximating surface normal vectors using 6-connected (face-adjacent) neighbors of surface voxels [S1]. It restricts normal estimation to binary data, enabling a compact 5-bit encoding of the 26 possible normal directions and hardware-accelerated lookup table (LUT) based lighting calculations [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A binary voxel dataset (pre-image) where surface voxels are marked (value 1) and background voxels are 0 [S1].
*   **Output:** A rendered image with lighting intensity, where surface normals are encoded in a secondary framebuffer [S1].

**Data Structures:**
*   **Surface Normal Encoding:** Each surface voxel's normal is stored in a single byte (8 bits) [S1].
    *   **Bits 0-4 (5 bits):** Encode the surface normal vector [S1]. There are exactly 26 possible normal directions derived from the 6-connected neighborhood [S1].
    *   **Bits 5-7 (3 bits):** Store an approximation of the surface depth coordinate [S1]. This allows the lighting model to include depth cueing alongside reflection [S1].
*   **Lookup Table (LUT):** A hardware output lookup table mapping the 26 encoded normal values to final light intensity values [S1].
*   **Second Framebuffer:** Stores the encoded surface normal vector values [S1].

**Algorithm Steps:**
1.  **Identify Surface Voxels:** Determine which voxels in the binary dataset are surface voxels (value 1) [S1].
2.  **Estimate Normal Vector:** For each surface voxel, examine its 6-connected (face-adjacent) neighbors [S1]. Initialize a normal vector $\mathbf{n} = (0, 0, 0)$ [G]. For each neighbor, if the neighbor has value 1, add a component to $\mathbf{n}$ in the opposite direction [S1]. Specifically, if the neighbor is at offset $(dx, dy, dz)$ where $dx, dy, dz \in \{-1, 0, 1\}$ and only one is non-zero, add $(-dx, -dy, -dz)$ to $\mathbf{n}$ [G]. The resulting vector $\mathbf{n}$ points outward from the surface [G]. Note that the magnitude is not normalized; the direction is determined by the sum of contributions from neighbors [S1].
3.  **Encode Normal:** Map the resulting direction to one of the 26 possible discrete normal values [S1]. Assign the corresponding 5-bit code to the normal field of the output byte [S1].
4.  **Encode Depth:** Calculate or retrieve the depth coordinate for the surface voxel [G]. Pack the 3 most significant bits of this depth approximation into the remaining 3 bits of the output byte [S1].
5.  **Store Normal:** Write the 8-bit encoded value (5-bit normal + 3-bit depth) to the second framebuffer [S1].
6.  **Compute Lighting:** Define a lighting function $L(\mathbf{n}, \mathbf{l})$ that computes light intensity based on the surface normal $\mathbf{n}$ and the incident light direction $\mathbf{l}$, including diffuse/specular terms and depth cueing [S1]. Pre-compute $L$ for all 26 possible normal values for the current light direction and lighting model [S1]. Load these computed intensity values into a hardware output lookup table [S1].
7.  **Render:** For each pixel, retrieve the encoded normal/depth byte from the second framebuffer and use it as an index into the LUT to fetch the final light intensity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_binary_gradient_normal(neighbors_6):
    """
    Computes the unnormalized normal vector for a surface voxel
    by examining its 6-connected neighbors.
    """
    nx, ny, nz = 0, 0, 0
    for val, dx, dy, dz in neighbors_6:
        if val == 1:  # Neighbor has value 1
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
    return (sx + 1) * 9 + (sy + 1) * 3 + (sz + 1)

def encode_normal_and_depth(normal_vec, depth_approx):
    """
    Encodes the normal vector and depth into a single byte.
    """
    normal_index = map_normal_to_index(normal_vec)
    depth_bits = (depth_approx >> 5) & 0x07
    return (depth_bits << 5) | normal_index

def setup_lighting_lut(light_direction, lighting_model):
    """
    Pre-computes light intensity for all 26 normal directions.
    """
    lut = []
    for i in range(26):
        sx = (i // 9) - 1
        sy = ((i % 9) // 3) - 1
        sz = (i % 3) - 1
        normal_vec = (sx, sy, sz)
        intensity = lighting_model.compute_intensity(normal_vec, light_direction)
        lut.append(intensity)
    return lut

def render_binary_gradient_shading(voxel_data, light_direction, lighting_model):
    """
    Main rendering pipeline for Binary Gradient Shading.
    """
    second_framebuffer = []
    for voxel in voxel_data:
        if voxel == 1:  # Surface voxel
            neighbors = get_6_connected_neighbors(voxel)
            normal_vec = compute_binary_gradient_normal(neighbors)
            # Depth approximation step not given in sources [G]
            depth = 0
            encoded = encode_normal_and_depth(normal_vec, depth)
            second_framebuffer.append(encoded)
        else:
            second_framebuffer.append(0)

    lut = setup_lighting_lut(light_direction, lighting_model)

    final_image = []
    for encoded in second_framebuffer:
        normal_index = encoded & 0x1F
        intensity = lut[normal_index]
        final_image.append(intensity)

    return final_image

def get_6_connected_neighbors(voxel):
    """
    Returns list of (value, dx, dy, dz) for 6 face-adjacent neighbors.
    Assumes voxel_data is accessible or passed; here we simulate offsets.
    """
    offsets = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
    return [(1, dx, dy, dz) for dx, dy, dz in offsets]
```

**Parameters:**
*   **Normal Encoding:** 5 bits [S1].
*   **Depth Encoding:** 3 bits [S1].
*   **Total Bits per Normal:** 8 bits (1 byte) [S1].

**Edge Cases and Pitfalls:**
*   **Light Direction Changes:** Changing the light direction or lighting model (e.g., surface reflection coefficients) requires regenerating the lookup table entries rather than recalculating per pixel [S1].
*   **Normal Ambiguity:** The method relies on 6-connected neighbors, limiting normals to 26 discrete directions [S1]. Corner or edge cases where multiple neighbors are surface voxels may result in unnormalized vectors that still map to one of the 26 discrete directions [S1]. The mapping must be consistent [G].
*   **Depth Precision:** Only 3 bits are available for depth, which may lead to coarse depth cueing [S1].

## Operating characteristics
*   **Time Complexity:** Normal computation is $O(1)$ per surface voxel (constant number of neighbors) [G]. Lighting lookup is $O(1)$ per pixel [G]. Total time is linear in the number of surface voxels/pixels [G].
*   **Memory Complexity:** Requires a secondary framebuffer of size equal to the image resolution, storing 1 byte per pixel [S1]. The LUT is small (26 entries) [S1].
*   **Performance:** Fast due to hardware LUT usage [S1]. Avoids per-pixel floating-point dot products [G].
*   **Strengths:** Efficient for binary data; simple hardware implementation; supports depth cueing [S1].
*   **Limitations:** Limited to 26 normal directions; lighting changes require LUT regeneration; coarse depth precision [S1].
*   **When to Use:** Binary voxel models where performance is critical and lighting changes are infrequent [G].
*   **When Not to Use:** Continuous scalar fields, dynamic lighting, or when high-quality smooth shading is required [G].

## Background
Binary Gradient Shading was introduced in the context of hardware support for binary voxel models [S1]. It is described in the paper "Hardware Support for the Display and Manipulation of Binary Voxel Models" [S1]. The method leverages the discrete nature of binary data to simplify normal estimation and lighting calculation, making it suitable for early hardware implementations with limited floating-point capabilities [G].

## Sources
[S1] Hardware Support for the Display and Manipulation of Binary Voxel Models, https://doi.org/10.2312/eggh/eggh88/103-117, fetched 2026-10-26

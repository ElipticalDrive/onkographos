# Multi-Brick Texture Packing (GL RGBA8)
## Overview
Multi-Brick Texture Packing consolidates four independent volumetric bricks into a single `GL_RGBA8` texture resource, assigning one brick to each color channel (R, G, B, A) [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** Four volumetric bricks, each of size $B_x \times B_y \times B_z$ voxels, where each voxel contains a single scalar value (intensity/density) [S1].
*   **Output:** A single 3D texture resource with internal format `GL_RGBA8` (or `GL_BGRA` for upload efficiency) and dimensions $B_x \times B_y \times B_z$ [S1].

**Data Structures:**
The texture memory layout is interleaved by channel, meaning voxels at identical spatial coordinates across the four bricks are stored contiguously in memory [S1].
*   **Channel Mapping:**
    *   Brick 0 $\rightarrow$ Red Channel ($R$) [S1]
    *   Brick 1 $\rightarrow$ Green Channel ($G$) [S1]
    *   Brick 2 $\rightarrow$ Blue Channel ($B$) [S1]
    *   Brick 3 $\rightarrow$ Alpha Channel ($A$) [S1].

**Numbered Steps:**
1.  **Upload Preparation:** Allocate a linear buffer of size $4 \times B_x \times B_y \times B_z$ bytes [S1].
2.  **Channel Packing:** For each voxel index $(i, j, k)$ in the range $[0, B_x-1] \times [0, B_y-1] \times [0, B_z-1]$:
    *   Read scalar value $v_0$ from Brick 0 [S1].
    *   Read scalar value $v_1$ from Brick 1 [S1].
    *   Read scalar value $v_2$ from Brick 2 [S1].
    *   Read scalar value $v_3$ from Brick 3 [S1].
    *   Write the RGBA tuple $(v_0, v_1, v_2, v_3)$ to the linear buffer at offset $(i + j \cdot B_x + k \cdot B_x \cdot B_y) \times 4$ [S1].
3.  **Texture Creation:** Create a 3D texture with `GL_RGBA8` internal format [S1].
4.  **Data Upload:** Upload the linear buffer to the texture using `glTexSubImage3D` or `glTexImage3D` [S1]. Uploading with `GL_BGRA` format and `GL_RGBA8` internal format is faster on some hardware [S1].
5.  **Rendering:** Use four separate fragment programs (or a single program with conditional branching, though four programs are preferred to keep instruction count constant) to sample the texture [S1]. Each program samples only its assigned channel (R, G, B, or A) using the same logical coordinates [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pack_bricks(bricks, Bx, By, Bz):
    buffer = [0] * (4 * Bx * By * Bz)
    for z in range(Bz):
        for y in range(By):
            for x in range(Bx):
                idx = (x + y * Bx + z * Bx * By) * 4
                buffer[idx + 0] = bricks[0][x, y, z]
                buffer[idx + 1] = bricks[1][x, y, z]
                buffer[idx + 2] = bricks[2][x, y, z]
                buffer[idx + 3] = bricks[3][x, y, z]
    return buffer
```

**Formulas:**
The linear index in the upload buffer for voxel $(x, y, z)$ is:
$$ \text{idx} = (x + y \cdot B_x + z \cdot B_x \cdot B_y) \times 4 $$
The memory layout stores the four bricks' voxels at the same spatial offset, interleaved as bytes:
$$ \text{Buffer}[\text{idx} + 0] = \text{Brick}_0[x,y,z] $$
$$ \text{Buffer}[\text{idx} + 1] = \text{Brick}_1[x,y,z] $$
$$ \text{Buffer}[\text{idx} + 2] = \text{Brick}_2[x,y,z] $$
$$ \text{Buffer}[\text{idx} + 3] = \text{Brick}_3[x,y,z] $$ [S1].

**Parameters:**
*   **Brick Size:** The optimal brick size for `GL RGBA8` rendering is $32 \times 32 \times 32$ voxels [S1].
*   **Texture Dimensions:** The resulting texture is $32 \times 32 \times 32$ [S1].

**Edge Cases and Pitfalls:**
*   **Cache Thrashing:** Bricks larger than $32 \times 32 \times 32$ result in textures larger than the GPU texture cache due to the interleaving approach, causing a large performance impact [S1].
*   **Border Handling:** Storing bricks side-by-side (non-interleaved) in `GL RGBA8` avoids cache issues but requires additional overhead for correct border handling to prevent bleeding between adjacent bricks [S1].
*   **Fragment Program Switching:** Using four different fragment programs incurs a potential overhead of switching programs after each brick. Testing indicates this specific overhead has no impact on performance [S1].
## Subtopics

### Brick Map Atlas Packing
A variant that maps world space coordinates to brick indices via a coarse 3D grid of `unsigned int` (R32UI), packing the resulting bricks into a `RGBA8` atlas [S2, unofficial]. It sets itself apart by enabling sparse volume representation and dynamic loading, unlike the fixed dense packing of the primary method [S2, unofficial]. Choose it when memory efficiency for sparse datasets is prioritized over uniform cache behavior [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** On an NVIDIA GeForce 6800 Ultra, `GL RGBA8` with $32 \times 32 \times 32$ bricks yields a frame rate twice as slow as `GL INTENSITY` with $64 \times 32 \times 32$ bricks [S1]. The rendering time becomes CPU-bound for bricks smaller than $32 \times 32 \times 16$ [S1].
*   **Strengths:** Faster data download with `GL_BGRA` format [S1].
*   **Limitations:** Lower rendering speed compared to single-channel intensity textures; strict brick size constraints for optimal cache performance [S1].
*   **When to Use:** When upload bandwidth is a bottleneck and `GL_BGRA` upload is available [S1].
*   **When Not to Use:** When single-channel intensity textures provide better rendering performance; when brick sizes must exceed 32 voxels in any dimension [S1].
## Background
Originating from research on distributed shared memory for roaming large volumes, this technique was tested on NVIDIA GeForce 6800 Ultra hardware, highlighting the importance of cache-aware brick sizing in early GPU architectures [S1].
## Sources
[S1] Distributed Shared Memory for Roaming Large Volumes, https://doi.org/10.1109/tvcg.2006.135, fetched 2026-10-26
[S2] chris-redfield/voxel-engine-webgl2, https://github.com/chris-redfield/voxel-engine-webgl2, fetched 2026-11-05 (unofficial)

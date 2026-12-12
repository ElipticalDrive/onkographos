# Image Texture Atlas Packing

Also called: 2D Texture Atlas Emulation, ImageTextureAtlas, WebGL 1.0 3D Texture Emulation, X3DTexture2DNode

## Overview
Image Texture Atlas Packing is a technique to represent 3D volumetric data (e.g., MRI/CT scans) as a set of 2D image slices arranged into a single 2D texture (atlas) to emulate 3D textures in environments lacking native 3D texture support, such as WebGL 1.0 [S1]. It builds on [Texture Packing and Atlas Organization](11925-texture-packing-and-atlas-organization.md) by mapping logical Z-axis slices into a 2D matrix or channel layout [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of 2D volume slices (voxel data), surface normals (gradient vectors), or transfer function data [S1].
*   **Output:** A single 2D texture (e.g., PNG, Canvas) containing the packed data [S1].

**Data Structures:**
The method relies on the `ImageTextureAtlas` node definition (based on X3D `X3DTexture2DNode`) with the following fields [S1]:
*   `numberOfSlices` (SFInt32): Total number of logical slices [S1].
*   `slicesOverX` (SFInt32): Number of slices along the X-axis of the 2D atlas matrix [S1].
*   `slicesOverY` (SFInt32): Number of slices along the Y-axis of the 2D atlas matrix [S1].
*   `channels` (SFString): Specifies which color channels store data. Default is `"R"` [S1].
*   `sortOrder` (SFString): Tiling order. `"ROW"` (default) tiles Z-axis slices contiguously in the row of the matrix. `"CHANNEL"` stores the next Z-axis slice in the contiguous color channel [S1].
*   `containerField` (SFString): Targets the input field of the parent node (e.g., `'voxels'` for `X3DVolumeDataNode`, `'surfaceNormals'` for `X3DVolumeStyleNode`) [S1].
*   `hideChildren` (SFBool): Hides the atlas from the user but makes it available to be modified via the Canvas API [S1].
*   `repeatS`, `repeatT` (SFBool): Texture wrapping flags, default `TRUE` [S1].
*   `url` (MFSring): URI for the texture source [S1].
*   `metadata`, `textureProperties` (SFNode): Standard X3D metadata and properties [S1].

**Numbered Steps:**
1.  **Arrange Slices:** Pack all 2D slices of the volume into a single 2D image in a matrix configuration [S1]. The dimensions of the atlas are determined by `slicesOverX` and `slicesOverY` [S1]. Each slice occupies a rectangular region within the atlas [G].
2.  **Channel Assignment:** If `channels` contains multiple characters (e.g., `"RGB"`), assign specific logical slices or vector components to specific color channels [S1]. For surface normals, encode the 3-component gradient vector $(X, Y, Z)$ into the RGB channels respectively (R:X, G:Y, B:Z) [S1].
3.  **Shader Coordinate Mapping:** In the fragment shader, reconstruct the logical 3D coordinate $(u, v, w)$ from the physical 2D texture coordinate $(s, t)$ [G].
4.  **Trilinear Interpolation:** Perform trilinear interpolation at the pixel level using the reconstructed 3D coordinate to simulate 3D texture sampling [S1].

**Formulas:**
Let $N_x$ be `slicesOverX`, $N_y$ be `slicesOverY` [S1].
Let $W$ and $H$ be the width and height of the 2D atlas texture [G].
Let $w_s, h_s$ be the width and height of a single slice in the atlas ($w_s = W/N_x, h_s = H/N_y$) [G].
For a logical slice index $k$ (where $0 \le k < \text{numberOfSlices}$) [S1]:
If `sortOrder` is `"ROW"`:
$$ k_x = k \pmod{N_x} $$
$$ k_y = \lfloor k / N_x \rfloor $$
The physical offset for slice $k$ is $(k_x \cdot w_s, k_y \cdot h_s)$ [S1].
If `sortOrder` is `"CHANNEL"`:
The next slice of the atlas in the Z axis direction is stored in the contiguous color channel [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reconstruct_3d_coord(physical_uv, num_slices, slices_over_x, slices_over_y, sort_order, channels):
    """
    Reconstructs logical 3D coordinate (u, v, w) from physical 2D texture coordinate (s, t).
    physical_uv: tuple (s, t) in [0, 1]
    num_slices: int
    slices_over_x, slices_over_y: int
    sort_order: str ('ROW' or 'CHANNEL')
    channels: str (e.g., 'R', 'RGB')
    Returns: (u, v, w) in [0, 1]
    """
    # Determine slice index based on sort order
    if sort_order == "ROW":
        grid_x = int(physical_uv[0] * slices_over_x)
        grid_y = int(physical_uv[1] * slices_over_y)
        grid_x = min(grid_x, slices_over_x - 1)
        grid_y = min(grid_y, slices_over_y - 1)
        slice_index = grid_y * slices_over_x + grid_x
    elif sort_order == "CHANNEL":
        # Evidence states: "the next slice of the atlas in the Z axis direction is stored in the contiguous color channel" [S1].
        # Exact tiling math for multi-channel ROW packing is not specified in the source.
        # Standard implementation distributes slices across channels sequentially.
        num_channels = len(channels)
        slices_per_channel = (num_slices + num_channels - 1) // num_channels
        slice_index = int(physical_uv[0] * slices_over_x)
        # Clamp to valid slice range
        slice_index = min(slice_index, num_slices - 1)
    else:
        slice_index = 0

    # Calculate local UV within the slice
    slice_size_x = 1.0 / slices_over_x
    slice_size_y = 1.0 / slices_over_y
    u = (physical_uv[0] % slice_size_x) / slice_size_x
    v = (physical_uv[1] % slice_size_y) / slice_size_y

    # Normalize slice index to [0, 1] for Z coordinate
    w = slice_index / max(num_slices - 1, 1)

    return (u, v, w)
```

**Parameters:**
*   `sortOrder`: `"ROW"` or `"CHANNEL"`. Default: `"ROW"` [S1].
*   `channels`: String of `'R'`, `'G'`, `'B'`, `'A'`. Default: `"R"` [S1].
*   `WebGL API version`: Designed for WebGL 1.0 compatibility, valid for WebGL 2.0 [S1].

**Edge Cases and Pitfalls:**
*   **GPU Texture Size Limit:** The amount of volume data is restricted by the maximum 2D texture size of the GPU [S1].
*   **Precision Loss:** Using video encoding for 4D data can cause accuracy loss [S1].
*   **Boundary Conditions:** Ensure `slicesOverX` and `slicesOverY` are divisors of the texture dimensions to avoid irregular slice sizes [G].

## Subtopics

### [Mosaic Texture Storage with Multitexturing](19532-mosaic-texture-storage-with-multitexturing.md)
Stores 3D slices in 2D textures by treating RGBA channels as independent single-channel textures and using multiple texture units. Chosen when hardware supports multitexturing but not 3D textures, maximizing capacity beyond single-channel packing.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** $O(N)$ where $N$ is the number of voxels, constrained by the maximum 2D texture resolution [S1].
*   **Performance:** Less memory expensive than full 3D texture storage on WebGL 1.0 hardware. Suitable for mobile devices when combined with MPR, as MPR only samples neighborhood data [S1].
*   **Strengths:** Enables volume rendering on WebGL 1.0; supports dynamic updates via Canvas API; allows native HTML5 transfer function editors [S1].
*   **Limitations:** Limited by 2D texture size; potential precision loss in 4D video-based updates; requires custom shader logic for coordinate reconstruction [S1].

## Background
Originating from the X3D volume rendering component and proposed for WebGL compatibility, this method addresses the lack of 3D texture support in WebGL 1.0 [S1]. It builds on earlier work by Congote et al. (2011) [S1]. It is used in X3DOM for web-based GPU accelerated volume rendering [S1]. The technique supports 4D rendering by encoding time steps into video loops and updating textures via the Canvas API [S1].

## Sources
[S1] Community-driven extensions to the X3D volume rendering component, https://doi.org/10.1145/3055624.3075945, fetched 2026-11-02

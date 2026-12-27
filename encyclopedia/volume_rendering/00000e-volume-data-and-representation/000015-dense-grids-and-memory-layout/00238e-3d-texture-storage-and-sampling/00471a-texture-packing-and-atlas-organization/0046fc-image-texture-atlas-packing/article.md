# Image Texture Atlas Packing

Also called: 2D Texture Atlas Emulation, ImageTextureAtlas, WebGL 1.0 3D Texture Emulation, X3DTexture2DNode

## Overview
Image Texture Atlas Packing is a technique for representing 3D volumetric data (e.g., MRI/CT scans) as a set of 2D image slices arranged into a single 2D texture (atlas) to emulate 3D textures in graphics APIs that lack native 3D texture support, such as WebGL 1.0 [S1]. It builds on the shared principles of dimensionality reduction and coordinate transformation to map logical volume indices to physical 2D texture coordinates [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset defined by dimensions $(D_x, D_y, D_z)$, where $D_z$ is the number of 2D slices [S1]. Optional inputs include surface normal gradients (3-component vectors per voxel) or segmented data [S1].
*   **Output:** A single 2D texture resource (e.g., PNG, Canvas) containing the packed slices, along with metadata defining the packing layout [S1].

**Data Structures:**
The core data structure is the `ImageTextureAtlas` node (based on X3D specification), which contains the following fields [S1]:
*   `metadata` (SFNode): Metadata object.
*   `repeatS` (SFBool): S-axis wrapping behavior. Default TRUE.
*   `repeatT` (SFBool): T-axis wrapping behavior. Default TRUE.
*   `textureProperties` (SFNode): Texture properties node.
*   `url` (MFSString): URI of the texture image.
*   `numberOfSlices` (SFInt32): Total number of slices $D_z$. Default 0.
*   `slicesOverX` (SFInt32): Number of slices packed horizontally in the atlas matrix. Default 0.
*   `slicesOverY` (SFInt32): Number of slices packed vertically in the atlas matrix. Default 0.
*   `hideChildren` (SFBool): Hides the atlas from user view but allows modification. Default TRUE.
*   `channels` (SFString): Characters 'R', 'G', 'B', 'A' specifying which color channels store data. Default "R".
*   `sortOrder` (SFString): "ROW" (default) or "CHANNEL". Determines tiling order.
*   `containerField` (SFString): Targets the input field of the parent node (e.g., 'voxels', 'surfaceNormals') [S1].

**Coordinate Transformation and Packing Logic:**
The method maps logical volume coordinates $(x, y, z)$ to physical texture coordinates $(u, v)$ and channel index $c$ [G].

1.  **Determine Atlas Dimensions:**
    If `slicesOverX` and `slicesOverY` are not provided, they must be calculated to fit $D_z$ slices [G]. Let $N_c$ be the number of active channels (1 to 4) [G]. The total number of slots is $N_c \times \text{slicesOverX} \times \text{slicesOverY} \ge D_z$ [G].

2.  **Map Slice Index to Channel and Position:**
    Let $z$ be the slice index ($0 \le z < D_z$) [G].
    *   If `sortOrder` is "ROW":
        Slices are tiled row-by-row within each channel before moving to the next channel [S1].
        $$ c = \lfloor z / (\text{slicesOverX} \times \text{slicesOverY}) \rfloor $$
        $$ z_{local} = z \pmod{(\text{slicesOverX} \times \text{slicesOverY})} $$
        $$ col = z_{local} \pmod{\text{slicesOverX}} $$
        $$ row = \lfloor z_{local} / \text{slicesOverX} \rfloor $$
    *   If `sortOrder` is "CHANNEL":
        The next slice in the Z axis direction is stored in the contiguous color channel [S1].
        $$ c = z \pmod{N_c} $$
        $$ z_{local} = \lfloor z / N_c \rfloor $$
        $$ col = z_{local} \pmod{\text{slicesOverX}} $$
        $$ row = \lfloor z_{local} / \text{slicesOverX} \rfloor $$

3.  **Map to Texture Coordinates:**
    Let $W$ and $H$ be the width and height of the single 2D slice (in pixels) [G]. Let $T_W$ and $T_H$ be the total width and height of the atlas texture [G].
    $$ u = \frac{col \cdot W + x}{T_W} $$
    $$ v = \frac{row \cdot H + y}{T_H} $$
    *Note: $v$ is typically inverted in OpenGL/WebGL coordinate systems ($v' = 1 - v$) if the texture origin is bottom-left, or adjusted based on the specific texture generation API [G].*

4.  **Sampling in Shader:**
    In the fragment shader, resample the 2D texture and perform trilinear interpolation at the pixel level to simulate 3D texture sampling [S1]. To simulate 3D trilinear interpolation, the shader must:
    *   Identify the two adjacent slices in the Z-dimension ($z$ and $z+1$) [G].
    *   Sample the 2D texture for both slices at $(u, v)$ using the calculated coordinates [G].
    *   Perform linear interpolation between the two sampled values based on the fractional Z-coordinate [G].
    *   Perform standard bilinear interpolation within the 2D slice [G].

**Pseudocode for Packing (Python-like):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pack_volume_to_atlas(volume_data, slices_over_x, slices_over_y, channels="R", sort_order="ROW"):
    """
    volume_data: 3D list of lists of lists indexed as [z][y][x] with dimensions (Dz, Dy, Dx)
    slices_over_x: int, number of slices per row in the atlas
    slices_over_y: int, number of rows of slices in the atlas
    channels: string, e.g., "RGBA"
    sort_order: "ROW" or "CHANNEL"
    Returns: 2D list of lists of lists (Atlas_H, Atlas_W, 4) representing the packed texture
    """
    Dz, Dy, Dx = len(volume_data), len(volume_data[0]), len(volume_data[0][0])
    active_channels = list(channels)
    num_active_channels = len(active_channels)
    
    slots_per_channel = slices_over_x * slices_over_y
    total_capacity = slots_per_channel * num_active_channels
    
    if Dz > total_capacity:
        raise ValueError("Volume size exceeds atlas capacity")

    slice_w, slice_h = Dx, Dy 
    atlas_w = slices_over_x * slice_w
    atlas_h = slices_over_y * slice_h
    
    # Initialize atlas with zeros
    atlas = [[[0.0 for _ in range(4)] for _ in range(atlas_w)] for _ in range(atlas_h)]
    
    for z in range(Dz):
        if sort_order == "ROW":
            c_idx = z // slots_per_channel
            z_local = z % slots_per_channel
        elif sort_order == "CHANNEL":
            c_idx = z % num_active_channels
            z_local = z // num_active_channels
        else:
            raise ValueError("Invalid sort_order")
            
        if c_idx >= num_active_channels:
            break
            
        channel_char = active_channels[c_idx]
        channel_idx = "RGBA".find(channel_char)
        
        row = z_local // slices_over_x
        col = z_local % slices_over_x
        
        y_start = row * slice_h
        x_start = col * slice_w
        
        for y in range(Dy):
            for x in range(Dx):
                atlas[y_start + y][x_start + x][channel_idx] = volume_data[z][y][x]
                
    return atlas
```

**Edge Cases and Pitfalls:**
*   **GPU Texture Size Limits:** The amount of volume data that can be stored in a 2D ImageTextureAtlas is limited by the GPU's 2D texture size limit [S1].
*   **Precision Loss:** Potential loss of accuracy occurs due to the employed video encoding or the refresh time of the texture data [S1].
*   **Channel Usage:** If `channels` includes unused channels (e.g., 'G', 'B', 'A'), ensure the rendering pipeline ignores them or uses them for secondary data (like normals) to avoid interference [S1].

## Subtopics

### [Mosaic Texture Storage with Multitexturing](19532-mosaic-texture-storage-with-multitexturing.md)
Uses RGBA channels as independent single-channel textures and multitexturing to store slices, maximizing GPU capacity on platforms lacking 3D textures. Chosen when hardware supports multitexturing but not 3D textures, and when channel-based packing is insufficient.

## Operating characteristics
*   **Time Complexity:** Packing is $O(D_x \cdot D_y \cdot D_z)$ for data copy [G]. Sampling is $O(1)$ per pixel with constant overhead for coordinate transformation [G].
*   **Memory Complexity:** $O(D_x \cdot D_y \cdot 4)$ for the 2D texture, regardless of $D_z$, provided $D_z$ fits within the channel/slice matrix capacity [G].
*   **Strengths:** Compatible with WebGL 1.0; leverages standard 2D texture hardware; allows dynamic updates via the Canvas API [S1].
*   **Limitations:** Limited by 2D texture size; complex coordinate math in shaders; potential precision loss in 4D video-based updates [S1].
*   **When to Use:** WebGL 1.0 environments; web-based volume rendering; dynamic data updates via HTML5 Canvas [S1].
*   **When Not to Use:** WebGL 2.0+ environments where native 3D textures are supported [S1].

## Background
Originating from the X3D volume rendering component and proposed by Congote et al. (2011), this method addresses the lack of 3D texture support in WebGL 1.0 [S1]. It was integrated into X3DOM to enable web-based GPU-accelerated volume rendering [S1]. The technique allows for 4D rendering by creating an atlas for each time step, encoding them into a video loop, playing it in a hidden HTML5 `<video>` element, and updating the texture via a JavaScript timer linked to a dynamic Canvas [S1]. It is used in medical imaging (MPR) and scientific visualization where web compatibility is critical [S1].

## Sources
[S1] Community-driven extensions to the X3D volume rendering component, https://doi.org/10.1145/3055624.3075945, fetched 2026-11-02

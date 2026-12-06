# 3D Texture Upload — 3D Texture Upload for Volume Data, GL_TEXTURE_3D volume upload, Volume Texture Binding

Also called: 3D Texture Creation from 3D Array, TextureObject3D.FromData, stackImages

## Overview
This method converts raw volumetric scalar fields from host memory into a GPU-resident 3D texture object suitable for direct sampling in shaders. It solves the problem of transferring dense grid data (e.g., medical imaging or simulation results) from CPU arrays to GPU texture units. Unlike [Volume Atlas Texture Update](7157-volume-atlas-texture-update.md) which manages multiple volumes in a single texture, or [Volume Texture Ping-Pong Swap](13951-volume-texture-ping-pong-swap.md) which handles double-buffering for simulation steps, this method focuses on the initial creation and upload of a standard `GL_TEXTURE_3D` (or equivalent Direct3D 11 `Texture3D`) from raw scalar fields [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D array of scalar values (e.g., `float[,,]` or nested arrays) representing the volume data.
*   **Output:** A GPU texture object (e.g., `Texture3D`) and a Shader Resource View (SRV) or texture handle ready for sampling.

**Data Structures and Layout:**
The method requires flattening the 3D array into a 1D buffer. The memory layout depends on the source implementation but generally follows a specific stride order.
*   **Layout A (x-fastest):** Memory order is x-fastest, y-middle, z-slowest. Stride Y = $sizeX$, Stride Z = $sizeX \times sizeY$ [S1, unofficial].
*   **Layout B (Direct3D 11 specific):** The `DataBox` pitch is calculated as $Width \times 4$ bytes (for R32_Float) and RowPitch as $Width \times Height \times 4$ bytes [S2, unofficial].

**Parameters:**
*   **Format:** Typically `R32_Float` for high-precision scalar fields [S2, unofficial].
*   **Dimensions:** Width, Height, Depth derived from the input array dimensions. Note that API definitions may swap Height and Depth relative to array indices [S2, unofficial].
*   **Mip Levels:** Set to 1 for standard volume rendering [S1, S2, unofficial].

**Numbered Steps:**
1.  **Dimension Extraction:** Determine the dimensions of the input volume.
    *   Let $sizeX = Data.GetLength(0)$
    *   Let $sizeY = Data.GetLength(1)$
    *   Let $sizeZ = Data.GetLength(2)$
    *   *Note:* In some API descriptions, Height maps to $sizeZ$ and Depth maps to $sizeY$ [S2, unofficial].
2.  **Flattening:** Iterate through the 3D array and write values into a 1D buffer.
    *   The iteration order is critical. One common pattern iterates $y$, then $z$, then $x$ to fill the buffer [S2, unofficial].
    *   Another pattern iterates $z$, then $y$, then $x$ assuming an x-fastest memory layout [S1, unofficial].
3.  **Buffer Allocation:** Allocate a contiguous memory block (e.g., `Uint8Array` or `DataStream`) of size $sizeX \times sizeY \times sizeZ \times sizeof(element)$ [S1, S2, unofficial].
4.  **Texture Description:** Create a texture description structure specifying:
    *   Format (e.g., `R32_Float`)
    *   Width, Height, Depth
    *   Usage (e.g., `Default`)
    *   Bind Flags (e.g., `ShaderResource`)
    *   Mip Levels (1) [S2, unofficial].
5.  **Data Box Construction:** Create a `DataBox` (or equivalent) containing the flattened data stream and pitch information.
    *   Pitch = $Width \times sizeof(element)$
    *   RowPitch = $Width \times Height \times sizeof(element)$ [S2, unofficial].
6.  **Texture Creation:** Construct the 3D texture object using the device, description, and data box [S2, unofficial].
7.  **Shader Resource View (SRV):** Create an SRV description with:
    *   Dimension: `Texture3D`
    *   Format: Matching the texture
    *   Mip Levels: 1
    *   Most Detailed Mip: 0
    *   Array Size: 1 [S2, unofficial].
8.  **SRV Construction:** Construct the SRV from the device, texture, and description [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def upload_volume_texture(data_3d, device):
    """
    Uploads a 3D scalar field to a GPU texture.
    data_3d: nested list or array [x][y][z] or [x, y, z]
    device: rendering context object
    """
    # 1. Extract dimensions
    # Assuming data_3d is indexed as [x][y][z]
    size_x = len(data_3d)
    size_y = len(data_3d[0])
    size_z = len(data_3d[0][0])
    
    # 2. Flatten data
    # Method A: x-fastest, y-middle, z-slowest (from S1)
    flat_buffer = []
    for z in range(size_z):
        for y in range(size_y):
            for x in range(size_x):
                flat_buffer.append(data_3d[x][y][z])
                
    # Method B: y-loop, z-loop, x-loop (from S2)
    # flat_buffer = [0.0] * (size_x * size_y * size_z)
    # i = 0
    # for y in range(size_y):
    #     for z in range(size_z):
    #         for x in range(size_x):
    #             flat_buffer[i] = data_3d[x, y, z]
    #             i += 1

    # 3. Create Texture Description
    # Note: API may swap Height/Depth mapping relative to array indices
    tex_desc = {
        'width': size_x,
        'height': size_z,  # Mapping from S2: Height = Data.GetLength(2)
        'depth': size_y,   # Mapping from S2: Depth = Data.GetLength(1)
        'format': 'R32_Float',
        'mip_levels': 1,
        'usage': 'Default',
        'bind_flags': 'ShaderResource'
    }
    
    # 4. Calculate Pitches (for R32_Float, 4 bytes per element)
    pitch = tex_desc['width'] * 4
    row_pitch = tex_desc['width'] * tex_desc['height'] * 4
    
    # 5. Create Data Box
    data_box = {
        'data': flat_buffer,
        'pitch': pitch,
        'row_pitch': row_pitch
    }
    
    # 6. Create Texture Object
    texture = device.create_texture_3d(tex_desc, data_box)
    
    # 7. Create Shader Resource View
    srv_desc = {
        'dimension': 'Texture3D',
        'format': tex_desc['format'],
        'mip_levels': 1,
        'most_detailed_mip': 0,
        'array_size': 1
    }
    srv = device.create_shader_resource_view(texture, srv_desc)
    
    return texture, srv
```

**Edge Cases and Pitfalls:**
*   **Dimension Swapping:** APIs like Direct3D 11 may map array dimensions to texture dimensions differently than expected (e.g., Height vs Depth) [S2, unofficial].
*   **Memory Layout Mismatch:** The iteration order used to flatten the array must match the stride/pitch expectations of the GPU API. Mismatched strides cause visual artifacts or crashes [S1, S2, unofficial].
*   **Precision:** Using `R32_Float` ensures precision but increases memory usage. `R8_UNORM` may be used for 8-bit data but requires normalization [S2, unofficial].

## Subtopics

### [Volume Texture Generation](7099-volume-texture-generation.md)
Converts raw volumetric data into a GPU-compatible 3D texture object for direct sampling in shaders. It prepares host-side scalar fields for rendering by organizing data into 3D arrays, mapping values to the range $[0, 255]$, and converting to a raw buffer format. Unlike [Texture Streaming](9041-texture-streaming.md) which manages memory bandwidth for large datasets, or [VTC 3D Texture De-interleaving](13884-vtc-3d-texture-de-interleaving.md) which handles specific vendor formats, this method focuses on the initial creation of a standard `GL_TEXTURE_3D` from raw scalar fields.

### [Texture Streaming](9041-texture-streaming.md)
Texture streaming renders 4D volumetric data (3D spatial dimensions plus time) when the total dataset exceeds available graphics memory. It solves the memory constraint by allocating a single 3D texture and sequentially uploading individual timesteps from main memory to the GPU for each frame. Unlike caching all timesteps in VRAM, this method trades increased CPU-GPU bus traffic for reduced graphics memory usage.

### [VTC 3D Texture De-interleaving](13884-vtc-3d-texture-de-interleaving.md)
VTC 3D Texture De-interleaving converts NVIDIA's VTC-ordered block-compressed 3D texture data into a contiguous slice-by-slice layout for GPU upload. It solves the problem where DXT volumes were incorrectly treated as 2D textures, causing sampling artifacts. It sets itself apart from generic volume uploads by specifically handling the spatial interleaving of compressed blocks across depth layers defined in the `NV_texture_compression_vtc` specification.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the total number of voxels, due to the linear flattening and upload process.
*   **Memory Complexity:** $O(N)$ for the host-side buffer and the GPU texture storage.
*   **Performance:** Upload speed is limited by the CPU-GPU bus bandwidth. For large volumes, this can be a bottleneck [S2, unofficial].
*   **Strengths:** Simple implementation; direct mapping of scalar fields to texture units.
*   **Limitations:** Requires full volume upload for each frame if data changes; not suitable for very large datasets without streaming [S2, unofficial].
*   **When to Use:** Static volumes or small dynamic volumes where simplicity is preferred over optimization.
*   **When Not to Use:** Large dynamic volumes requiring frequent updates; use [Texture Streaming](9041-texture-streaming.md) instead.

## Background
This method is a fundamental technique in volume rendering pipelines, enabling the transfer of scalar field data from CPU memory to GPU texture units for hardware-accelerated sampling. It is commonly used in medical imaging and scientific visualization applications [S1, S2, unofficial].

## Sources
[S1] arisetiawan4601/dicom-volume-renderer, https://github.com/arisetiawan4601/dicom-volume-renderer, fetched 2026-10-27 (unofficial)
[S2] 3D Texture Only interpolates on Y-Axis, https://gamedev.stackexchange.com/questions/166205, fetched 2026-10-29 (unofficial)

# 3D Texture Upload — 3D Texture Upload for Volume Data, GL_TEXTURE_3D volume upload, Volume Texture Binding

Also called: 3D Texture Creation from 3D Array, 3D Texture Upload for Volume Data, TextureObject3D.FromData, stackImages

## Overview
This method converts a 3D image stack from a nested array structure into a flat 1D buffer for GPU upload [S1, unofficial]. It creates a `Texture3D` object and a Shader Resource View (SRV) from host-side scalar data [S2, unofficial]. Unlike [Volume Atlas Texture Update](7157-volume-atlas-texture-update.md) which manages multiple volumes in a single texture, or [Volume Texture Ping-Pong Swap](13951-volume-texture-ping-pong-swap.md) which handles double-buffering for simulation steps, this method focuses on the initial creation and upload of a standard 3D texture from raw scalar fields [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D array of scalar values (e.g., nested arrays or `float[,,]`) [S1, S2, unofficial].
*   **Output:** A GPU texture object and a Shader Resource View (SRV) ready for sampling [S1, S2, unofficial].

**Data Structures and Layout:**
The method requires flattening the 3D array into a 1D buffer [S1, S2, unofficial]. The memory layout follows an x-fastest, y-middle, z-slowest order [S1, unofficial]. For Direct3D 11, the `DataBox` uses a `DataStream` wrapping the flattened array and a `DataBox` struct containing pitch values [S2, unofficial].

**Numbered Steps:**
1.  **Dimension Extraction:** Initialize size variables: $sizeX = Data.GetLength(0)$, $sizeY = Data.GetLength(1)$, $sizeZ = Data.GetLength(2)$ [S1, S2, unofficial].
2.  **Buffer Allocation:** Allocate a contiguous buffer of size $sizeX \times sizeY \times sizeZ$ elements, where each element is 1 byte for `Uint8Array` [S1, unofficial] or 4 bytes for `R32_Float` [S2, unofficial].
3.  **Flattening:** Iterate $y$ from 0 to $sizeY$, then $z$ from 0 to $sizeZ$, then $x$ from 0 to $sizeX$, assigning `FlatData[i++] = Data[x, y, z]` [S2, unofficial].
4.  **Data Box Construction:** Create a `DataBox` with Pitch equal to $Width \times 4$ and RowPitch equal to $Width \times Height \times 4$ [S2, unofficial].
5.  **Texture Creation:** Construct the `Texture3D` object using the device, description, and `DataBox` [S2, unofficial].
6.  **SRV Description:** Create a `ShaderResourceViewDescription` with Dimension `Texture3D`, Format matching the texture, MipLevels 1, MostDetailedMip 0, ArraySize 1, CubeCount 1, and ElementCount 1 [S2, unofficial].
7.  **SRV Construction:** Construct the `ShaderResourceView` from the device, texture, and description [S2, unofficial].

**Formulas:**
*   Stride Y = $sizeX$
*   Stride Z = $sizeX \times sizeY$
*   Pitch = $Width \times 4$ bytes
*   RowPitch = $Width \times Height \times 4$ bytes

**Parameters:**
*   **Format:** `R32_Float` [S2, unofficial].
*   **Dimensions:** Width = $sizeX$, Height = $sizeZ$, Depth = $sizeY$ (API mapping swaps Height and Depth relative to array indices) [S2, unofficial].
*   **Mip Levels:** 1 [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Dimension Swapping:** APIs like Direct3D 11 may map array dimensions to texture dimensions differently than expected (e.g., Height vs Depth) [S2, unofficial].
*   **Memory Layout Mismatch:** The iteration order used to flatten the array must match the stride/pitch expectations of the GPU API [S1, S2, unofficial].
*   **Precision:** Using `R32_Float` ensures precision but increases memory usage [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def upload_volume_texture(data_3d, device):
    """
    Uploads a 3D scalar field to a GPU texture.
    data_3d: nested list or array indexed as [x][y][z]
    device: rendering context object with create_texture_3d and create_shader_resource_view methods
    """
    # 1. Extract dimensions
    size_x = len(data_3d)
    size_y = len(data_3d[0])
    size_z = len(data_3d[0][0])
    
    # 2. Allocate buffer (4 bytes per float for R32_Float)
    flat_buffer = [0.0] * (size_x * size_y * size_z)
    
    # 3. Flatten data (y-fastest outer loop, x-fastest inner loop)
    i = 0
    for y in range(size_y):
        for z in range(size_z):
            for x in range(size_x):
                flat_buffer[i] = data_3d[x][y][z]
                i += 1
                
    # 4. Create Texture Description
    tex_desc = {
        'width': size_x,
        'height': size_z,
        'depth': size_y,
        'format': 'R32_Float',
        'mip_levels': 1,
        'usage': 'Default',
        'bind_flags': 'ShaderResource'
    }
    
    # 5. Calculate Pitches (4 bytes per float element)
    pitch = tex_desc['width'] * 4
    row_pitch = tex_desc['width'] * tex_desc['height'] * 4
    
    # 6. Create Data Box
    data_box = {
        'data': flat_buffer,
        'pitch': pitch,
        'row_pitch': row_pitch
    }
    
    # 7. Create Texture Object
    texture = device.create_texture_3d(tex_desc, data_box)
    
    # 8. Create Shader Resource View
    srv_desc = {
        'dimension': 'Texture3D',
        'format': tex_desc['format'],
        'mip_levels': 1,
        'most_detailed_mip': 0,
        'array_size': 1,
        'cube_count': 1,
        'element_count': 1
    }
    srv = device.create_shader_resource_view(texture, srv_desc)
    
    return texture, srv
```

## Subtopics

### [Volume Texture Generation](7099-volume-texture-generation.md)
Volume Texture Generation converts raw volumetric data into a GPU-compatible 3D texture object for direct sampling in shaders. It prepares host-side scalar fields for rendering by organizing data into 3D arrays, mapping values to the range $[0, 255]$, and converting to a raw buffer format. Unlike [Texture Streaming](9041-texture-streaming.md) which manages memory bandwidth for large datasets, or [VTC 3D Texture De-interleaving](13884-vtc-3d-texture-de-interleaving.md) which handles specific vendor formats, this method focuses on the initial creation of a standard `GL_TEXTURE_3D` from raw scalar fields.

### [Texture Streaming](9041-texture-streaming.md)
Texture streaming renders 4D volumetric data (3D spatial dimensions plus time) when the total dataset exceeds available graphics memory. It solves the memory constraint by allocating a single 3D texture and sequentially uploading individual timesteps from main memory to the GPU for each frame. Unlike caching all timesteps in VRAM, this method trades increased CPU-GPU bus traffic for reduced graphics memory usage.

### [VTC 3D Texture De-interleaving](13884-vtc-3d-texture-de-interleaving.md)
VTC 3D Texture De-interleaving converts NVIDIA's VTC-ordered block-compressed 3D texture data into a contiguous slice-by-slice layout for GPU upload. It solves the problem where DXT volumes were incorrectly treated as 2D textures, causing sampling artifacts. It sets itself apart from generic volume uploads by specifically handling the spatial interleaving of compressed blocks across depth layers defined in the `NV_texture_compression_vtc` specification.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] arisetiawan4601/dicom-volume-renderer, https://github.com/arisetiawan4601/dicom-volume-renderer, fetched 2026-10-27 (unofficial)
[S2] 3D Texture Only interpolates on Y-Axis, https://gamedev.stackexchange.com/questions/166205, fetched 2026-10-29 (unofficial)

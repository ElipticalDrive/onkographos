# GPU Data Layout
## Overview
GPU Data Layout organizes volumetric data and auxiliary rendering resources in GPU memory for raycasting and sampling [S1, S2, unofficial]. It maps CPU-side voxel data and octree structures to GPU textures while respecting hardware resolution limits [S2, unofficial]. It differs from [Tiled 2D Texture Storage for 3D Fields](2740-tiled-2d-texture-storage-for-3d-fields.md) by using native 3D texture objects rather than packing 3D data into 2D tile arrays, and from [CUDA-accelerated Vector Field Reading with Magnitude](2581-cuda-accelerated-vector-field-reading-with-magnitude.md) by focusing on scalar field loading rather than precomputing vector magnitudes [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Raw volumetric scalar data (host memory), bounding box coordinates, and optional procedural noise data [S1, S2, unofficial].
*   **Output:** Bound texture IDs, framebuffer objects, and transform mappings ready for GPU sampling [S1, unofficial].

**Data Structures:**
The implementation maintains specific arrays and IDs to manage GPU resources [S1, unofficial]:

1.  **Texture Objects Array (`TextureObjects`):** An array of 5 unsigned integers storing OpenGL texture IDs [S1, unofficial]:
    *   Index 0: 3D scalar texture (primary volume) [S1, unofficial].
    *   Index 1: 1D color table [S1, unofficial].
    *   Index 2: 1D opacity table [S1, unofficial].
    *   Index 3: 2D grabbed depth buffer [S1, unofficial].
    *   Index 4: 2D color buffer [S1, unofficial].
2.  **Framebuffers:**
    *   `FrameBufferObject`: Unsigned integer ID for the primary offscreen framebuffer object [S1, unofficial].
    *   `MaxValueFrameBuffer` and `MaxValueFrameBuffer2`: Two unsigned integer framebuffer IDs used for ping-pong accumulation in Maximum Intensity Projection (MIP) mode [S1, unofficial].
    *   `DepthRenderBufferObject`: Unsigned integer ID for the depth renderbuffer attached to the framebuffer [S1, unofficial].
3.  **Geometry:**
    *   `BoundingBox`: A `double` array of size `[8][3]` storing the world coordinates of the 8 corners of the dataset bounding box [S1, unofficial].
4.  **Auxiliary Data:**
    *   `NoiseTexture`: Float array storing procedural noise data for speckle reduction [S1, unofficial].
    *   `NoiseTextureSize`: Integer specifying the 1D dimension size of the noise texture [S1, unofficial].
    *   `NoiseTextureId`: Unsigned integer OpenGL ID for the noise texture [S1, unofficial].
    *   `TextureCoord_1toN`: Array of transform pointers mapping texture coordinates from the primary volume to additional volumes [S1, unofficial].

**Steps:**
1.  **Validate Input Data:** Ensure the input scalar data is either single-component or four-component unsigned char (RGBA) [S1, unofficial]. If four-component, verify that components are not independent if additive blending is not used [S1, unofficial]. Additive blending is restricted to single-component scalars [S1, unofficial].
2.  **Allocate 3D Texture:** Create a 3D texture object and map the linear index $I$ of the voxel data to 3D coordinates $(x, y, z)$ using $x = I \bmod W$, $y = \lfloor I / W \rfloor \bmod H$, $z = \lfloor I / (W \times H) \rfloor$ [G]. Do not use 1D textures due to GPU resolution limits [S2, unofficial]. Modern GPUs support up to 16,000 texels per dimension [S2, unofficial]. 2D textures can support up to 256 million cells ($16,000 \times 16,000$) [S2, unofficial].
3.  **Upload Data:** Transfer the scalar values from host memory to the allocated 3D texture [S2, unofficial].
4.  **Bind Auxiliary Textures:** Store the 1D color and opacity lookup table IDs in `TextureObjects[1]` and `TextureObjects[2]` respectively [S1, unofficial].
5.  **Setup Framebuffers:** Initialize `FrameBufferObject` for rendering and `DepthRenderBufferObject` for depth attachment [S1, unofficial]. Initialize `MaxValueFrameBuffer` and `MaxValueFrameBuffer2` for ping-pong accumulation in MIP mode [S1, unofficial].
6.  **Handle Additional Volumes:** If multiple volumes are present, configure `TextureCoord_1toN` transforms to map coordinates from the primary volume to additional volumes [S1, unofficial].
7.  **Update Neighbor Pools (Variant Specific):** In octree-based layouts, map CPU octree pools to GPU textures [S2, unofficial]. Pack parent-child (`Gp`) and depth information into one texture, and neighbor information (`G3`) into another [S2, unofficial]. Render the `G3` texture from the `Gp` texture upon updates to avoid storing `G3` on the CPU [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_gpu_data_layout(volume_data, bounds, noise_data=None):
    """
    Sets up GPU data structures for volume rendering.
    volume_data: array of shape (D, H, W) or (D, H, W, 4)
    bounds: list of 6 floats [xmin, xmax, ymin, ymax, zmin, zmax]
    noise_data: optional array for speckle reduction
    """
    # 1. Validate data type
    if len(volume_data.shape) == 4:
        assert volume_data.shape[3] == 4, "4-component data must be RGBA"
        assert volume_data.dtype == "uint8", "4-component data must be unsigned char"
    elif len(volume_data.shape) == 3:
        pass # Single component allowed
    else:
        raise ValueError("Unsupported data dimensions")

    # 2. Allocate 3D Texture
    # Map linear index I to 3D coordinates (x, y, z)
    # x = I % W, y = (I // W) % H, z = I // (W * H)
    W, H, D = volume_data.shape[2], volume_data.shape[1], volume_data.shape[0]
    # Avoid 1D textures due to resolution limits [S2, unofficial]
    # Modern GPUs support up to 16,000 texels per dimension [S2, unofficial]
    texture_id = create_texture_3d(W, H, D)
    # Upload data to GPU texture (driver-specific call) [G]

    # 3. Setup Bounding Box
    # Store world coordinates of 8 corners
    x0, x1, y0, y1, z0, z1 = bounds
    bbox_array = [
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]
    ]

    # 4. Setup Auxiliary Textures
    color_table_id = create_texture_1d()
    opacity_table_id = create_texture_1d()
    texture_objects = [texture_id, color_table_id, opacity_table_id, 0, 0]

    # 5. Setup Framebuffers
    fbo_id = create_framebuffer()
    depth_rb_id = create_renderbuffer()
    mip_fbo_1 = create_framebuffer()
    mip_fbo_2 = create_framebuffer()

    # 6. Setup Noise Texture (if provided)
    noise_id = 0
    noise_size = 0
    if noise_data is not None:
        noise_id = create_texture_1d(len(noise_data))
        noise_size = len(noise_data)
        # Upload noise data to GPU texture (driver-specific call) [G]

    # 7. Update Neighbor Pools (Variant Specific)
    # In octree layouts, pack Gp (parent/child/depth) and G3 (neighbors) into separate textures
    # and render G3 from Gp upon updates [S2, unofficial]

    return {
        "TextureObjects": texture_objects,
        "FrameBufferObject": fbo_id,
        "DepthRenderBufferObject": depth_rb_id,
        "MaxValueFrameBuffer": mip_fbo_1,
        "MaxValueFrameBuffer2": mip_fbo_2,
        "BoundingBox": bbox_array,
        "NoiseTexture": noise_data,
        "NoiseTextureSize": noise_size,
        "NoiseTextureId": noise_id
    }

def create_texture_3d(width, height, depth):
    return {"type": "3D", "width": width, "height": height, "depth": depth}

def create_texture_1d(size=1):
    return {"type": "1D", "size": size}

def create_framebuffer():
    return {"type": "framebuffer"}

def create_renderbuffer():
    return {"type": "renderbuffer"}
```

## Subtopics

### [GPU Texture Loading](2473-gpu-texture-loading.md)
GPU Texture Loading transfers volumetric scalar data from host memory to GPU 3D textures for subsequent raycasting or sampling. It solves the problem of preparing raw voxel data for hardware-accelerated interpolation by handling format conversion, memory allocation, and texture binding. It differs from [Tiled 2D Texture Storage for 3D Fields](2740-tiled-2d-texture-storage-for-3d-fields.md) by using native 3D texture objects rather than packing 3D data into 2D tile arrays, and from [CUDA-accelerated Vector Field Reading with Magnitude](2581-cuda-accelerated-vector-field-reading-with-magnitude.md) by focusing on scalar field loading rather than precomputing vector magnitudes.

### GPU Memory Layout
Mapping octree pools from CPU to GPU textures involves packing parent-child (`Gp`) and depth information into one texture, and neighbor information (`G3`) into another [S2, unofficial]. The `G3` texture is rendered from the `Gp` texture upon updates, avoiding the need to store `G3` on the CPU [S2, unofficial]. This layout respects GPU resolution limits by using 2D or 3D textures instead of 1D textures, mapping linear indices to 2D/3D coordinates [S2, unofficial].

## Operating characteristics
*   **Resolution Limits:** GPU textures have a resolution limit per dimension [S2, unofficial]. Modern GPUs support up to 16,000 texels per dimension [S2, unofficial].
*   **Capacity:** 2D textures can support up to 256 million cells ($16,000 \times 16,000$) [S2, unofficial].
*   **Constraint:** 1D textures cannot be used due to these resolution limits; 2D or 3D textures must be used with linear index mapping [S2, unofficial].
*   **Performance:** Rendering `G3` from `Gp` upon updates adds a computational step [S2, unofficial].

## Background
This layout combines structures from VTK-based volume mappers [S1, unofficial] and octree mapping strategies from high-resolution VR painting systems like CanvoX [S2, unofficial]. The approach of separating neighbor pools (`G3`) from parent-child pools (`Gp`) and rendering them on the GPU was introduced to handle large volumetric canvases efficiently [S2, unofficial].

## Sources
[S1] bozorgi/VTKMultiVolumeRayCaster, https://github.com/bozorgi/VTKMultiVolumeRayCaster, fetched 2026-10-26 (unofficial)
[S2] CanvoX: High-resolution VR Painting in Large Volumetric Canvas, https://archive.org/details/arxiv-1704.02724, fetched 2026-10-29 (unofficial)

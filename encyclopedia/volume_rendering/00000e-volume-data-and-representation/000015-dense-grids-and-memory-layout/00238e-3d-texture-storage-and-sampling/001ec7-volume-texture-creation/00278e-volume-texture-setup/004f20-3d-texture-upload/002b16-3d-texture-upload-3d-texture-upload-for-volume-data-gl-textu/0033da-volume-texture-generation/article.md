# Volume Texture Generation

Also called: Raw Data to 3D Texture Conversion, Volume data preprocessing

## Overview
Volume Texture Generation converts raw volumetric data into a GPU-compatible 3D texture object for direct sampling in shaders [S1, S2, unofficial]. It prepares host-side scalar fields for rendering by organizing data into 3D arrays, mapping values to the range $[0, 255]$, and converting to a raw buffer format [S2, unofficial]. Unlike [Texture Streaming](9041-texture-streaming.md) which manages memory bandwidth for large datasets, or [VTC 3D Texture De-interleaving](13884-vtc-3d-texture-de-interleaving.md) which handles specific vendor formats, this method focuses on the initial creation of a standard `GL_TEXTURE_3D` from raw scalar fields [S1, S2, S3, unofficial].

## How it works
**Inputs:**
- Raw 1D array of bytes or floats [S1, S2, unofficial].
- Dimensions: Width ($W$), Height ($H$), Depth ($D$) [S1, S2, unofficial].
- Min/Max data values ($v_{min}, v_{max}$) for normalization [S2, unofficial].

**Outputs:**
- A GPU 3D texture object bound to `GL_TEXTURE_3D` with `GL_RGBA` format and `GL_UNSIGNED_BYTE` type [S1, S2, S3, unofficial].

**Data Structures:**
The source data is organized into a 3D logical array [S2, unofficial]. In C++ implementations, this is represented by a structure containing dimensions and a texture handle [S1, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct Data {
    unsigned int dim[3]; // x, y, z
    unsigned int texture; // OpenGL texture ID
};
```

**Steps:**
1. **Data Organization:** Load raw data into a contiguous buffer [S1, unofficial]. If the input is structured, organize it into a 3D array with shape $(N_{longitude}, N_{latitude}, N_{depth})$ [S2, unofficial].
2. **Normalization:** Map scalar values $v$ to the range $[0, 255]$ using linear scaling:
   $$ v' = \frac{(v - v_{min}) \cdot 255}{v_{max} - v_{min}} $$
   where $v'$ is the mapped value, and $v_{min}$ and $v_{max}$ are the minimum and maximum values in the dataset [S2, unofficial].
3. **RGBA Expansion:** Create a buffer of size $W \times H \times D \times 4$ [S1, unofficial]. For each voxel index $n$, set the RGBA components [S1, unofficial]. The standard approach sets $R=G=B=A=v'$ [S1, unofficial]. An alternative variant computes brightness and sets $\alpha$ based on density $\rho$ [S3, unofficial]:
   $$ \alpha = \begin{cases} 255 & \text{if } \rho > 0.1 \\ \lfloor \rho \times 2550.0 \rfloor & \text{otherwise} \end{cases} $$
   [S3, unofficial]
4. **Texture Creation:** Delete existing texture if ID $> 0$ [S1, unofficial]. Generate new texture ID [S1, unofficial]. Bind to `GL_TEXTURE_3D` [S1, unofficial]. Set wrap modes to `GL_CLAMP_TO_BORDER`, filters to `GL_LINEAR`, and environment mode to `GL_REPLACE` [S1, unofficial]. Upload data using `glTexImage3D` with format `GL_RGBA`, type `GL_UNSIGNED_BYTE`, and the expanded buffer pointer [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_volume_texture(raw_data, width, height, depth, v_min, v_max):
    """Converts raw volumetric data to a GL_RGBA 3D texture buffer."""
    num_voxels = width * height * depth
    rgba_buffer = [0] * (num_voxels * 4)
    range_val = v_max - v_min
    if range_val == 0:
        range_val = 1.0  # Prevent division by zero [G]
    for i in range(num_voxels):
        v = raw_data[i]
        v_norm = ((v - v_min) * 255.0) / range_val
        v_clamped = max(0, min(255, int(v_norm)))
        rgba_buffer[i * 4] = v_clamped
        rgba_buffer[i * 4 + 1] = v_clamped
        rgba_buffer[i * 4 + 2] = v_clamped
        rgba_buffer[i * 4 + 3] = v_clamped
    return rgba_buffer

def upload_volume_texture(rgba_buffer, width, height, depth, texture_id):
    """Simulates OpenGL 3D texture upload steps."""
    # Delete existing texture if ID > 0 [S1, unofficial]
    if texture_id != 0:
        texture_id = 0
    # Generate new texture ID [S1, unofficial]
    # Standard OpenGL: glGenTextures(1, &texture_id) [G]
    texture_id = 1
    # Bind to GL_TEXTURE_3D [S1, unofficial]
    # Set wrap modes to GL_CLAMP_TO_BORDER [S1, unofficial]
    # Set filters to GL_LINEAR [S1, unofficial]
    # Set environment mode to GL_REPLACE [S1, unofficial]
    # Upload data using glTexImage3D with format GL_RGBA, type GL_UNSIGNED_BYTE [S1, unofficial]
    return texture_id
```

**Parameters:**
- Internal Format: `GL_RGBA` [S1, S2, S3, unofficial].
- Data Type: `GL_UNSIGNED_BYTE` [S1, S2, S3, unofficial].
- Wrap Mode: `GL_CLAMP_TO_BORDER` [S1, unofficial].
- Filter: `GL_LINEAR` [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Alpha/Intensity Coupling:** Setting $A=R=G=B$ ties transparency directly to data intensity, preventing independent transfer function mapping [S1, unofficial].
- **Coordinate Reversal:** Texture coordinate order may be reversed relative to simulation coordinates, requiring careful indexing [S3, unofficial].
- **Performance:** Deleting and recreating textures on every data load is inefficient; `glTexSubImage3D` should be used for updates [S1, unofficial].

## Subtopics

### [CPU-GPU Hybrid Pipeline with Post-Packing Optimization](11667-cpu-gpu-hybrid-pipeline-with-post-packing-optimization.md)
This method mitigates GPU memory bottlenecks by using CPU pre-processing to pack non-empty voxels into memory-optimized 2D slices, followed by GPU rendering. It addresses the problem that directly applying 2D greedy packing to 3D textures causes memory inflation due to hardware constraints requiring uniform texture dimensions for all slices. Unlike linked-list sparse storage methods which suffer from pointer bloat at higher densities, this approach compacts isolated non-empty voxels into 2D texture slices, bypassing the severe padding waste of AMR structures and the decoding overheads of out-of-core streaming.

### Volume to 3D Texture Conversion
Converts a 1D density array into a 3D RGBA OpenGL texture, encoding brightness and alpha [S3, unofficial]. It involves allocating `_SIZE*4` bytes, zeroing them, computing brightness via `CastLight`, and looping over $i,j,k$ to set RGB to brightness and alpha based on a density threshold ($\alpha=255$ if $\rho > 0.1$, else $\rho \times 2550$) [S3, unofficial]. A key pitfall is the reversed texture coordinate order relative to simulation coordinates [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(W \times H \times D)$ for the RGBA expansion loop [S1, unofficial].
- **Memory Complexity:** $O(W \times H \times D)$ for the intermediate buffer and $O(W \times H \times D \times 4)$ for the RGBA buffer [S1, unofficial].
- **Performance:** Inefficient for frequent updates due to texture deletion and recreation; `glTexSubImage3D` is recommended for updates [S1, unofficial].
- **Strengths:** Straightforward implementation using standard OpenGL calls [S1, unofficial]. Compact storage for dense data [S2, unofficial].
- **Limitations:** Alpha channel is tied directly to intensity, preventing independent transfer function mapping [S1, unofficial]. Texture coordinate order may be reversed relative to simulation coordinates [S3, unofficial].
- **When to Use:** Legacy OpenGL volume rendering applications loading raw medical or scientific imaging data [S1, unofficial].
- **When Not to Use:** Sparse datasets (wastes memory on empty voxels), dynamic updates requiring high frequency (use `glTexSubImage3D`), complex transfer functions requiring separate alpha channels [S1, S3, unofficial].

## Background
Originating from early OpenGL volume rendering implementations, this method is documented in sample code for direct volume rendering [S1, unofficial]. It is widely used in visualization research employing ray casting, shear-warp, texture slicing, and splatting algorithms [S2, unofficial]. The approach leverages the logical extension of 2D textures to 3D, allowing efficient access in shaders while conserving memory resources [S2, unofficial].

## Sources
[S1] GitHub - divineaugustine/VolumeRendering_OGL: Supporting sample ..., https://github.com/divineaugustine/VolumeRendering_OGL, fetched 2026-10-28 (unofficial)
[S2] The Implementation of a WebGPU-Based Volume Rendering Framework ... - MDPI, https://www.mdpi.com/2076-3417/15/5/2782, fetched 2026-10-29 (unofficial)
[S3] nevermoe/SmokeSimulation, https://github.com/nevermoe/SmokeSimulation, fetched 2026-10-26 (unofficial)

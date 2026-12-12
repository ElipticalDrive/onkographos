# Texture Generation


## Overview
Texture Generation allocates and populates GPU texture memory with rendered volume or planar image data for subsequent sampling [S1, unofficial][S3, unofficial]. It differs from [Trilinear Volume Sampling for Texture Generation](2726-trilinear-volume-sampling-for-texture-generation.md) by focusing on texture object allocation rather than interpolation logic, and from [Texture Array Loading](3575-texture-array-loading.md) by typically handling single 2D planes or temporal buffers rather than layered 3D arrays [S1, unofficial][S3, unofficial].

## How it works
### Inputs and Outputs
Inputs include image dimensions ($W, H$), pixel format (e.g., `GL_RGBA`, `GL_RED`), data type (`GL_UNSIGNED_BYTE`), and source data (CPU array or framebuffer contents) [S1, unofficial][S3, unofficial]. Outputs are a bound texture object ready for sampling [S1, unofficial].

### Data Structures
The texture object is identified by a unique integer handle [G]. The pixel buffer is a contiguous memory block matching the specified format and type, occupying $W \times H \times C$ bytes where $C$ is the channel count (1 for `GL_RED`, 4 for `GL_RGBA`) [S1, unofficial][S3, unofficial].

### Steps
#### Standard 2D RGBA Texture Creation
1. Generate a texture handle.
2. Bind it to the `GL_TEXTURE_2D` target.
3. Set minification and magnification filters to linear interpolation.
4. Set wrap modes to clamp to edge.
5. Allocate memory with `glTexImage2D` using the specified format, type, and dimensions, passing a null pointer for empty allocation or a data pointer for initialization [S1, unofficial].

#### Framebuffer-based Voxel Volume Rendering with Slice-to-Slice Upload
1. Initialize a temporal 2D slice buffer texture of size $1024 \times 1024$ with `GL_RED` format and `GL_UNSIGNED_BYTE` type [S3, unofficial].
2. Iterate through each Z-slice of the volume from $z=0$ to $m_{\text{VolumeSize}}-1$ [S3, unofficial].
3. Render the voxel model geometry for the current Z-slice into the framebuffer [S3, unofficial].
4. Copy the rendered framebuffer contents into the 2D texture using `glCopyTexSubImage2D` [S3, unofficial].
5. Retrieve the texture image data using `glGetTexImage` if CPU access is required [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def create_standard_2d_texture(width, height, pixel_data=None):
    # 1. Generate texture handle
    texture_id = allocate_texture_handle()
    # 2. Bind to 2D target
    bind_texture_2d(texture_id)
    # 3. Set filters to linear interpolation
    set_parameter(texture_id, MIN_FILTER, LINEAR)
    set_parameter(texture_id, MAG_FILTER, LINEAR)
    # 4. Set wrap modes to clamp to edge
    set_parameter(texture_id, WRAP_S, CLAMP_TO_EDGE)
    set_parameter(texture_id, WRAP_T, CLAMP_TO_EDGE)
    # 5. Allocate memory with specified format and type
    allocate_texture_memory(texture_id, GL_RGBA, width, height, pixel_data)
    return texture_id

def upload_voxel_slices_slice_to_slice(volume_size, render_func, texture_id):
    # texture_id is a 1024x1024 GL_RED texture
    for z in range(volume_size):
        # Render current slice to framebuffer
        render_func(z)
        # Copy framebuffer to 2D texture
        copy_framebuffer_to_texture(texture_id, xoffset=0, yoffset=0, src_x=0, src_y=0, width=volume_size, height=volume_size)
        # Retrieve data if needed (expensive)
        # retrieve_texture_data(texture_id, GL_RED, GL_UNSIGNED_BYTE, buffer)

# Helper definitions (standard operations)
def allocate_texture_handle(): return 1
def bind_texture_2d(tid): pass
def set_parameter(tid, param, val): pass
def allocate_texture_memory(tid, fmt, w, h, data): pass
def copy_framebuffer_to_texture(tid, xoffset, yoffset, src_x, src_y, w, h): pass
def retrieve_texture_data(tid, fmt, type, buf): pass
```

### Parameters
Resolution: $1024 \times 1024$ pixels is a typical example [S3, unofficial]. Format: `GL_RGBA` for standard images, `GL_RED` for single-channel voxel slices [S1, unofficial][S3, unofficial]. Type: `GL_UNSIGNED_BYTE` (8-bit per channel) [S1, unofficial][S3, unofficial].

### Edge Cases and Pitfalls
Texture write/reads are not the fastest part of the GPU pipeline [S2, unofficial]. Using `glGetTexImage` for hundreds of slices introduces significant overhead [S3, unofficial]. Mitigation involves using Asynchronous Pixel Buffer Objects (PBOs) [S3, unofficial]. This approach is not recommended for frequently changed terrain or voxel data due to the cost of regeneration [S2, unofficial]. A single large 3D texture may require ~4 MB VRAM, whereas the slice-to-slice 2D approach requires only ~1 MB for a $1024^2$ texture [S3, unofficial].

## Subtopics

### Non-Homogeneous Plane Texture Generation
A technique for handling non-homogeneous voxels in a single rectangular space by creating specific textures for each heterogeneous plane [S2, unofficial]. It is chosen when voxel types vary significantly across a plane, requiring distinct texture mappings [S2, unofficial]. It is costly due to the need for multiple texture allocations and writes/reads, and should be avoided for frequently changing terrain [S2, unofficial].

### Framebuffer-based Voxel Volume Rendering with Slice-to-Slice Upload
A technique to render voxel volumes by uploading data slice-by-slice into a temporal 2D texture (slice buffer) instead of using a single large 3D texture, reducing peak GPU memory usage [S3, unofficial]. It is chosen when VRAM is limited (e.g., 1 MB vs 4 MB) and the volume can be rendered slice-by-slice [S3, unofficial]. It suffers from high overhead due to `glGetTexImage` calls, mitigated by PBOs [S3, unofficial].

## Operating characteristics
Memory Complexity: Standard 2D RGBA requires $W \times H \times 4$ bytes [S1, unofficial]. Slice-to-Slice 2D requires $W \times H \times 1$ byte for `GL_RED` [S3, unofficial]. The 3D Texture Alternative requires ~4 MB for typical resolutions [S3, unofficial].
Time Complexity: Standard Generation is $O(1)$ for allocation and $O(W \times H)$ for data upload [S1, unofficial]. Slice-to-Slice is $O(Z \times W \times H)$ for full volume upload, where $Z$ is the number of slices [S3, unofficial].
Strengths: Low memory footprint for slice-based approaches; simple implementation for static 2D data [S1, unofficial][S3, unofficial].
Limitations: High overhead for slice retrieval; poor performance for dynamic/frequently changing data; texture operations are not the fastest GPU pipeline stage [S2, unofficial][S3, unofficial].
When to Use: Static 2D images; VRAM-constrained voxel rendering where slice-by-slice processing is feasible [S3, unofficial].
When Not to Use: Frequently changing terrain [S2, unofficial].

## Background
The standard 2D RGBA texture creation is a fundamental OpenGL operation used in various raycasting and rendering implementations, such as the `raycastingrendering` project which visualizes gene/energy volumes [S1, unofficial]. The slice-to-slice technique was discussed in the context of Ken Silverman's real-time voxel raytracing development, where it was proposed as a memory-efficient alternative to stencil-buffer-based 3D textures for flood-filled voxel meshes [S3, unofficial]. The non-homogeneous plane approach addresses heterogeneous voxel mapping in rectangular spaces [S2, unofficial].

## Sources
[S1] faviasono/raycastingrendering, https://github.com/faviasono/raycastingrendering, fetched 2026-10-26 (unofficial)
[S2] Texturing different block types on an optimized voxel mesh, https://gamedev.stackexchange.com/questions/185036, fetched 2026-10-30 (unofficial)
[S3] Forum archive / Ken Silverman / Real-time voxel raytracing, in development.., https://www.jonof.id.au/forum/topic-1433.html, fetched 2026-10-26 (unofficial)

# Virtual Texture Management with Bricking

Also called: Custom Bricking, TMRenderAction Texture Padding and Virtualization, Texture Management

## Overview
Virtual Texture Management with Bricking is a technique for handling volumetric textures that exceed available GPU texture memory by virtually partitioning them into smaller 3D bricks [S1]. It solves the problem of memory overflow and fragmentation by managing the loading, sorting, and swapping of these bricks transparently to the application [S1]. It sets itself apart from its siblings by automating the padding of non-power-of-two dimensions and the virtualization of oversized textures without requiring manual brick creation or management logic from the developer [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A volumetric texture defined by arbitrary dimensions and data type, potentially larger than available GPU texture memory [S1].
- **Output:** A valid OpenGL 3D texture (or equivalent) that renders correctly, with internal brick management handled by the render action [S1].

**Data Structures:**
The method relies on the `vzParameterVolumeTexture` class to specify texture data and its mapping to geometry space via the `geometryROI` parameter [S1]. Internally, the render action maintains a list of shapes resident in texture memory, sorted based on visibility or frame index [S1]. For custom bricking, each brick is represented as a separate `vzShape` containing its own volume texture [S1].

**Steps:**
1. **Dimension Validation and Padding:** The application specifies texture dimensions [S1]. If dimensions are not powers of two, the render action (e.g., `TMRenderAction`) automatically pads them to the next higher power-of-two dimensions to satisfy OpenGL validity requirements [S1].
2. **Memory Check and Bricking:** The system checks if the total texture size exceeds available GPU texture memory [S1]. If it does, the render action internally breaks the texture into smaller bricks [S1]. This process is transparent to the application; no manual brick creation is required for the default behavior [S1].
3. **Internal Format Inference:** If no internal format is specified, the render action infers a suitable value from the texture's data type and external format [S1].
4. **Residency Management:** The application manages the list of shapes resident in texture memory based on visibility culling or frame index [S1]. A shape that needs to be drawn must be managed [S1].
5. **Rendering:** The render action uses the managed bricks to create actual OpenGL textures and performs the volume rendering [S1].

**Formulas:**
- Validity constraint: $D_i = 2^k$ for $k \in \mathbb{Z}^+$ [S1].

**Parameters:**
- **Texture Dimensions:** Must be powers of two for validity. The system handles padding for invalid dimensions [S1].
- **Texture Size:** Must be less than or equal to the amount of texture memory available on the graphics subsystem. The system handles virtualization for oversized textures [S1].

**Edge Cases and Pitfalls:**
- **Non-Power-of-Two Dimensions:** If not handled by the render action, these would cause invalid OpenGL textures. The method automatically pads them [S1].
- **Memory Overflow:** If the texture does not fit in memory, manual management is required unless the render action's virtualization is used [S1].
- **Custom Bricking:** If implementing custom bricking, the developer must create one `vzShape` per brick and manually manage, unmanage, and sort them [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def next_power_of_two(n):
    """Returns the smallest power of two >= n [G]."""
    return 1 if n <= 1 else 1 << (n - 1).bit_length()

def render_volume(texture_data, geometry_roi, available_memory):
    # Step 1: Validate and pad dimensions to next power of two [S1]
    padded_dims = [next_power_of_two(d) for d in texture_data.dimensions]

    # Step 2: Check memory and decide on bricking [S1]
    total_size = padded_dims[0] * padded_dims[1] * padded_dims[2] * texture_data.bytes_per_voxel
    if total_size <= available_memory:
        # Allocate and upload data to a 3D texture object [G]
        gl_texture = {"type": "full", "dims": padded_dims, "data": texture_data.data}
    else:
        # Break into bricks internally; typical brick size is 64x64x64 [S2, unofficial]
        brick_size = 64
        bricks = []
        for x in range(0, padded_dims[0], brick_size):
            for y in range(0, padded_dims[1], brick_size):
                for z in range(0, padded_dims[2], brick_size):
                    # Extract brick data [G]
                    brick_data = texture_data.data[x:x+brick_size, y:y+brick_size, z:z+brick_size]
                    bricks.append({"offset": (x, y, z), "data": brick_data})
        # Manages brick residency and swapping in GPU memory [G]
        gl_texture = {"type": "virtual", "bricks": bricks}

    # Step 3: Infer internal format if not specified [S1]
    internal_format = "RGBA32F" if texture_data.data_type == "float" else "RGBA8"

    # Step 4: Application manages residency based on visibility culling or frame index [S1]
    # managed_shapes = get_resident_shapes(visibility_culling_result)

    # Step 5: Render using managed bricks [S1]
    gl_texture["internal_format"] = internal_format
    # Maps texture data to geometry space via geometryROI [S1]
    gl_texture["geometry_roi"] = geometry_roi
    # Executes the volume rendering pipeline with the configured texture [G]
    draw_volume(gl_texture)

def draw_volume(texture):
    # Executes the volume rendering pipeline with the configured texture [G]
    pass
```

## Subtopics

### [GPU Memory Management (Brick Pool)](20571-gpu-memory-management-brick-pool.md)
GPU Memory Management (Brick Pool) manages the active working set of volumetric data on the GPU by storing volume bricks in a single large 3D cache texture. It enables fast ray traversal and efficient dynamic updates of the working set. The method consolidates brick data into a unified texture space to support single-pass rendering.

### Recorded Update Copy
Recorded Update Copy is an ongoing update mechanism that copies delivered data to the texture and records what the texture holds, ensuring data already loaded is not calculated or loaded again [S2, unofficial]. The update copy follows the delivery record of the volume (`recordFrameDelivery`) and copies each delivered region once at the best quality (full resolution for full-res texture, box average for reduced texture) [S2, unofficial]. After copying, the update copy updates the record of the brick [S2, unofficial]. The update copy runs between renders or in the renders of the pacer, and never in a render that the user starts [S2, unofficial]. A new texture of a loaded volume starts with an empty record; the update copy fills it from existing representations (full-resolution frames or reduced representation) without reloading or recalculating [S2, unofficial]. Each texture keeps a record for each brick: the quality and the delivery that the brick holds [S2, unofficial]. The record has the form of the quality record of the composite, allowing comparison to find out-of-date bricks [S2, unofficial]. A brick already filled at source quality is not out of date; the render copies nothing for it [S2, unofficial]. GL calls outside the render of vtk.js must keep the record of bound textures correct; if this cannot be met, the update copy runs inside paced renders [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1][S2, unofficial].
- **Memory Complexity:** The method allows textures larger than available texture memory by using bricks [S1]. Not given in the sources.
- **Measured Performance:** Not given in the sources [S1][S2, unofficial].
- **Scaling:** The method scales to textures larger than available memory by virtualizing them into bricks [S1].
- **Strengths:** Transparent handling of non-power-of-two dimensions and oversized textures; no manual brick management required for default behavior; efficient memory usage [S1].
- **Limitations:** Requires a render action that supports this feature (e.g., `TMRenderAction`); custom bricking requires manual management [S1].
- **When to use:** When volumetric textures exceed available GPU texture memory or have non-power-of-two dimensions [S1].
- **When not to use:** When manual control over brick management is required, or when the render action does not support virtualization [S1].

## Background
The technique originates from the SGI Virtual Reality Laboratory's `TMRenderAction` and `vzParameterVolumeTexture` classes, as described in Chapter 4 of the SGI OpenGL Programming Guide [S1]. It was designed to simplify volume rendering by abstracting the complexities of texture memory management and brick creation [S1]. The method is used in applications requiring efficient rendering of large volumetric datasets on GPUs with limited texture memory [S1].

## Sources
[S1] Chapter 4. Texture Mapping Render Action, https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch04.html, fetched 2026-10-27
[S2] Volume textures: brick copies in the render, a recorded update copy, paced renders, and a preload that states its loader, https://github.com/cornerstonejs/cornerstone3D/issues/2966, fetched 2026-10-27 (unofficial)

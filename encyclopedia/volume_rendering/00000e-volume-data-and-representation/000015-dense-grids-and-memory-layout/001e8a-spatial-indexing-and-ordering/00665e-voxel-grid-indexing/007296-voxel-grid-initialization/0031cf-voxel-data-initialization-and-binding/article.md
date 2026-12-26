# Voxel Data Initialization and Binding

Also called: Grid Hierarchy Setup, Voxel World Data Initialization

## Overview
This method initializes the voxel world data by loading voxel structures from files or generating empty grids, creating the corresponding GPU buffers and textures, and setting up the bind groups required for the trace shader [S1, unofficial].

## How it works
**Inputs:** Voxel world data source (file path or empty generation request) [S1, unofficial].
**Outputs:** Initialized GPU buffers (Grid Hierarchy, Voxel World), textures, sampler, and a Bind Group ready for the trace shader [S1, unofficial].

**Data Structures:**
1. **Grid Hierarchy (GH):** A structure representing the voxel grid levels [S1, unofficial].
2. **Levels Uniform Array:** An array of `UVec4` vectors derived from `gh.levels` [S1, unofficial].
3. **Grid Hierarchy Buffer:** A storage buffer containing the serialized GH data [S1, unofficial].
4. **Bind Group Layout:** Defines 5 bindings for the trace shader [S1, unofficial]:
    * Binding 0: Uniform Buffer (`TraceUniforms`)
    * Binding 1: TextureView (`Voxel World`)
    * Binding 2: Storage Buffer (`Grid Hierarchy`)
    * Binding 3: TextureView (`Mip Texture`)
    * Binding 4: Sampler (`Texture Sampler`)

**Steps:**
1. **Determine Source:** Check if the voxel data is to be loaded from a file or generated as an empty grid [S1, unofficial].
2. **Parse/Generate GH Structure:** If empty, create an empty `GH` structure. If from file, read the file and parse it into a `GH` structure using `GH::from_vox` [S1, unofficial].
3. **Construct Levels Uniform Array:** Iterate through `gh.levels`. For each level `i`, create a `UVec4` by copying `gh.levels[i]` into the `x` component and setting `y`, `z`, and `w` components to zero [S1, unofficial].
4. **Create Grid Hierarchy Buffer:** Calculate buffer size using `gh.get_buffer_size()`. Create a buffer with usage flags `STORAGE` and `COPY_DST`. Copy the GH data into this buffer [S1, unofficial].
5. **Setup Bind Group:** Bind the `TraceUniforms` uniform buffer to binding 0, the `Voxel World` texture view to binding 1, the `Grid Hierarchy` storage buffer to binding 2, the `Mip Texture` view to binding 3, and the `Texture Sampler` to binding 4 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_voxel_data(source_type, file_path=None):
    # Step 1 & 2: Parse/Generate GH Structure
    if source_type == "empty":
        gh_levels = []  # Create empty GH structure
    elif source_type == "file":
        raw_data = open(file_path, "rb").read()
        gh_levels = parse_vox_binary(raw_data)  # [G] Standard binary parsing routine for .vox files
    else:
        raise ValueError("Unknown source type")

    # Step 3: Construct Levels Uniform Array
    levels_uniform_array = []
    for level_data in gh_levels:
        uvec4 = [level_data, 0, 0, 0]  # Copy to x, zero y, z, w
        levels_uniform_array.append(uvec4)

    # Step 4: Create Grid Hierarchy Buffer
    buffer_size = len(serialize_gh_to_bytes(gh_levels))  # [G] Standard serialization routine
    grid_hierarchy_buffer = allocate_buffer(size=buffer_size, usage="STORAGE | COPY_DST")  # [G] Standard GPU buffer allocation
    grid_hierarchy_buffer.write_data(serialize_gh_to_bytes(gh_levels))

    # Step 5: Setup Bind Group
    bind_group_layout = [
        {"binding": 0, "resource_type": "uniform_buffer", "name": "TraceUniforms"},
        {"binding": 1, "resource_type": "texture_view", "name": "VoxelWorld"},
        {"binding": 2, "resource_type": "storage_buffer", "name": "GridHierarchy"},
        {"binding": 3, "resource_type": "texture_view", "name": "MipTexture"},
        {"binding": 4, "resource_type": "sampler", "name": "TextureSampler"}
    ]
    
    bind_group = create_bind_group(
        layout=bind_group_layout,
        entries=[
            {"binding": 0, "resource": TraceUniforms.buffer},
            {"binding": 1, "resource": VoxelWorld.texture_view},
            {"binding": 2, "resource": grid_hierarchy_buffer},
            {"binding": 3, "resource": MipTexture.texture_view},
            {"binding": 4, "resource": TextureSampler}
        ]
    )
    
    return bind_group, grid_hierarchy_buffer
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [Voxel Grid Population & Raymarching Setup](21267-voxel-grid-population-raymarching-setup.md)
Populates the dense 3D voxel grid with distance field data and configures the GPU compute pipeline for volumetric raymarching. It bridges the gap between abstract voxel objects and the shader-executable texture buffers, solving the problem of translating spatially scattered voxel data into a contiguous memory layout suitable for efficient 3D texture sampling. It differs from its parent by handling the specific algorithmic mapping of voxel coordinates to grid indices and the explicit dispatch of the rendering compute shader.

## Operating characteristics
Not given in the sources.

## Background
This method is part of the voxel engine implementation in the Bevy game engine, specifically in the `bevy-voxel-engine` project [S1, unofficial].

## Sources
[S1] ria8651/bevy-voxel-engine, https://github.com/ria8651/bevy-voxel-engine, fetched 2026-10-27 (unofficial)

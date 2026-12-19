# GPU Face Extraction

Also called: GPU Face Mesher, Persistent Face Mesher, Persistent Face Meshing, Face Extraction via Compute Shader

## Overview
GPU Face Extraction is a compute-shader-based algorithm that extracts visible surface geometry (quads) from a 3D voxel subchunk and writes them to a persistent indirect draw buffer [S2, S3, unofficial]. It solves the problem of high CPU overhead in per-frame meshing by keeping generated descriptors resident until the subchunk becomes dirty, reducing GPU/CPU synchronization costs [S3, unofficial]. It differs from its parent [Blocky meshing](31-blocky-meshing.md) by operating entirely on the GPU with atomic counters and persistent buffers, and from [Task Shader Cell Classification](1535-task-shader-cell-classification.md) by emitting packed quad descriptors directly rather than classifying cells for subsequent processing [S2, S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A padded 18³ voxel cache containing block IDs (u32) for a 16³ core subchunk [S2, S3, unofficial].
*   **Output:** A buffer of `PackedQuad` structures representing visible faces, and metadata indicating the total vertex count [S2, S3, unofficial].

**Data Structures:**
1.  **Voxel Buffer:** `array<u32>` of size $18^3 = 5832$ elements. Stores block IDs. Index calculated as $x \cdot 324 + y \cdot 18 + z$ [S2, S3, unofficial].
2.  **Face Counter:** `atomic<u32>` scalar. Tracks the next available index in the quad buffer [S3, unofficial].
3.  **Uniforms (`FaceExtractUniforms`):** 16 bytes, packed as:
    *   `output_quad_offset` (u32): Base offset in the quad buffer [S2, S3, unofficial].
    *   `quad_capacity` (u32): Maximum number of quads the buffer can hold [S2, S3, unofficial].
    *   `subchunk_slot` (u32): Index into the subchunk metadata array [S2, S3, unofficial].
    *   `_padding` (u32): Reserved [S2, S3, unofficial].
4.  **Subchunk Metadata (`SubchunkMeta`):** 32 bytes. Contains `world_origin` (vec4<i32>) and `draw_data` (vec4<u32>). `draw_data.x` stores the total vertex count (face count $\times$ 6) [S2, S3, unofficial].
5.  **PackedQuad:** 16 bytes (4 $\times$ u32).
    *   `origin_and_face` (u32): Packs origin x (6 bits), y (6 bits), z (6 bits), and face index (6 bits). Formula: `ox | (oy << 6) | (oz << 12) | (face << 18)` [S2, unofficial].
    *   `size_material_ao` (u32): Packs size (1 bit), material index (5 bits), texture index (8 bits), and ambient occlusion (8 bits). Formula: `1 | (1 << 5) | (tex(block, face) << 10) | (0xff << 18)` [S2, unofficial].
    *   `color_flags` (u32): Color index derived from face index [S3, unofficial].
    *   `reserved` (u32): Padding [S2, S3, unofficial].

**Steps:**
1.  **Initialization:** Create buffers for voxels, quads, face counter, uniforms, and subchunk metadata. Create two compute pipelines: `extract_faces` and `finalize_faces` [S3, unofficial].
2.  **Dispatch Extract Faces:** Dispatch `extract_faces` with 64 workgroups (64 threads total, one per voxel in a 4x4x4 subchunk or mapped to 16x16x16 via index decoding) [S2, S3, unofficial].
    *   Each thread decodes its global ID to voxel coordinates $(x, y, z)$ [S3, unofficial].
    *   Load the block ID at $(x, y, z)$. If air (0), return [S3, unofficial].
    *   Check visibility for all 6 faces against neighbors [S3, unofficial].
    *   If visible, atomically increment `face_counter` to get an output index. If index $\ge$ `quad_capacity`, discard [S3, unofficial].
    *   Calculate quad origin coordinates and pack data into `PackedQuad`, writing to the quad buffer [S2, S3, unofficial].
3.  **Dispatch Finalize Faces:** Dispatch `finalize_faces` with 1 workgroup [S3, unofficial].
    *   Read the final `face_counter` value.
    *   Write `count * 6` to `subchunks[subchunk_slot].draw_data.x` [S3, unofficial].

**Visibility Rules:**
*   **Air (0):** Always visible against non-air [S3, unofficial].
*   **Water (5):** Visible only if neighbor is also water [S2, S3, unofficial].
*   **Leaves (7):** Visible only if neighbor is also leaves [S2, S3, unofficial].
*   **Transparent Blocks:** Visible if neighbor is transparent or air [S2, S3, unofficial].
*   **Opaque Blocks:** Visible if neighbor is not opaque (or is air) [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Compute Shader: extract_faces
# Global invocation ID x is used as linear index
id = get_global_id_x()

# Decode coordinates from linear index (for 16x16x16 subchunk mapped to 4096 threads)
# Note: Sources describe both 4096 threads for 16^3 and 64 threads for 4^4.
# The 16^3 implementation decodes as follows:
if id >= 4096:
    return

x = id & 15
y = (id >> 4) & 15
z = id >> 8

# Convert to padded buffer coordinates (1-17 range)
px = x + 1
py = y + 1
pz = z + 1

# Load block ID
block = voxel_buffer[px * 324 + py * 18 + pz]

# Skip air
if block == 0:
    return

# Check 6 faces
faces_to_emit = []
# Face 0: -X
if is_visible(block, voxel_buffer[(px-1)*324 + py*18 + pz]):
    faces_to_emit.append(0)
# Face 1: +X
if is_visible(block, voxel_buffer[(px+1)*324 + py*18 + pz]):
    faces_to_emit.append(1)
# Face 2: -Y
if is_visible(block, voxel_buffer[px*324 + (py-1)*18 + pz]):
    faces_to_emit.append(2)
# Face 3: +Y
if is_visible(block, voxel_buffer[px*324 + (py+1)*18 + pz]):
    faces_to_emit.append(3)
# Face 4: -Z
if is_visible(block, voxel_buffer[px*324 + py*18 + (pz-1)]):
    faces_to_emit.append(4)
# Face 5: +Z
if is_visible(block, voxel_buffer[px*324 + py*18 + (pz+1)]):
    faces_to_emit.append(5)

for face in faces_to_emit:
    # Atomic counter for quad buffer index
    idx = atomic_add(face_counter, 1)
    
    # Check capacity
    if idx >= uniforms.quad_capacity:
        # Decrement counter to indicate failure? 
        # Sources say "return", implying the quad is dropped. 
        # In a robust implementation, one might decrement, but we follow source.
        return

    # Calculate origin coordinates
    ox = (x - 1) * 2 + (2 if face == 1 else 0)
    oy = (y - 1) * 2 + (2 if face == 3 else 0)
    oz = (z - 1) * 2 + (2 if face == 5 else 0)

    # Pack data
    origin_and_face = ox | (oy << 6) | (oz << 12) | (face << 18)
    
    # Texture index lookup
    tex_idx = get_texture_index(block, face)
    
    size_material_ao = 1 | (1 << 5) | (tex_idx << 10) | (0xff << 18)
    
    color_flags = get_color_index(face)
    
    # Write to quad buffer
    quad_buffer[idx] = PackedQuad(origin_and_face, size_material_ao, color_flags, 0)

# Helper: Visibility Check
def is_visible(block_id, neighbor_id):
    if neighbor_id == 0: # Air
        return True
    if block_id == 5: # Water
        return neighbor_id == 5
    if block_id == 7: # Leaves
        return neighbor_id == 7
    # General transparency rule
    if is_transparent(neighbor_id):
        return True
    return False

def is_transparent(block_id):
    return block_id in [0, 7, 12, 14, 15] # Air, Leaves, Clay, Cactus, Dead Bush

# Helper: Texture Index
def get_texture_index(block_id, face):
    # Specific mappings for blocks 1, 6, 16, 17; default lookup
    # Default array: [0,0,2,3,4,5,7,8,9,10,11,12,13,14,15,7,6,6]
    # Note: Source [S3, unofficial] mentions specific mappings and a default array.
    # Implementation depends on exact block ID to texture mapping logic.
    return default_texture_array[block_id]

# Helper: Color Index
def get_color_index(face):
    if face == 2:
        return 292
    elif face == 3:
        return 502
    else:
        return 438
```

## Subtopics

### [Validator Reference Face Reconstruction](3794-validator-reference-face-reconstruction.md)
This method reconstructs a canonical, sorted list of individual voxel faces from a voxel subchunk to serve as a ground-truth reference for validating GPU-based greedy meshing algorithms. It solves the problem of verifying bitwise reproducibility by generating a detailed, unoptimized face list that can be compared against the output of optimized extractors. It differs from its parent [GPU Face Extraction](3760-gpu-face-extraction.md) by prioritizing correctness and canonical ordering over performance, and from its sibling [Occlusion-Based Face Generation](13226-occlusion-based-face-generation.md) by explicitly handling the full set of visible faces without occlusion culling optimizations [G].

### [Occlusion-Based Face Generation](13226-occlusion-based-face-generation.md)
Occlusion-Based Face Generation extracts surface geometry from a 3D voxel grid by generating face primitives only for voxel sides that are not occluded by adjacent voxels. It converts dense voxel data into a sparse set of visible quads to reduce vertex count compared to naive voxel rendering [G]. It differs from [Validator Reference Face Reconstruction](3794-validator-reference-face-reconstruction.md) by focusing on real-time extraction with explicit occlusion culling rather than correctness verification [G]. It shares the "Cap Faces" alias with a visualization option in UCSF ChimeraX that covers exposed box faces where high values would be exposed.

## Operating characteristics
*   **Time Complexity:** O(1) per voxel in the processed subchunk (e.g., 4x4x4 or 16x16x16), with 6 neighbor checks per voxel [S3, unofficial].
*   **Memory Complexity:** O(N) for the quads buffer, where N is `quad_capacity` [S3, unofficial].
*   **Performance:** Reduces CPU/GPU overhead for static terrain by keeping descriptors resident until the subchunk becomes dirty [S3, unofficial].
*   **Strengths:** Persistent meshing avoids per-frame rebuilds; GPU-based extraction offloads CPU [S2, S3, unofficial].
*   **Limitations:** Only supports ordinary cube-shaped terrain blocks; Water, DeadBush, and WoodStairs fall back to CPU [S2, S3, unofficial]. Buffer overflow is handled by discarding quads if capacity is exceeded [S2, S3, unofficial].
*   **When to Use:** Real-time voxel mesh generation on GPU for static or infrequently changing terrain [S2, unofficial].
*   **When Not to Use:** When complex block types (stairs, water) are required, or when CPU fallback is preferred for simplicity [S2, S3, unofficial].

## Background
Originating in the Minerust and crust projects, this method uses WebGPU/WGSL compute shaders for face extraction [S2, S3, unofficial]. It was developed to address the high CPU cost of per-frame meshing in voxel engines [S2, S3, unofficial].

## Sources
[S1] TetraSDF: Analytic Isosurface Extraction with Multi-resolution Tetrahedral Grid, https://arxiv.org/abs/2511.16273v4, fetched 2026-10-26
[S2] B4rtekk1/Minerust, https://github.com/B4rtekk1/Minerust, fetched 2026-10-27 (unofficial)
[S3] 11adyy/crust, https://github.com/11adyy/crust, fetched 2026-10-27 (unofficial)
[S4] dmadevice/streaming-binary-greedy-meshing, https://github.com/dmadevice/streaming-binary-greedy-meshing, fetched 2026-10-27 (unofficial)
[S5] prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, https://github.com/prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, fetched 2026-10-26 (unofficial)
[S6] jameshiew/infinigen, https://github.com/jameshiew/infinigen, fetched 2026-10-27 (unofficial)

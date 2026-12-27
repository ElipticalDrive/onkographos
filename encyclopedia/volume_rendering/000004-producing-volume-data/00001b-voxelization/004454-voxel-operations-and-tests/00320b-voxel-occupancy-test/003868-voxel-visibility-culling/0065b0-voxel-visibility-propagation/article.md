# Voxel Visibility Propagation
Also called: Cascade Visibility Inheritance

## Overview
Voxel Visibility Propagation determines voxel occlusion in hierarchical voxel structures by propagating visibility states from coarser cascades into finer ones [S1, unofficial]. It solves the problem of efficiently culling invisible voxels in multi-cascade pipelines [G]. Unlike sibling methods that use local depth or frustum tests, this approach relies on cascade hierarchy to inherit occlusion flags [G]. It produces per-voxel visibility flags rather than bounding volumes [G].

## How it works
**Inputs and Outputs:**
- **Input:** Voxel positions within a target cascade, `visibility_targets` buffer, and `voxel_targets` buffer [S1, unofficial].
- **Output:** Updated `visibility_targets` buffer with per-voxel visibility flags [S1, unofficial].

**Data Structures:**
- **Cascade Structure:** Defined by `cascade_size` (e.g., `[4]u32`), `cascade_mask`, and `anchors` in `CommonUBO` [S1, unofficial].
- **Voxel Indexing:** Addressed via `indexFromCascadePos(cascade_id, voxel_pos)` [S1, unofficial].
- **Visibility Format:** Packed as `unorm4x8` (4 channels, 8-bit unsigned normalized), with zeros for unused channels [S1, unofficial].

**Steps:**
1. Iterate through voxels in the target cascade; skip if voxel position is `<= 0` or `>= 32` in any dimension [S1, unofficial].
2. If entering a new cascade (`first_entry` is true), inherit visibility from the coarser cascade: calculate `outer_voxel_pos = voxel_pos / 2`, get its index via `indexFromCascadePos(target_cascade + 1, outer_voxel_pos)`, and set `visibility` to the value at that index in `visibility_targets` [S1, unofficial]. Set `first_entry` to false [S1, unofficial].
3. Get the current voxel index `ix_voxel` using `indexFromCascadePos(target_cascade, voxel_pos)` [S1, unofficial].
4. Unpack the opacity from `voxel_targets[ix_voxel]` [S1, unofficial].
5. Store the current `visibility` (packed as `unorm4x8` with zeros for other channels) into `visibility_targets[ix_voxel]` [S1, unofficial].
6. Update `visibility` by multiplying it by `(1 - opacity)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def unpack_opacity(voxel_data):
    # [G] Standard extraction of a single float or normalized value from packed voxel data.
    return voxel_data[0]

def pack_unorm4x8(value, other_channels=0.0):
    # [G] Packs a visibility float into a 4-component 8-bit unsigned normalized vector.
    return [int(value * 255) & 0xFF, int(other_channels * 255) & 0xFF, int(other_channels * 255) & 0xFF, int(other_channels * 255) & 0xFF]

def index_from_cascade_pos(cascade_id, voxel_pos, voxel_size=32):
    # [G] Linearizes 3D voxel coordinates into a 1D buffer index.
    return cascade_id * (voxel_size ** 3) + voxel_pos[2] * (voxel_size ** 2) + voxel_pos[1] * voxel_size + voxel_pos[0]

def voxel_visibility_propagation(voxel_pos, target_cascade, voxel_size, visibility_targets, voxel_targets, cascade_state):
    # 1. Boundary Check
    if any(v <= 0 or v >= voxel_size for v in voxel_pos):
        return

    # 2. Inheritance from Coarser Cascade
    if cascade_state['first_entry']:
        outer_voxel_pos = [v // 2 for v in voxel_pos]
        outer_index = index_from_cascade_pos(target_cascade + 1, outer_voxel_pos, voxel_size)
        cascade_state['current_visibility'] = visibility_targets[outer_index]
        cascade_state['first_entry'] = False

    current_visibility = cascade_state['current_visibility']

    # 3. Local Visibility Update
    ix_voxel = index_from_cascade_pos(target_cascade, voxel_pos, voxel_size)
    opacity = unpack_opacity(voxel_targets[ix_voxel])

    visibility_targets[ix_voxel] = pack_unorm4x8(current_visibility)

    # Update visibility for subsequent voxels in the propagation chain
    cascade_state['current_visibility'] = current_visibility * (1.0 - opacity)
```

**Parameters:**
- `cascade_size`: Typically 32 voxels per dimension [S1, unofficial].
- `n_cascades`: Number of cascades, defined in `CommonUBO` [S1, unofficial].
- `min_voxel_size`: Minimum voxel size, defined in `CommonUBO` [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** Voxels outside the 0-31 range are skipped [S1, unofficial].
- **Precision:** `unorm4x8` packing introduces quantization when storing visibility [G].
- **Sequential Dependency:** The multiplicative update `visibility * (1 - opacity)` creates a sequential dependency requiring ordered thread execution or shared state within a cascade [G]. The `first_entry` flag manages cascade initialization [S1, unofficial].

## Subtopics

### [Voxel Cascade Skylight Visibility Sweep](19430-voxel-cascade-skylight-visibility-sweep.md)
A compute-shader-based algorithm that propagates skylight visibility information from coarser voxel cascades into finer ones. It determines voxel occlusion by sweeping a Bresenham line across a 2D grid of compute threads, sampling visibility targets from an outer cascade and updating the current cascade. It is chosen when skylight visibility is the primary concern and differs from the general propagation by using a Bresenham line sweep [G].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of voxels in the cascades, $O(N)$, where $N$ is the total number of voxels [G].
- **Memory Complexity:** $O(N)$ for storing `visibility_targets` and `voxel_targets` [G].
- **Performance:** The algorithm is dispatched via compute shaders, with grid dimensions calculated as `(640 + 7) / 8` threads in the reference implementation [S1, unofficial].
- **Strengths:** Efficiently handles hierarchical voxel structures by reusing coarser visibility data [G].
- **Limitations:** Requires ordered processing or shared memory for the sequential propagation step [G].
- **When to Use:** Multi-cascade voxelization pipelines where visibility inheritance reduces redundant shading [G].
- **When Not to Use:** Single-cascade structures or scenes requiring frequent full-cascade recomputation [G].

## Background
The method is described in the context of a voxel cone tracing implementation, specifically in the `Sandalmoth/voxel-cone-tracing` repository [S1, unofficial]. It is part of a larger voxelization pipeline that includes binning, cascade management, and visibility culling [G]. The use of compute shaders for this task leverages the parallel processing capabilities of modern GPUs [G].

## Sources
[S1] Sandalmoth/voxel-cone-tracing, https://github.com/Sandalmoth/voxel-cone-tracing, fetched 2026-10-26 (unofficial)

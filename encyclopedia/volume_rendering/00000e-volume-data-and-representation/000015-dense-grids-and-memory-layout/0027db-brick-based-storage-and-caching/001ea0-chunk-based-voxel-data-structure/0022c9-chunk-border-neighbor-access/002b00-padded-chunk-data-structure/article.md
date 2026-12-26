# Padded Chunk Data Structure

Also called: Chunk Padding, Extra padding layer, Halo Voxels, PaddedChunk, Padding chunk sizes

## Overview
The Padded Chunk Data Structure is a memory layout strategy for dense voxel grids that allocates a 1-voxel boundary shell around each chunk to store neighbor data [S2, unofficial]. This allows neighbor lookups during mesh generation to proceed without bounds checks or explicit cross-chunk pointer dereferencing, treating chunk borders semantically identical to internal voxels as described in [Chunk Border Neighbor Access](2860-chunk-border-neighbor-access.md). It differs from sibling methods like [Chunk Neighbor Referencing for Boundary Meshing](4171-chunk-neighbor-referencing-for-boundary-meshing.md) and [Chunk Neighbor Retrieval](6783-chunk-neighbor-retrieval.md) by duplicating boundary data within the chunk's own memory space rather than maintaining explicit links or performing runtime lookups [G].

## How it works
### Inputs and Outputs
- **Input**: Unpadded chunk dimensions (typically a multiple of 2, e.g., $32^3$) [S2, unofficial].
- **Output**: A flat memory array of size $(S+2)^3$ containing voxel data, where $S$ is the unpadded chunk size [S2, unofficial].

### Data Structures
The core structure is a flat 1D array representing a 3D volume [G].
- **Type**: Array of voxel data (e.g., `VoxelBlock` or equivalent) [G].
- **Dimensions**:
  - Let $S$ be the unpadded chunk size [S2, unofficial].
  - Padded size: $L = S + 2$ [S2, unofficial].
  - Total volume: $V_{\text{padded}} = L^3$ [S2, unofficial].
- **Layout**: The array is linearized in row-major order (X fastest, then Y, then Z) [G].

### Steps
1. Allocate chunk memory with a padded size $L = S + 2$ [S2, unofficial].
2. Populate the inner region with the chunk's local voxel data [S2, unofficial].
3. Populate the outer 1-voxel shell with data from neighboring chunks [S2, unofficial].
4. During mesh generation, ignore the padded voxels and only mesh the inner region [S2, unofficial].

### Formulas
**Linearization Index**:
For a 3D coordinate $(x, y, z)$ within the padded chunk of size $L$:
$$ \text{index} = x + L \cdot (y + L \cdot z) $$
where $0 \le x, y, z < L$ [G].

**Inner Region Bounds**:
The valid voxel data for meshing lies in:
$$ 1 \le x \le S, \quad 1 \le y \le S, \quad 1 \le z \le S $$
where $S = L - 2$ [S2, unofficial].

### Parameters
- **Padding Size**: 2 voxels along all three axes (1-voxel shell on each side) [S2, unofficial].
- **Unpadded Chunk Size**: A multiple of 2 (e.g., $32^3$) [S2, unofficial].

### Edge Cases and Pitfalls
- **Consistency**: Block updates require updating block data in two separate chunks (the original and its neighbor) to keep the padding shell consistent [S2, unofficial].
- **Thread Safety**: In multi-threaded environments, padding population must be handled exclusively on worker threads to avoid race conditions with the main thread [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def allocate_padded_chunk(unpadded_size: int) -> list:
    padded_size = unpadded_size + 2
    return [0] * (padded_size ** 3)

def populate_chunk(chunk_data: list, unpadded_size: int, local_voxels: list, neighbor_faces: dict) -> None:
    padded_size = unpadded_size + 2
    # 1. Populate inner region
    for z in range(unpadded_size):
        for y in range(unpadded_size):
            for x in range(unpadded_size):
                local_idx = x + unpadded_size * (y + unpadded_size * z)
                padded_idx = (x + 1) + padded_size * ((y + 1) + padded_size * (z + 1))
                chunk_data[padded_idx] = local_voxels[local_idx]
    # 2. Populate outer 1-voxel shell from neighbors
    # neighbor_faces maps direction tuples to lists of voxel data matching unpadded_size^2
    for face_dir, face_data in neighbor_faces.items():
        dx, dy, dz = face_dir
        for z in range(unpadded_size):
            for y in range(unpadded_size):
                for x in range(unpadded_size):
                    if dx == -1: px = 0
                    elif dx == 1: px = padded_size - 1
                    else: px = x + 1
                    if dy == -1: py = 0
                    elif dy == 1: py = padded_size - 1
                    else: py = y + 1
                    if dz == -1: pz = 0
                    elif dz == 1: pz = padded_size - 1
                    else: pz = z + 1
                    idx = px + padded_size * (py + padded_size * pz)
                    local_idx = x + unpadded_size * (y + unpadded_size * z)
                    chunk_data[idx] = face_data[local_idx]

def generate_mesh(chunk_data: list, unpadded_size: int) -> list:
    mesh_faces = []
    padded_size = unpadded_size + 2
    # 3. Mesh only the inner region, ignoring padded voxels
    for z in range(1, unpadded_size + 1):
        for y in range(1, unpadded_size + 1):
            for x in range(1, unpadded_size + 1):
                idx = x + padded_size * (y + padded_size * z)
                if chunk_data[idx] != 0:
                    mesh_faces.append((x, y, z))
    return mesh_faces
```

## Operating characteristics
- Enables efficient greedy meshing in multi-threaded environments by eliminating bounds checks and cross-chunk synchronization during meshing [S2, unofficial].
- Requires updating two chunks (original and neighbor) on block changes, increasing update complexity [S2, unofficial].
- Padding population must be handled exclusively on worker threads to avoid main-thread race conditions [S2, unofficial].
- Time and memory complexity are not given in the sources.

## Background
The technique is used in multi-threaded voxel engines, such as those built with Unity, where padding is handled on worker threads [S2, unofficial]. It is also referenced in open-source voxel projects like Infinigen [S1, unofficial].

## Sources
[S1] jameshiew/infinigen, https://github.com/jameshiew/infinigen, fetched 2026-10-27 (unofficial)
[S2] Tips for culling inner faces? : r/VoxelGameDev, https://www.reddit.com/r/VoxelGameDev/comments/210u58/tips_for_culling_inner_faces/, fetched 2026-10-27 (unofficial)

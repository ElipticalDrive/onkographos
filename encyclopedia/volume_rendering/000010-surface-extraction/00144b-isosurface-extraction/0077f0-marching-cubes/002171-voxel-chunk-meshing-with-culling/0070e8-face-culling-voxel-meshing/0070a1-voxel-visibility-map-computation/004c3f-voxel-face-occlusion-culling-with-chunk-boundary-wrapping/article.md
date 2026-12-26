# Voxel Face Occlusion Culling with Chunk Boundary Wrapping

## Overview
This method computes the occlusion status for all six faces of every voxel within a chunk, determining which faces are visible for mesh generation by checking the existence of solid neighbors [S1, unofficial]. It distinguishes itself by explicitly handling chunk boundaries through coordinate wrapping, allowing local chunk processing to correctly account for adjacent chunks without requiring global scene knowledge or complex boundary condition logic [S1, unofficial]. Unlike sibling methods that may propagate state across large distances, this approach relies on immediate neighbor checks with wrapped coordinates [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: 
  - `DIM`: A 3D integer vector (`IVec3`) representing the chunk dimensions $(X, Y, Z)$ [S1, unofficial].
  - `kind`: A data structure mapping voxel coordinates to their material or occupancy kind (e.g., solid, empty) [S1, unofficial].
  - `neighboorhood`: An array of optional pointers or references to neighbor chunk storage, indexed by chunk side [S1, unofficial].
- **Output**: 
  - `faces_occlusion`: A 3D map where each entry corresponds to a voxel in the chunk and stores a 6-bit flag (or equivalent structure) indicating whether each of the 6 faces is occluded by a neighbor [S1, unofficial].

**Data Structures**
- `IVec3`: A 3D integer vector with fields $x, y, z$ [G].
- `ChunkVoxel`: A structure representing a voxel coordinate within a chunk, convertible from/to `IVec3` [G].
- `FacesOcclusion`: A structure holding 6 boolean flags, one for each side (e.g., $+X, -X, +Y, -Y, +Z, -Z$) [G].
- `ChunkSide`: An enumeration representing the 6 sides of a chunk [G].

**Steps**
1. Initialize `faces_occlusion` for the chunk [S1, unofficial].
2. Iterate through every voxel coordinate $(x, z, y)$ in the chunk, where $0 \le x < X$, $0 \le z < Z$, and $0 \le y < Y$ [S1, unofficial].
3. For each voxel, retrieve its `kind` from the `kind` map [S1, unofficial].
4. If the voxel is empty (i.e., `kind` is `None` or equivalent):
   - Mark all 6 faces as fully occluded [S1, unofficial].
   - Store this state in `faces_occlusion` [S1, unofficial].
5. If the voxel is solid (i.e., `kind` exists):
   - Initialize a `FacesOcclusion` structure with default values (all faces potentially visible) [S1, unofficial].
   - For each of the 6 sides (directions $\vec{d}$):
     a. Compute the neighbor voxel coordinate: $\vec{n} = \vec{v} + \vec{d}$, where $\vec{v}$ is the current voxel coordinate and $\vec{d}$ is the direction vector for the side [S1, unofficial].
     b. Determine the `neighbor_kind`:
        i. If $\vec{n}$ is within the current chunk bounds (i.e., can be converted to a valid `ChunkVoxel`):
           - Retrieve `neighbor_kind` from `kind` using $\vec{n}$ [S1, unofficial].
        ii. If $\vec{n}$ is outside the current chunk:
           - Map the voxel side to a chunk side index using the provided side enumeration [S1, unofficial].
           - If a neighbor chunk exists for this side (i.e., `neighboorhood[chunk_side]` is not `None`):
             - Wrap the coordinate using Euclidean remainder: $\vec{n}_{wrapped} = \text{math::euclid\_rem}(\vec{n}, \text{DIM})$ [S1, unofficial].
             - Convert $\vec{n}_{wrapped}$ to a valid `ChunkVoxel` [G].
             - Retrieve `neighbor_kind` from the neighbor chunk's `kind` map using $\vec{n}_{wrapped}$ [S1, unofficial].
           - If no neighbor chunk exists for this side, skip this side and continue to the next side [S1, unofficial].
        iii. If no neighbor kind is found (empty space or out of bounds with no chunk), the face is not occluded by a solid neighbor [S1, unofficial].
     c. Set the occlusion flag for the current side: if `neighbor_kind` is not `None` (i.e., a solid neighbor exists), mark the face as occluded [S1, unofficial].
   - Store the resulting `FacesOcclusion` in `faces_occlusion` for the current voxel [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# SIDES: list of 6 direction tuples (dx, dy, dz) ordered to match neighboorhood indices
SIDES = [
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1)
]
SIDE_NAMES = ['+X', '-X', '+Y', '-Y', '+Z', '-Z']

def compute_faces_occlusion(DIM, kind, neighboorhood):
    faces_occlusion = {}
    X, Y, Z = DIM[0], DIM[1], DIM[2]
    for x in range(X):
        for z in range(Z):
            for y in range(Y):
                voxel_coord = (x, y, z)
                if kind(voxel_coord) is None:
                    faces_occlusion[voxel_coord] = {'fully_occluded': True}
                    continue

                faces = {'fully_occluded': False}
                for i, (dx, dy, dz) in enumerate(SIDES):
                    neighbor_coord = (x + dx, y + dy, z + dz)
                    neighbor_kind = None

                    if 0 <= neighbor_coord[0] < X and 0 <= neighbor_coord[1] < Y and 0 <= neighbor_coord[2] < Z:
                        neighbor_kind = kind(neighbor_coord)
                    else:
                        if neighboorhood[i] is not None:
                            # Python's % operator with positive modulus yields Euclidean remainder
                            wrapped_coord = (
                                neighbor_coord[0] % X,
                                neighbor_coord[1] % Y,
                                neighbor_coord[2] % Z
                            )
                            neighbor_kind = neighboorhood[i](wrapped_coord)
                        else:
                            # Missing neighbor chunk: skip this side only, continue to next side
                            continue

                    faces[SIDE_NAMES[i]] = neighbor_kind is not None

                faces_occlusion[voxel_coord] = faces
    return faces_occlusion
```

**Parameters**
- `DIM`: Chunk dimensions as a 3D integer vector $(X, Y, Z)$ [S1, unofficial].
- `neighboorhood`: Array of 6 optional neighbor chunk references, ordered by side to match `SIDES` [S1, unofficial].

**Edge Cases and Pitfalls**
- **Boundary Wrapping**: Correctly handling boundary voxels requires coordinate wrapping via Euclidean remainder to ensure coordinates map correctly into the neighbor chunk [S1, unofficial].
- **Missing Neighbor Chunks**: If a neighbor chunk is missing for a boundary side, the method skips only that side and continues processing the remaining sides, leaving the skipped face flag at its default visible state [S1, unofficial].
- **Empty Voxels**: Empty voxels are marked as fully occluded, which prevents them from contributing faces during mesh generation [S1, unofficial].

## Subtopics

### [Integer Rasterization for Occlusion Masks](16081-integer-rasterization-for-occlusion-masks.md)
A method for calculating occlusion between cells by rasterizing boundary polygons onto 2D domains using integer arithmetic and exact AABB unions. It replaces continuous analytical clipping constraints with grid-level precision, generating 2D occlusion masks for cell boundaries without sub-pixel accuracy. This approach is distinct from sibling methods by relying on deterministic integer Bresenham rasterization and exact 2D rectangle unions rather than floating-point polygon clipping or 3D projection.

## Operating characteristics
- **Time Complexity**: $O(N)$, where $N$ is the number of voxels in the chunk ($X \times Y \times Z$) [G]. Each voxel is processed once, and for each voxel, up to 6 neighbor checks are performed, each taking $O(1)$ time [G].
- **Memory Complexity**: $O(N)$ for storing the `faces_occlusion` map [G]. The `kind` map and `neighboorhood` array are inputs and not counted in the method's additional memory usage [G].
- **Measured Performance**: Not given in the sources.
- **Scaling**: Scales linearly with chunk size [G]. Larger chunks may benefit from parallelization (e.g., processing voxels in parallel), but the dependency on neighbor chunks requires careful synchronization if chunks are processed concurrently [G].
- **Strengths**: Simple to implement, efficient for local chunk processing, handles boundaries correctly via wrapping [S1, unofficial].
- **Limitations**: Requires access to neighbor chunks, which may not be available in all scenarios (e.g., streaming data) [G]. The method assumes a regular grid structure [G].
- **When to Use**: When generating meshes for voxel chunks in a larger world, and neighbor chunks are available or can be loaded on demand [G].
- **When Not to Use**: When memory is extremely constrained and storing the `faces_occlusion` map is prohibitive, or when neighbor chunks are not available and cannot be loaded [G].

## Background
This method is part of the voxel chunking pipeline for efficient mesh generation in voxel-based games and simulations [G]. The technique of chunk boundary wrapping is a common approach in voxel engines to decouple local processing from global scene structure [G].

## Sources
[S1] afonsolage/projekto, https://github.com/afonsolage/projekto, fetched 2026-10-27 (unofficial)

# Connected Component Labeling

Also called: CCL, Hoshen-Kopelman algorithm, Union-Find for voxel connectivity, Voxel Flood Fill Grouping

## Overview
Connected Component Labeling identifies and labels spatially connected subsets of voxels in a 3D grid, where a connected component is a voxel subset of maximal size such that all constituting voxels are spatially connected [S2]. It aggregates unconnected components resulting from segmentation into merged objects (VOIs) based on spatial connectivity [S2]. It is suitable for linking adjacent voxels spatially, though noted as potentially overkill for simple ID generation compared to bit-packing [S1, unofficial].

## How it works
**Inputs:**
- `voxels`: A set of occupied voxel coordinates, represented as a dictionary mapping integer coordinates (e.g., `Vector3i`) to an integer value or boolean presence [S3, S4, unofficial].
- `connectivity`: An integer specifying the adjacency rule: `6` (face-sharing only) or `26` (face, edge, and corner sharing) [S3, unofficial].

**Outputs:**
- `labels`: An array of integers corresponding to the input voxel order, where each voxel is assigned a unique component ID [S3, unofficial].
- `groups`: (Optional) A list of arrays, where each array contains the integer coordinates of a single connected component [S4, unofficial].

**Data Structures:**
- `visited`: A hash set or dictionary tracking which voxel coordinates have been assigned to a component [S3, S4, unofficial].
- `queue`: A FIFO structure for BFS traversal [S4, unofficial].
- `group`: A dynamic list storing voxel coordinates belonging to the current component [S4, unofficial].

**Parameters:**
- `connectivity`: Must be `6` or `26`. Values like `18` are not supported by standard routines [S3, unofficial].

**Steps:**
1. **Validation:** Verify `connectivity` is `6` or `26`. Raise a `ValueError` otherwise [S3, unofficial].
2. **Key Conversion:** Extract all voxel keys into an array `keys`. If neighbor expansion is required, convert voxels to keys with a margin of 1: `keys, shift = to_keys(voxels, margin=1)` [S3, unofficial].
3. **Initialization:** Create an empty `visited` set [S4, unofficial]. Create an empty `groups` list [S4, unofficial].
4. **Iteration:** For each `start_vox` in `keys`:
   - If `start_vox` is in `visited`, skip to the next key [S4, unofficial].
   - Initialize `group` list and `queue`.
   - Push `start_vox` to `queue` and mark it as `visited` [S4, unofficial].
   - Set queue index `qi = 0` [S4, unofficial].
5. **BFS Traversal:** While `qi < queue.length()`:
   - Pop `cur` from `queue[qi]` and increment `qi` [S4, unofficial].
   - Add `cur` to `group` [S4, unofficial].
   - Determine neighbor offsets based on `connectivity`:
     - For **6-connectivity**: `OFFSETS = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]` [S4, unofficial].
     - For **26-connectivity**: All 26 neighbors $(x\pm1, y\pm1, z\pm1)$ excluding $(0,0,0)$ [S3, unofficial].
   - For each `offset` in `OFFSETS`:
     - Calculate `nb = cur + offset` [S4, unofficial].
     - If `nb` is not in `visited` AND `nb` exists in `voxels`:
       - Mark `nb` as `visited` [S4, unofficial].
       - Push `nb` to `queue` [S4, unofficial].
6. **Finalization:**
   - Append `group` to `groups` [S4, unofficial].
   - If mapping back to input order: Use `searchsorted` to map the sorted `keys` labels back to the original input row order [S3, unofficial].

**Formulas:**
- Connectivity condition for 6-neighbor: $|x_1 - x_2| + |y_1 - y_2| + |z_1 - z_2| = 1$ [G].
- Connectivity condition for 26-neighbor: $\max(|x_1 - x_2|, |y_1 - y_2|, |z_1 - z_2|) = 1$ and $(x_1, y_1, z_1) \neq (x_2, y_2, z_2)$ [G].

**Edge Cases and Pitfalls:**
- Precision: Hash map lookups for integer coordinates are $O(1)$, but coordinate overflow or floating-point voxel centers must be discretized to integer grid indices before labeling [G].
- Boundaries: The algorithm naturally handles grid boundaries by checking `nb in voxels` before processing [S4, unofficial].
- Degenerate Input: Empty voxel sets return empty labels and groups. Connectivity values other than 6 or 26 (e.g., 18) will raise an error [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3i:
    __slots__ = ('x', 'y', 'z')
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other):
        return Vector3i(self.x + other.x, self.y + other.y, self.z + other.z)
    def __hash__(self):
        return hash((self.x, self.y, self.z))
    def __eq__(self, other):
        return self.x == other.x and self.y == other.y and self.z == other.z

def connected_component_labeling(voxels: dict, connectivity: int):
    if connectivity not in (6, 26):
        raise ValueError(f"Connectivity must be 6 or 26, got {connectivity}")

    keys = list(voxels.keys())
    visited = set()
    groups = []
    
    offsets_6 = [
        Vector3i(1, 0, 0), Vector3i(-1, 0, 0),
        Vector3i(0, 1, 0), Vector3i(0, -1, 0),
        Vector3i(0, 0, 1), Vector3i(0, 0, -1)
    ]
    offsets_26 = [Vector3i(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if not (dx == dy == dz == 0)]
    offsets = offsets_6 if connectivity == 6 else offsets_26

    for start_vox in keys:
        if start_vox in visited:
            continue
        group = []
        queue = [start_vox]
        visited.add(start_vox)
        qi = 0
        while qi < len(queue):
            cur = queue[qi]
            qi += 1
            group.append(cur)
            for offset in offsets:
                nb = cur + offset
                if nb not in visited and nb in voxels:
                    visited.add(nb)
                    queue.append(nb)
        groups.append(group)

    voxel_to_label = {}
    for label_id, group in enumerate(groups):
        for voxel in group:
            voxel_to_label[voxel] = label_id
    labels = [voxel_to_label[v] for v in keys]
    return labels, groups
```

## Subtopics

### [Connected Component Segmentation](10882-connected-component-segmentation.md)
Isolates specific structures (e.g., the spine in medical data) by combining automatic thresholding with connected component analysis. It differs from general CCL by explicitly selecting the largest connected component as the final segmentation mask to filter out noise and smaller artifacts.

### [Sparse Edge Extraction](23018-sparse-edge-extraction.md)
Extracts the adjacency graph of a voxel set, returning sorted unique nodes and an edge list of index pairs into the node list. It walks positive packed-key deltas to find neighbors, ensuring each undirected edge is found exactly once. It uses sorted-array membership (`searchsorted`) instead of KD-trees or dense neighbor blocks, making it efficient for sparse data. It builds on CCL and is distinct from Connected Component Segmentation by returning graph topology rather than component labels.

### Connected Component Labeling for Volume Extraction
Classifies each voxel in the source volume into either a cloud voxel or an empty voxel based on a density threshold: if the density $\rho$ at voxel $p$ is greater than a user-specified threshold $\epsilon$, it is classified as a cloud voxel [S5]. It applies a labeling process to the classified volume to assign unique labels to each region consisting of connected cloud voxels [S5]. It creates a bounding box for each connected region and extracts the volume enclosed by the bounding box as the cloud volume [S5].

### Grid Cell Labeling Algorithm
Initializes all cells containing a surface marker to Full and labels all other cells as Unknown [S6, unofficial]. It identifies an area that will be empty of particles regardless of simulation state, labels it Empty, and propagates the Empty label to all neighboring Unknown cells [S6, unofficial]. It labels all Unknown cells that are neighbors to Full cells as Full [S6, unofficial]. It labels cells containing original surface markers as Surface [S6, unofficial].

### Spherical Marker Segmentation
Keeps only the four largest objects in the scene to identify the region belonging to each sphere [S7, unofficial]. It applies a hole-filling algorithm to remove possible holes in the segmented spheres due to illumination variations [S7, unofficial].

### Plane Rectangle Extraction
Finds maximal rectangular regions of contiguous, unprocessed voxels with the same block type and orientation on a 2D plane slice [S8, unofficial]. It iterates $y$ from $0$ to $yLength$ and $x$ from $0$ to $xLength$; if `plane[x,y]` is not processed and a voxel exists, it calls `FindRectangle` [S8, unofficial]. It expands width by incrementing $x$ while criteria match, then expands height by scanning subsequent rows [S8, unofficial]. It marks all voxels in the found rectangle as processed [S8, unofficial]. Plane dimensions $xLength$ and $yLength$ are derived from `plane.GetLength(0)` and `plane.GetLength(1)` [S8, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of occupied voxels, assuming hash-map lookups are $O(1)$ [S4, unofficial]. Each voxel is visited and added to the queue at most once.
- **Memory Complexity:** $O(N)$ for the `visited` set, `queue`, and `groups` storage [S4, unofficial].
- **Performance:** Not given in the sources.
- **Strengths:** Robustly groups spatially connected noise or objects; supports both 6 and 26 connectivity [S3, unofficial].
- **Limitations:** 18-connectivity is not supported by some underlying routines [S3, unofficial]. May be overkill for simple ID generation compared to bit-packing [S1, unofficial].
- **When to use:** After segmentation to merge voxels into object volumes (VOIs) [S2]. When spatial connectivity is required to distinguish distinct objects.
- **When not to use:** When only unique IDs are needed without spatial grouping [S1, unofficial].

## Background
CCL is a fundamental image processing algorithm. In 3D voxel spaces, it is often implemented via Breadth-First Search (BFS) or Union-Find structures [S1, S4, unofficial]. The Hoshen-Kopelman algorithm is a well-known efficient implementation for 2D and 3D grids [S1, unofficial]. It is commonly applied after segmentation steps, such as K-means clustering, to aggregate unconnected components into merged objects (VOIs) [S2]. The method cites Samet & Tamminen (1988) for foundational techniques [S2].

## Sources
[S1] Voxel unique ID in 3D space, https://stackoverflow.com/questions/20286179/voxel-unique-id-in-3d-space, fetched 2026-10-26 (unofficial)
[S2] Skeletonization and 3D rendering with real time terahertz tomography, https://doi.org/10.1364/OPTCON.486227, fetched 2026-10-26
[S3] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
[S4] GitHub - Terabase-Studios/Godot-Voxel-Destruction: Allows dynamic voxel ..., https://github.com/Terabase-Studios/Godot-Voxel-Destruction, fetched 2026-10-30 (unofficial)
[S5] A sketch-based system for cloud volume retrieval from simulated dataset for realistic image synthesis, https://doi.org/10.1145/2817675.2817690, fetched 2026-11-05
[S6] Efficient computation and rendering of smoke animation, http://hdl.handle.net/2346/16985, fetched 2026-10-26 (unofficial)
[S7] Intuitive Slice-based Exploration of Volumetric Medical Data, https://doi.org/10.17488/rmib.40.3.3, fetched 2026-10-29 (unofficial)
[S8] generatives/Wrecker, https://github.com/generatives/Wrecker, fetched 2026-10-27 (unofficial)

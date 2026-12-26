# Octree
Also called: Octree Storage
## Overview
An octree is a hierarchical spatial partitioning structure that recursively subdivides 3D space into eight child nodes to efficiently represent sparse volumetric data [S1, unofficial][S2][S3, unofficial]. It solves the memory inefficiency of dense 3D arrays by allocating storage only to occupied regions and omitting empty branches [S3, S6, unofficial]. Unlike KD-trees, which use arbitrary splitting planes, octrees use fixed axis-aligned cuts, resulting in a more regular structure that maps easily to regular-spaced grids and provides predictable memory consumption [S1, unofficial]. This regularity makes octrees particularly suitable for volume rendering and large-scale sparse scenes where multi-resolution traversal is required [S1, S5, unofficial].

## How it works
### Inputs and Outputs
- **Input**: A set of 3D data points (voxels, point clouds, or surface samples) defined within a bounding volume [S2][S6, unofficial].
- **Output**: A non-balanced tree structure where internal nodes represent subdivided space and leaf nodes store occupancy flags or data payloads [S1, unofficial][S3, unofficial].

### Data Structures
Each node has up to 8 children and is not balanced [S1, unofficial].
- **Node Layout**: Each node contains pointers or indices to its parent and its 8 children to enable meaningful traversal [S5, unofficial]. Leaf nodes store data payloads such as color, density, or Gaussian attributes [S2][S6, unofficial].
- **Coordinate System**: Coordinates are stored relative to the parent sub-cube to achieve a smaller average bit-length for position data [S2].
- **Leaf Nodes**: Represent the finest resolution. If many leaf cells are located at the finest resolutions, the data structure incurs huge overhead [S6, unofficial].

### Algorithm Steps
1. **Initialization**: Start with a root node representing the entire volume space [G].
2. **Insertion/Subdivision**: Recursively subdivide space into eight child nodes based on occupied regions [S2][S3, unofficial]. Split points cut space into 8 cubes [S1, unofficial]. Memory is allocated only to occupied parts of the scene, skipping empty regions [S2].
3. **Traversal**: Traverse the octree levels to access or render data [S5, unofficial]. Use mipmapping to limit traversal depth, as excessive levels (e.g., 24 for Earth-scale maps) are costly [S5, unofficial]. Navigation to neighboring, parent, and child cells is facilitated by the tree structure [S6, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OctreeNode:
    def __init__(self, center, size, depth):
        self.center = center      # (x, y, z)
        self.size = size          # side length of the cube
        self.depth = depth        # current recursion level
        self.children = [None] * 8 # 8 possible children
        self.data = None          # Payload for leaf nodes
        self.is_leaf = True       # True if no children exist

    def insert(self, point, value):
        octant_index = self._get_octant_index(point)
        if self.is_leaf:
            if self.data is None:
                self._subdivide()
            else:
                # [G] Sources do not specify data migration logic during split; standard practice moves existing data to the appropriate child.
                self._subdivide()
        if self.children[octant_index] is not None:
            self.children[octant_index].insert(point, value)
        else:
            child_size = self.size / 2
            child_center = self._get_child_center(octant_index)
            self.children[octant_index] = OctreeNode(child_center, child_size, self.depth + 1)
            self.children[octant_index].insert(point, value)

    def _subdivide(self):
        self.is_leaf = False
        self.data = None
        child_size = self.size / 2
        for i in range(8):
            child_center = self._get_child_center(i)
            self.children[i] = OctreeNode(child_center, child_size, self.depth + 1)

    def _get_octant_index(self, point):
        idx = 0
        if point.x > self.center.x: idx |= 1
        if point.y > self.center.y: idx |= 2
        if point.z > self.center.z: idx |= 4
        return idx

    def _get_child_center(self, octant_index):
        offset = self.size / 4
        dx = offset if (octant_index & 1) else -offset
        dy = offset if (octant_index & 2) else -offset
        dz = offset if (octant_index & 4) else -offset
        return (self.center.x + dx, self.center.y + dy, self.center.z + dz)
```

### Parameters and Edge Cases
- **Max Depth**: Limits recursion. For Earth-sized maps (16.8 million meters diameter), 24 levels are required for 1m resolution, which is costly [S5, unofficial].
- **Mipmapping**: Essential for large volumes to limit traversal depth and keep granularity deltas minimal [S5, unofficial].
- **Pitfalls**: High overhead occurs if many leaf cells are at the finest resolution [S6, unofficial]. GPUs generally lack the memory capacity for massive octrees; implementation should be done on the CPU to avoid system bus bottlenecks [S5, unofficial]. Octrees are not balanced [S1, unofficial].

## Subtopics

### [Spherical Binoctree](18953-spherical-binoctree.md)
A variant that uses binary subdivision in the radial direction and polar/azimuthal subdivision to prevent radial sphoxel elongation, suitable for omnidirectional volume rendering.

## Operating characteristics
- **Time Complexity**: Traversal cost depends on tree depth; mipmapping reduces effective depth [S5, unofficial].
- **Memory Complexity**: Reduces memory usage by orders of magnitude compared to dense arrays for sparse data [S3, unofficial]. Overhead exists for pointers and children [S5, unofficial].
- **Performance**: Efficient for sparse scenes and maps easily to regular grids [S1, unofficial]. Better than 3D arrays for surface representation [S6, unofficial].
- **Strengths**: Predictable memory consumption, regular structure, supports multi-resolution traversal [S1, S3, unofficial].
- **Limitations**: High overhead if data is dense or uniformly distributed at fine levels [S6, unofficial]. GPU memory constraints for very large scales [S5, unofficial].

## Background
- **Origin**: Octrees are a standard spatial partitioning technique in computer graphics [S2].
- **History**: Used for point cloud compression [S2][S4, unofficial] and accelerating NeRF rendering [S2]. Laine's paper is referenced for sparse octree implementation [S5, unofficial].
- **Usage**: Applied in volume rendering, point cloud compression, and large-scale scene management (e.g., Earth-sized maps) [S2][S5, unofficial].

## Sources
[S1] Rendering Large Volumetric, https://forceflow.be/wp-content/uploads/2012/02/vr_overview.pdf, fetched 2026-10-24 (unofficial)
[S2] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S3] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S4] Voxel Compression: A Detailed Overview - flyriver.com, https://www.flyriver.com/g/voxel-compression, fetched 2026-10-27 (unofficial)
[S5] What kind of hardware would be required to render an Earth sized minecraft like map?, https://gamedev.stackexchange.com/questions/21951, fetched 2026-10-28 (unofficial)
[S6] How do you store voxel data?, https://stackoverflow.com/questions/27810937/how-do-you-store-voxel-data, fetched 2026-10-28 (unofficial)

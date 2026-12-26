# Sparse Voxel Octree with Bricks

Also called: Brick-based sparse voxel octree, Octree-based voxel renderer, SVO with Bricks, SVOC, Sparse Voxel Octree (SVO) with Brick Storage, Sparse Voxel Octree with 3x3x3 Bricks, Voxel Cone Tracing Octree

## Overview
Sparse Voxel Octree with Bricks is a hierarchical 3D data structure that stores voxel data in leaf nodes as small regular grids (bricks) rather than single scalar values [S1, unofficial][S2][S3, unofficial]. It differs from standard Sparse Voxel Octrees by replacing scalar leaf nodes with texture-mapped voxel volumes, allowing the renderer to sample filtered scene information (energy intensity, occlusion, and Normal Distribution Functions) with increasing precision as it descends the hierarchy [S2]. This approach solves the memory overhead of border-based interpolation in small bricks by positioning voxel centers at node corners within 3x3x3 bricks, reducing memory usage by more than half compared to duplicating neighbor borders [S2].

## How it works
### Inputs and Outputs
- **Input**: A scene defined by geometry or volumetric data; camera position and projection matrices [S1, unofficial][S2].
- **Output**: A rendered image with indirect illumination computed via cone tracing over the brick structure [S3, unofficial].

### Data Structures
The structure consists of two main components: the octree node hierarchy and the brick storage [S2].

**OctreeNode Layout**
Each node in the linear GPU memory array contains:
- `Children`: A pointer to a 2x2x2 tile of child nodes [S2]. Empty nodes are collapsed to gain memory [S2].
- `Brick`: A pointer to a small voxel volume (brick) stored in texture memory [S2].
- `Neighbor Pointers`: Pointers to spatially neighboring nodes and the parent node, enabled by the memory savings from the brick representation [S2].

**Brick Layout**
- **Dimensions**: 3x3x3 voxels [S2]. Some implementations use 8x8x8 bricks [S1, unofficial][S3, unofficial].
- **Storage**: Stored in texture memory as a 3D texture volume [S2].
- **Voxel Centering**: Voxel centers are located at the node corners, not the node centers [S2]. This ensures that trilinear interpolation samples fall within a brick covering a 2x2x2 set of nodes [S2].

### Numbered Steps
1. **Tree Construction (AddVoxel)**
   To insert a voxel at position `pos` (normalized to [0,1]^3) with value `v`:
   1. Set `node.IsSolid = false` [S1, unofficial].
   2. If `node.IsLeaf` and `maxSubdiv == 0`, set the voxel at brick coordinates `int(pos.X * BRICK_SIZE)`, `int(pos.Y * BRICK_SIZE)`, `int(pos.Z * BRICK_SIZE)` [S1, unofficial].
   3. If `node.IsLeaf` and `maxSubdiv > 0`, set `node.IsLeaf = false` and call `Subdivide()` [S1, unofficial].
   4. Scale position: `pos = pos.Scale(2)` [S1, unofficial].
   5. Extract integer coordinates `x, y, z = int(pos.X)`, `int(pos.Y)`, `int(pos.Z)` [S1, unofficial].
   6. If `pos.X >= 1`, `pos.X -= 1` (same for Y, Z) to prevent index out-of-bounds when `pos` reaches exactly 1.0 after scaling [S1, unofficial].
   7. Recursively call `node.Children[x][y][z].AddVoxel(v, pos, maxSubdiv - 1)` [S1, unofficial].

2. **Rendering (Cone Tracing)**
   1. Adapt the level of detail based on the current camera view and projection [S3, unofficial].
   2. Traverse the hierarchy to query filtered scene information (energy intensity, direction, occlusion, and local Normal Distribution Functions) with increasing precision [S2].
   3. At each node, determine the cone footprint based on the ray direction and distance [S3, unofficial].
   4. If the cone intersects the node's bounding box:
      - If the node is a leaf, sample the brick texture using hardware trilinear interpolation at the intersection point [S2].
      - If the node is internal, recurse into children [S2].
   5. Accumulate scattered light based on the sampled values [S2].

### Formulas
- **Position Scaling**: $pos_{new} = pos_{old} \times 2$ [S1, unofficial].
- **Brick Coordinate Calculation**: $b_x = \lfloor pos_X \times BRICK\_SIZE \rfloor$ [S1, unofficial].
- **Boundary Correction**: If $pos_X \ge 1$, then $pos_X = pos_X - 1$ [S1, unofficial].

### Parameters
- `BRICK_SIZE`: 8 (for 8x8x8 bricks) [S1, unofficial] or 3 (for 3x3x3 bricks) [S2].
- `MAX_OCTREE_NODES`: 1,000,000 (maximum number of nodes in the flat array) [S1, unofficial].
- `SSBO_BINDING`: 1 (shader storage buffer binding point for octree data) [S1, unofficial].
- `MAX_OCTREE_RESOLUTION`: Typically 512^3 for a 512x512 pixel viewport [S2].

### Edge Cases and Pitfalls
- **Position Truncation**: Using `int()` truncation floors positive coordinates [S1, unofficial]. The boundary check `if pos.X >= 1` is critical to prevent out-of-bounds access when the scaled position reaches exactly 1.0 [S1, unofficial].
- **Inter-Brick Continuity**: Standard brick representations require a one-voxel border to duplicate neighbors for correct interpolation, which is expensive for small bricks [S2]. The 3x3x3 corner-centered approach solves this by ensuring interpolated values are computed inside a brick covering 2x2x2 nodes, using less than half the memory of border-based approaches [S2].
- **Empty Nodes**: Empty nodes must be collapsed to save memory [S2]. This requires pointer-based traversal logic and neighbor pointers to maintain spatial coherence [S2].
- **Input Bounds**: `AddVoxel` assumes the input voxel falls within the octree bounds [S1, unofficial]. Positions must be normalized to [0,1]^3 via `ScaleToUnitDimension` before insertion [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
BRICK_SIZE = 8  # Dimension of the brick in voxels [S1, unofficial]
MAX_SUBDIV = 10

class Voxel:
    def __init__(self, r, g, b, a, normal):
        self.properties = (r, g, b, a)  # RGBA float32
        self.normal = normal  # Vec3

class Brick:
    def __init__(self, size):
        self.size = size
        # Initialize 3D array of Voxel pointers
        self.voxels = [[[None for _ in range(size)] for _ in range(size)] for _ in range(size)]

class OctreeNode:
    def __init__(self, is_leaf=True, is_solid=False):
        self.is_leaf = is_leaf
        self.is_solid = is_solid
        # 2x2x2 array of child pointers [S1, unofficial]
        self.children = [[[None for _ in range(2)] for _ in range(2)] for _ in range(2)]
        self.contents = None  # Brick instance if leaf
        self.solid_properties = None  # RGBA if solid

    def add_voxel(self, pos, voxel, max_subdiv):
        """
        Insert a voxel into the octree.
        pos: normalized position in [0, 1]^3
        voxel: Voxel object
        max_subdiv: remaining subdivision depth
        """
        self.is_solid = False  # Step 1 [S1, unofficial]
        
        if self.is_leaf:
            if max_subdiv == 0:
                # Step 2: Leaf node at max depth, store in brick
                bx = int(pos.x * BRICK_SIZE)
                by = int(pos.y * BRICK_SIZE)
                bz = int(pos.z * BRICK_SIZE)
                
                # Ensure brick exists
                if self.contents is None:
                    self.contents = Brick(BRICK_SIZE)
                
                # Set voxel in brick
                self.contents.voxels[bx][by][bz] = voxel
            else:
                # Step 3: Subdivide leaf node
                self.is_leaf = False
                self.subdivide()
        
        # Step 4: Scale position
        pos.x = pos.x * 2
        pos.y = pos.y * 2
        pos.z = pos.z * 2
        
        # Step 5: Extract integer coordinates
        x = int(pos.x)
        y = int(pos.y)
        z = int(pos.z)
        
        # Step 6: Boundary correction to prevent index out-of-bounds
        if pos.x >= 1:
            pos.x = pos.x - 1
        if pos.y >= 1:
            pos.y = pos.y - 1
        if pos.z >= 1:
            pos.z = pos.z - 1
        
        # Step 7: Recurse into child
        if self.children[x][y][z] is None:
            self.children[x][y][z] = OctreeNode()
        
        self.children[x][y][z].add_voxel(pos, voxel, max_subdiv - 1)

    def subdivide(self):
        """Create 8 children for this node."""
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    if self.children[i][j][k] is None:
                        self.children[i][j][k] = OctreeNode()
```

### Subtopics
- **Naive Octree Node Representation**: Stores a single value per node. Simpler but lacks interpolation capability. Choose when memory is extremely constrained and no filtering is needed. [Naive Octree Node Representation](2445-naive-octree-node-representation.md) [G]
- **SVRaster**: A rasterization-based approach for SVOs. Better for direct illumination and geometry rendering. Choose when direct lighting is primary. [SVRaster](2464-svraster.md) [G]
- **Dynamic Update Optimization**: Techniques for efficiently updating the SVO structure. Choose when the scene changes frequently. [Dynamic Update Optimization](4120-dynamic-update-optimization.md) [G]
- **Sparse Voxel Octree (SVO)**: The base hierarchical structure without bricks. Choose when brick interpolation is not required. [Sparse Voxel Octree (SVO)](8749-sparse-voxel-octree-svo.md) [G]

## Operating characteristics
- **Time Complexity**: Insertion is $O(\log N)$ where $N$ is the number of voxels, due to tree traversal [G]. Rendering is $O(R \cdot D)$ where $R$ is the number of rays and $D$ is the tree depth, with early termination for empty nodes [G].
- **Memory Complexity**: $O(N)$ where $N$ is the number of non-empty voxels, but with a significantly smaller constant factor than dense grids due to sparsity [G]. The brick representation adds overhead per leaf node but reduces border duplication [S2].
- **Measured Performance**: Implemented in `goxels` using OpenGL 4.3, achieving real-time frame rates for indirect illumination on scenes with millions of voxels [S1, unofficial].
- **Scaling**: Scales well with scene complexity due to sparsity [S3, unofficial]. The structure handles large and complex scenes by querying filtered information with increasing precision down the hierarchy [S2].
- **Strengths**: Hardware-accelerated interpolation, memory efficiency for sparse scenes, real-time indirect illumination [S2].
- **Limitations**: Higher memory overhead per leaf node compared to scalar leaves, complexity in managing neighbor pointers and brick boundaries [S2].
- **When to Use**: Real-time global illumination in large, sparse scenes [S3, unofficial].
- **When Not to Use**: Dense volumetric data where interpolation is not beneficial, or when memory bandwidth is the primary bottleneck [G].

## Background
The Sparse Voxel Octree with Bricks builds on the sparse voxel octree concept introduced in the Gigavoxels paper (2009, INRIA) [S1, unofficial][S2]. The specific 3x3x3 brick variant with corner-centered voxels was proposed to solve the memory inefficiency of border-based interpolation in small bricks [S2]. The method is used in real-time ray tracing and voxel cone tracing applications, such as the `goxels` renderer [S1, unofficial].

## Sources
[S1] dylanswiggett/goxels, https://github.com/dylanswiggett/goxels, fetched 2026-10-26 (unofficial)
[S2] Interactive Indirect Illumination Using Voxel Cone Tracing, https://research.nvidia.com/sites/default/files/publications/GIVoxels-pg2011-authors.pdf, fetched 2026-10-27
[S3] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)

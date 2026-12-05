# Octree Voxel Storage

Also called: Hierarchical Voxel Storage, Quadtree (2D equivalent)

## Overview
Octree Voxel Storage is a hierarchical data structure used to store voxel data efficiently by grouping adjacent voxels of the same type into larger cells, significantly reducing memory usage for sparse or uniform regions compared to flat arrays [S1, S2, S3, unofficial]. It solves the problem of high memory consumption and slow initialization times associated with dense grid storage in large voxel worlds [S1, S2, unofficial]. Unlike flat arrays which offer $O(1)$ access but waste memory on empty space, or instancing which renders all cubes regardless of occlusion, octrees allow culling of hidden faces, merging coplanar faces, and skipping empty subtrees during rendering or mesh generation [S1, S2, unofficial]. It builds on the [Octree Data Structure Layout](4518-octree-data-structure-layout.md) by applying specific traversal and subdivision logic to voxel data [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of voxel positions and their associated data (type, color, etc.), or a world bounds definition [S3, S7, unofficial].
*   **Output:** An octree structure rooted at a chunk or world boundary, supporting queries for voxel values at specific coordinates, insertion of new voxels, and removal of existing ones [S3, S7, unofficial].

**Data Structures:**
The core structure is a tree of nodes. Each node represents a cubic volume defined by a `lowerbound` and `upperbound` (inclusive integer coordinates) [S7, unofficial].
*   **Node:** Contains a reference to its parent, a list of children (which can be either child `Node` objects or `storedItem` leaves), and its bounding box [S7, unofficial].
*   **Leaf/Item:** Represents a uniform block or a single voxel [S1, S7, unofficial]. In some implementations, if a node represents a uniform value (e.g., all air or all stone), it stores that single value and has no children [S1, unofficial]. In others, leaves store specific coordinate data [S7, unofficial].
*   **Root:** The top-level node representing the entire chunk (e.g., $16 \times 16 \times 16$) or world bounds [S1, S3, unofficial].

**Numbered Steps:**

1.  **Initialization:** Create a root node representing the entire chunk or world bounds [S1, S7, unofficial].
2.  **Insertion:** For each voxel to be added:
    *   Start at the root.
    *   Check if the current node has fewer than 8 children [S7, unofficial]. If so, append the new item as a child [S7, unofficial].
    *   If the node already has 8 children (is full), it must split:
        *   Calculate the midpoint delta: $\Delta = (\text{upperbound}[i] - \text{lowerbound}[i] + 1) / 2$ for each axis $i \in \{x, y, z\}$ [S7, unofficial].
        *   Create 8 new child nodes, each covering one octant of the parent's volume [S7, unofficial].
        *   Re-insert all existing children and the new item into the appropriate new child nodes based on their coordinates [S7, unofficial].
    *   If the node is not full, determine the correct child octant for the new voxel's coordinate and recurse into that child [S7, unofficial].
3.  **Update on Modification:** When a voxel in a large uniform block is modified:
    *   Traverse to the leaf node containing that voxel [S1, unofficial].
    *   If the parent node was uniform (single value), subdivide it into 8 children [S1, unofficial].
    *   Update the specific leaf [S1, unofficial].
    *   This ensures only the affected area is split, maintaining efficiency for unchanged regions [S1, unofficial].
4.  **Removal:** To remove a voxel at position $P$:
    *   Traverse from the root to the leaf node containing $P$ [S3, S7, unofficial].
    *   Remove the item from the leaf's parent's children list [S3, S7, unofficial].
    *   If the parent now has only one child and that child represents a uniform value, the parent can be collapsed back into a single uniform node (optional optimization) [S1, unofficial].
5.  **Query Logic:** To find a voxel at a specific position $Q$:
    *   Traverse from the root to the leaf node containing $P$ [S1, unofficial].
    *   Check if the current node represents a uniform value (e.g., `IsAllOneValue`) [S1, unofficial].
    *   If not, calculate the child index based on $Q$'s relative position to the node's origin [S1, unofficial].
    *   Recurse into the child at `childIndex` [S1, unofficial].
    *   If a leaf is reached, return its stored value or data [S1, S7, unofficial].

**Formula:**
Child Index Calculation in Morton Order: `childIndex = (queryPoint.x > nodeOrigin.x) ? 4 : 0 + (queryPoint.y > nodeOrigin.y) ? 2 : 0 + (queryPoint.z > nodeOrigin.z) ? 1 : 0` [S1, unofficial]. This maps 3D coordinates to a linear child index (0-7) based on bit interleaving [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OctreeNode:
    def __init__(self, lower, upper, parent=None):
        self.lower = lower
        self.upper = upper
        self.parent = parent
        self.children = []
        self.is_uniform = False
        self.value = None

    def is_inbound(self, coord):
        return (self.lower[0] <= coord[0] <= self.upper[0] and
                self.lower[1] <= coord[1] <= self.upper[1] and
                self.lower[2] <= coord[2] <= self.upper[2])

    def get_child_index(self, origin, query_point):
        idx = 0
        if query_point[0] > origin[0]: idx += 4
        if query_point[1] > origin[1]: idx += 2
        if query_point[2] > origin[2]: idx += 1
        return idx

    def split(self):
        dx = (self.upper[0] - self.lower[0] + 1) // 2
        dy = (self.upper[1] - self.lower[1] + 1) // 2
        dz = (self.upper[2] - self.lower[2] + 1) // 2
        x1, x2, x3 = self.lower[0], self.lower[0] + dx - 1, self.upper[0]
        y1, y2, y3 = self.lower[1], self.lower[1] + dy - 1, self.upper[1]
        z1, z2, z3 = self.lower[2], self.lower[2] + dz - 1, self.upper[2]
        bounds = [
            ((x1,y1,z1), (x2,y2,z2)), ((x2+1,y1,z1), (x3,y2,z2)),
            ((x1,y1,z2+1), (x2,y2,z3)), ((x2+1,y1,z2+1), (x3,y2,z3)),
            ((x1,y2+1,z1), (x2,y3,z2)), ((x2+1,y2+1,z1), (x3,y3,z2)),
            ((x1,y2+1,z2+1), (x2,y3,z3)), ((x2+1,y2+1,z2+1), (x3,y3,z3))
        ]
        self.children = [OctreeNode(b[0], b[1], self) for b in bounds]
        self.is_uniform = False
        self.value = None

def get_octree_value(node, origin, query_point):
    if node.is_uniform:
        return node.value
    idx = node.get_child_index(origin, query_point)
    child = node.children[idx]
    child_origin = (child.lower[0], child.lower[1], child.lower[2])
    return get_octree_value(child, child_origin, query_point)

def insert_voxel(node, coord, data):
    if len(node.children) < 8:
        node.children.append({'coord': coord, 'data': data, 'node': node})
        return True
    if len(node.children) == 8:
        for child in node.children:
            if isinstance(child, OctreeNode) and child.is_inbound(coord):
                return insert_voxel(child, coord, data)
            if isinstance(child, dict) and child['coord'] == coord:
                node.children.remove(child)
                node.children.append({'coord': coord, 'data': data, 'node': node})
                return True
        node.split()
        return insert_voxel(node, coord, data)
    return False
```

**Parameters:**
*   **Chunk Size:** The base resolution of a chunk, typically $16 \times 16 \times 16$ voxels [S1, unofficial]. This determines the maximum depth of the octree for that chunk (5 levels for $16^3$: root, $8^3$, $4^3$, $2^3$, $1^3$) [S1, unofficial].
*   **Max Search Depth:** A limit on traversal depth to prevent infinite loops or stack overflows. Default value in constructor is 1000 [S7, unofficial].

**Edge Cases and Pitfalls:**
*   **Fragmentation:** In destructible worlds (e.g., Minecraft-style), extensive building can fill the octree with many small leaf nodes (single voxels), negating memory benefits [S1, unofficial].
*   **Complexity Overhead:** In chunks with high block variety or complex arrangements, the octree may use *more* memory than a flat array due to node overhead [S4, unofficial].
*   **Recursion Limits:** Deep trees can cause stack overflow [S7, unofficial].

## Subtopics

### Terrain Storage (5-Layer Octree)
A data structure for voxel terrain that uses a 5-layer octree to compress repetitive block data (e.g., air or stone) in system memory and on disk [S4, unofficial]. It divides chunks into $16 \times 256 \times 16$ blocks [S4, unofficial]. It includes a separate Position→Instance lookup table for per-position instance data (inventories, fluids) which is mostly empty [S4, unofficial]. It is chosen for terrain where simple chunks (air/stone) vastly outnumber complex ones; in complex chunks, it may increase memory usage compared to flat storage [S4, unofficial].

### Octrees with Dynamic Resolution
A data structure suggested by Bærentzen for digital sculpting where nodes are inserted at different levels in the octree, with no predefined leaf level [S5, book]. Non-empty homogenous regions are grouped at lower subdivision levels, while fine details are added at high subdivision levels [S5, book]. It is chosen when capturing high levels of detail locally while keeping memory low in large homogenous regions is required [S5, book].

### Octree Voxel Information Storage
A storage scheme where texture/material color is represented as an opacity-weighted color value (alpha pre-multiplied) and normals are pre-multiplied by opacity and stored as isotropic Gaussian lobes [S6, unofficial]. Incoming radiance is stored as direction distributions and energy proportional to the subtended solid angle, also as Gaussian lobes [S6, unofficial]. Gaussian lobes are characterized by an average vector $D$ and standard deviation $\sigma$ [S6, unofficial]. Variance is encoded via the norm $|D|$ such that $\sigma^2 = (1-|D|)/|D|$ [S6, unofficial]. Occlusion is estimated as a single average value representing the percentage of blocked rays [S6, unofficial].

### Octree-based Voxel Storage and Traversal
An implementation detail where nodes split when reaching 8 children, calculating child bounds using delta splits of the parent's lower/upper bounds [S7, unofficial]. It uses a `maxsearch` counter (default 1000) to cap traversal depth and prevent infinite loops during search/remove operations [S7, unofficial]. It is chosen when robustness against infinite recursion is prioritized, often in Python environments where recursion limits need explicit management [S7, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** Significantly reduces memory usage for sparse data. One example shows a 57% decrease in stored values compared to flat arrays for sparse terrain [S1, unofficial]. However, for dense or highly complex data, overhead may exceed flat arrays [S4, unofficial].
*   **Lookup:** $O(\log N)$ or $O(d)$ where $d$ is the depth of the tree (e.g., 5 steps for a $16^3$ chunk) [S1, unofficial]. This is slower than $O(1)$ for flat arrays but much faster than scanning [S1, unofficial].
*   **Insertion/Update:** $O(d)$ for finding the location, plus potential $O(1)$ split operations. Splitting a full node requires re-inserting existing children [S7, unofficial].

**Measured Performance:**
*   Reduces mesh generation time by allowing empty subtrees to be skipped [S2, unofficial].
*   Does not directly improve FPS compared to rendering optimizations like frustum culling, but enables them by providing efficient spatial queries [S2, unofficial].
*   Allows culling of hidden faces and merging coplanar faces, reducing overdraw compared to instancing [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Efficient storage for sparse/uniform data; supports dynamic modification; enables spatial queries and culling.
*   **Limitations:** Lookup is slower than flat arrays; fragmentation in highly dynamic worlds; overhead for dense data.

**When to Use:**
*   Use for voxel worlds with significant empty space or large uniform regions (e.g., terrain, caves).
*   Use when memory footprint is a primary constraint.
*   Do not use if $O(1)$ access is critical and data is dense, or if the world is highly fragmented with no uniform regions.

## Background
Octrees were introduced as a solution to store sparse voxel data efficiently, addressing the limitations of fixed arrays in large-scale voxel games [S1, unofficial]. The concept of grouping adjacent voxels into larger cells to reduce memory footprint is central to voxel engine design [S1, unofficial]. Variants like dynamic resolution octrees were suggested for digital sculpting to handle varying levels of detail [S5, book]. The specific Morton order traversal and chunk-based initialization are common implementations in voxel engines [S1, unofficial].

## Sources
[S1] Storing voxels for a voxel Engine in C++, https://gamedev.stackexchange.com/questions/172119/storing-voxels-for-a-voxel-engine-in-c, fetched 2026-10-26 (unofficial)
[S2] Optimising Voxel World Rendering, https://gamedev.stackexchange.com/questions/117398/optimising-voxel-world-rendering, fetched 2026-10-27 (unofficial)
[S3] ForlornU/ProceduralGeneration, https://github.com/ForlornU/ProceduralGeneration, fetched 2026-10-27 (unofficial)
[S4] DigBuild: Sandbox Voxel Game and Engine Using Vulkan, https://gredos.usal.es/handle/10366/149914, fetched 2026-10-31 (unofficial)
[S5] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S6] Implementations tasklist, https://github.com/wzchua/graphic/issues/1, fetched 2026-10-26 (unofficial)
[S7] How do people render so many voxels at once?, https://stackoverflow.com/questions/12434908/how-do-people-render-so-many-voxels-at-once, fetched 2026-10-26 (unofficial)

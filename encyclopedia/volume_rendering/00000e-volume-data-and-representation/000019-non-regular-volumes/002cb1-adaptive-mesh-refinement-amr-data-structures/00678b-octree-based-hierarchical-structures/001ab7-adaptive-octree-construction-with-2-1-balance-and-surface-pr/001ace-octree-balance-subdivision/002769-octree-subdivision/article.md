# Octree Subdivision

Also called: LiNode::subdivide

## Overview
Octree Subdivision splits a parent octree node into eight equal-sized child nodes by halving its bounding box along each axis [S1, unofficial]. It redistributes existing surfels or voxel data to the new children [S1, unofficial].

## How it works
**Inputs:** A parent node defined by its bounding box minimum $\mathbf{min}$ and maximum $\mathbf{max}$ (3D vectors) [S1, unofficial].
**Outputs:** Eight new child nodes, each with its own bounding box $(\mathbf{min}_i, \mathbf{max}_i)$ [S1, unofficial].
**Data Structures:** `LiNode` (or generic octree node) containing fields `_min` and `_max` representing the axis-aligned bounding box corners [S1, unofficial].

**Steps:**
1. **Calculate Subdivision Size:** Compute the half-extent vector $\mathbf{s}$ of the parent node: $\mathbf{s} = (\mathbf{max} - \mathbf{min}) \times 0.5$ [S1, unofficial].
2. **Validation:** Check for degenerate nodes. If $\|\mathbf{s}\| < 10^{-8}$, abort execution to prevent numerical instability [S1, unofficial].
3. **Iterate and Allocate:** Loop through index $i$ from 0 to 7 to create the eight children [S1, unofficial]:
   * Determine the child's position: $x = i \bmod 2$, $y = \lfloor i / 2 \rfloor \bmod 2$, $z = \lfloor i / 4 \rfloor$ [S1, unofficial].
   * Compute the child's minimum corner: $\mathbf{min}_i = \mathbf{min} + \mathbf{s} \times (x, y, z)$ [S1, unofficial].
   * Compute the child's maximum corner: $\mathbf{max}_i = \mathbf{min}_i + \mathbf{s}$ [S1, unofficial].
   * Instantiate the new child node with $(\mathbf{min}_i, \mathbf{max}_i)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __sub__(self, other): return Vec3(self.x-other.x, self.y-other.y, self.z-other.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __add__(self, other): return Vec3(self.x+other.x, self.y+other.y, self.z+other.z)
    def length(self): return (self.x**2 + self.y**2 + self.z**2)**0.5

def subdivide(min_corner, max_corner):
    size = (max_corner - min_corner) * 0.5
    if size.length() < 1e-8:
        raise ValueError("Node too small to subdivide")
    children = []
    for i in range(8):
        x = i % 2
        y = (i // 2) % 2
        z = i // 4
        child_min = min_corner + size * Vec3(x, y, z)
        child_max = child_min + size
        children.append((child_min, child_max))
    return children
```

**Parameters:** Precision threshold: $10^{-8}$ [S1, unofficial].

**Edge Cases:**
* **Degenerate Nodes:** If the bounding box volume is zero or near-zero, subdivision fails [S1, unofficial].
* **Floating Point Precision:** Repeated subdivision can lead to precision loss in coordinate calculations [G].

## Subtopics

### [Node Subdivision](9141-node-subdivision.md)
Node Subdivision is a method for dynamically refining an octree structure by subdividing nodes into eight children, executed in three distinct steps: flagging, allocating subnode tiles, and initializing new nodes. It solves the problem of efficiently mapping a flat list of voxel fragments onto a hierarchical spatial index by identifying which nodes require child nodes and allocating them. It is distinguished from its parent [Octree Subdivision](4029-octree-subdivision.md) by its multi-pass execution model that separates traversal, allocation, and initialization.

### Dimensional Splitting
Dimensional Splitting is a variant where subdivision is not uniform across all axes [S2, unofficial]. At each step, each dimension is either halved or not subdivided at all, depending on the other two dimensions [S2, unofficial]. For example, if a node's extent is $(4, 2, 2)$, only the dimension with extent 4 is subdivided [S2, unofficial]. This ensures that the node size in voxels becomes $\le$ the given leaf-node size in *each* dimension iteratively [S2, unofficial]. A pitfall is that the resulting octree may resemble a quadtree or binary tree in some levels depending on volume dimensions and leaf-node size [S2, unofficial].

### Octree Subdivision for Isotopic Meshing
This variant uses a balanced octree to create an isotopic mesh of an implicit surface, ensuring isotopy between the surface and the octree approximation [S3]. The subdivision process continues until for each leaf $C$, the condition $0 \notin \Box F(C) \quad \vee \quad \langle \Box \nabla F(C), \Box \nabla F(C) \rangle > 0$ is met [S3]. After subdivision, the octree must be balanced to maintain the hierarchical properties required for the isotopic approximation [S3].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] cgibson/Mr-Voxel, https://github.com/cgibson/Mr-Voxel, fetched 2026-10-27 (unofficial)
[S2] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S3] Isotopic approximation of implicit curves and surfaces, https://doi.org/10.1145/1057432.1057465, fetched 2026-10-29

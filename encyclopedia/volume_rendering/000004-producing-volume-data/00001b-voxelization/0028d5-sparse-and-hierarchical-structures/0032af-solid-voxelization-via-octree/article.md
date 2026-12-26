# Solid Voxelization via Octree

Also called: Solid Voxelization using Octree

## Overview
Solid Voxelization via Octree converts a 3D mesh into a solid voxel representation using an octree data structure, enabling efficient ray intersection testing against the solid volume [S1, unofficial]. It builds on sparse hierarchical partitioning to store only occupied regions, distinguishing itself from dense voxelization by its adaptive memory layout [G].

## How it works
The method consists of three phases: building the octree from input geometry, generating a mesh representation for visualization, and traversing the tree for ray intersection [S1, unofficial].

### Inputs and Outputs
*   **Input**: A 3D mesh (triangles) and a target resolution [S1, unofficial].
*   **Output**: An octree data structure representing the solid volume, and optionally a generated mesh for visualization [S1, unofficial].

### Data Structures
**Octree Node**
Each node is a struct aligned to 8 bytes containing three fields [S1, unofficial]:
1.  `_child_offset` (`uint32_t`): Offset to the children array in memory [S1, unofficial].
2.  `_child_masks` (`uint8_t`): An 8-bit mask representing the occupancy of the 8 children. The bits correspond to children in the order: 000, 001, 011, 010, 110, 111, 101, 100 [S1, unofficial].
3.  `_full` (`bool`): Indicates if the node is completely filled with geometry [S1, unofficial].

**Cube Vertices**
A unit cube is defined by 8 vertices at coordinates $(0,0,0)$ to $(1,1,1)$. The surface is composed of 12 triangles, requiring 36 indices [S1, unofficial].

### Parameters
*   **Resolution**: The side length of the bounding box in voxels. Must be a power of two between 2 and 4096 inclusive [S1, unofficial].

### Algorithm Steps
1.  **Build Phase**: Recursively build the octree. If the list of segments intersecting the current node's bounding box is empty, mark the node as empty and return. If resolution is 2 (leaf), determine occupancy of the 8 sub-cubes by checking if any segment intersects the z-range of the sub-cube. If resolution > 2, partition segments by X, then Y, then Z to distribute to children, recursively build children, and set masks based on non-empty children [S1, unofficial].
2.  **Mesh Generation Phase**: Traverse the octree. If node is full, add a single cube mesh for the node's bounding box. If leaf (res=2), iterate 8 children; if child mask bit is set, add a unit cube mesh at the child's offset. If inner node, iterate 8 children; if child mask bit is set, recursively traverse child node at offset + index [S1, unofficial].
3.  **Ray Traversal Phase**: Use a stack-based traversal. Start with root. For each node, compute intersection with its bounding box. If hit is valid and closer than current closest, check if node is full (update closest hit) or leaf (check 8 sub-cubes) or inner (push children to stack) [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple, Optional

TOLERANCE = 1e-5

class Node:
    def __init__(self):
        self.child_offset: int = 0
        self.child_masks: int = 0
        self.full: bool = False
        self.children: List[Node] = []

class Segment:
    def __init__(self, p1: Tuple[float, float, float], p2: Tuple[float, float, float]):
        self.p1 = p1
        self.p2 = p2

class BoundingBox:
    def __init__(self, min_pt: Tuple[float, float, float], max_pt: Tuple[float, float, float]):
        self.min = min_pt
        self.max = max_pt

def build_octree(segments: List[Segment], bbox: BoundingBox, resolution: int) -> Node:
    node = Node()
    intersecting_segs = [seg for seg in segments if segment_intersects_bbox(seg, bbox)]
    if not intersecting_segs:
        return node

    if resolution == 2:
        sub_cubes = get_sub_cubes(bbox)
        mask = 0
        for i, sub_cube in enumerate(sub_cubes):
            if any(min(seg.p1[2], seg.p2[2]) <= sub_cube.max[2] and max(seg.p1[2], seg.p2[2]) >= sub_cube.min[2] for seg in intersecting_segs):
                mask |= (1 << i)
        node.child_masks = mask
        node.full = False
    else:
        sub_cubes = get_sub_cubes(bbox)
        child_segments = [[] for _ in range(8)]
        mid_x, mid_y, mid_z = (bbox.min[0] + bbox.max[0]) / 2, (bbox.min[1] + bbox.max[1]) / 2, (bbox.min[2] + bbox.max[2]) / 2
        for seg in intersecting_segs:
            seg_mid = ((seg.p1[0] + seg.p2[0]) / 2, (seg.p1[1] + seg.p2[1]) / 2, (seg.p1[2] + seg.p2[2]) / 2)
            child_idx = 0
            if seg_mid[0] >= mid_x: child_idx |= 1
            if seg_mid[1] >= mid_y: child_idx |= 2
            if seg_mid[2] >= mid_z: child_idx |= 4
            child_segments[child_idx].append(seg)
        for i in range(8):
            child_node = build_octree(child_segments[i], sub_cubes[i], resolution // 2)
            node.children.append(child_node)
            if child_node.child_masks != 0:
                node.child_masks |= (1 << i)
        node.full = all(child.full for child in node.children)
    return node

def segment_intersects_bbox(seg: Segment, bbox: BoundingBox) -> bool:
    return not (seg.p1[0] < bbox.min[0] and seg.p2[0] < bbox.min[0] or seg.p1[0] > bbox.max[0] and seg.p2[0] > bbox.max[0] or
                seg.p1[1] < bbox.min[1] and seg.p2[1] < bbox.min[1] or seg.p1[1] > bbox.max[1] and seg.p2[1] > bbox.max[1] or
                seg.p1[2] < bbox.min[2] and seg.p2[2] < bbox.min[2] or seg.p1[2] > bbox.max[2] and seg.p2[2] > bbox.max[2])

def get_sub_cubes(bbox: BoundingBox) -> List[BoundingBox]:
    min_x, min_y, min_z = bbox.min
    max_x, max_y, max_z = bbox.max
    mid_x, mid_y, mid_z = (min_x + max_x) / 2, (min_y + max_y) / 2, (min_z + max_z) / 2
    sub_cubes = []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                new_min = (min_x + i * (mid_x - min_x), min_y + j * (mid_y - min_y), min_z + k * (mid_z - min_z))
                new_max = (mid_x + i * (max_x - mid_x), mid_y + j * (max_y - mid_y), mid_z + k * (max_z - mid_z))
                sub_cubes.append(BoundingBox(new_min, new_max))
    return sub_cubes

def create_cube_mesh(bbox: BoundingBox) -> List:
    # Standard unit cube mesh generation [G]
    vertices = [(0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1)]
    indices = [0,1,2, 0,2,3, 4,5,6, 4,6,7, 0,1,5, 0,5,4, 1,2,6, 1,6,5, 2,3,7, 2,7,6, 3,0,4, 3,4,7]
    return {"vertices": vertices, "indices": indices}

def ray_intersect_box_akari(ray_origin: Tuple[float, float, float], ray_dir: Tuple[float, float, float], bbox: BoundingBox) -> Optional[float]:
    # Akari's method for ray-box intersection (simplified slab method) [S1, unofficial]
    # Uses tolerance of 1e-5 for face determination [S1, unofficial]
    min_x, min_y, min_z = bbox.min
    max_x, max_y, max_z = bbox.max
    dx, dy, dz = ray_dir
    
    # Handle zero direction components to avoid division by zero
    if dx == 0.0:
        tx1, tx2 = -float('inf'), float('inf')
    else:
        tx1 = (min_x - ray_origin[0]) / dx
        tx2 = (max_x - ray_origin[0]) / dx
    if dy == 0.0:
        ty1, ty2 = -float('inf'), float('inf')
    else:
        ty1 = (min_y - ray_origin[1]) / dy
        ty2 = (max_y - ray_origin[1]) / dy
    if dz == 0.0:
        tz1, tz2 = -float('inf'), float('inf')
    else:
        tz1 = (min_z - ray_origin[2]) / dz
        tz2 = (max_z - ray_origin[2]) / dz

    t_enter = max(min(tx1, tx2), min(ty1, ty2), min(tz1, tz2))
    t_exit = min(max(tx1, tx2), max(ty1, ty2), max(tz1, tz2))
    if t_enter > t_exit or t_exit < 0:
        return None
    return t_enter

def traverse_octree_for_mesh(node: Node, bbox: BoundingBox, mesh: List) -> None:
    if node.full:
        mesh.append(create_cube_mesh(bbox))
        return
    if node.child_masks == 0:
        return
    if node.child_masks != 0 and len(node.children) == 0:
        sub_cubes = get_sub_cubes(bbox)
        for i in range(8):
            if node.child_masks & (1 << i):
                mesh.append(create_cube_mesh(sub_cubes[i]))
    else:
        sub_cubes = get_sub_cubes(bbox)
        for i in range(8):
            if node.child_masks & (1 << i):
                traverse_octree_for_mesh(node.children[i], sub_cubes[i], mesh)

def ray_traverse_octree(ray_origin: Tuple[float, float, float], ray_dir: Tuple[float, float, float], root: Node, bbox: BoundingBox) -> Optional[float]:
    stack = [(root, bbox)]
    closest_t = float('inf')
    while stack:
        node, node_bbox = stack.pop()
        t_hit = ray_intersect_box_akari(ray_origin, ray_dir, node_bbox)
        if t_hit is not None and t_hit < closest_t:
            if node.full:
                closest_t = t_hit
            elif node.child_masks != 0:
                if len(node.children) == 0:
                    sub_cubes = get_sub_cubes(node_bbox)
                    for i in range(8):
                        if node.child_masks & (1 << i):
                            t_sub = ray_intersect_box_akari(ray_origin, ray_dir, sub_cubes[i])
                            if t_sub is not None and t_sub < closest_t:
                                closest_t = t_sub
                else:
                    sub_cubes = get_sub_cubes(node_bbox)
                    for i in range(8):
                        if node.child_masks & (1 << i):
                            stack.append((node.children[i], sub_cubes[i]))
    return closest_t if closest_t != float('inf') else None
```

### Edge Cases and Pitfalls
*   **Floating Point Precision**: Box intersection uses a tolerance of $10^{-5}$ to determine which face was hit, which can affect accuracy in tight intersections [S1, unofficial].
*   **Resolution Limits**: Resolution must be a power of two between 2 and 4096 [S1, unofficial].
*   **Segment Intersection Logic**: The leaf occupancy check relies on Z-range intersection, which may not fully capture 3D intersection for segments parallel to the Z-axis or lying exactly on boundaries [S1, unofficial].
*   **Box Intersection Variants**: Two methods are implemented: `_intersect_box_akari` (simpler, uses component-wise max/min) and `_intersect_box` (more complex, validates intersection points against bounding box faces explicitly) [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Strengths**: Enables efficient ray intersection testing against the solid volume [S1, unofficial].
*   **Limitations**: Resolution is limited to powers of two up to 4096; floating-point precision issues in intersection tests [S1, unofficial].
*   **When to Use**: Not given in the sources.
*   **When Not to Use**: Not given in the sources.

## Background
Solid Voxelization via Octree is a technique to convert a 3D mesh into a solid voxel representation using an octree data structure [S1, unofficial]. It is used in real-time rendering applications, as demonstrated by the accompanying GPU-based ray tracer in the source code [S1, unofficial].

## Sources
[S1] Mike-Leo-Smith/SolidVoxelization, https://github.com/Mike-Leo-Smith/SolidVoxelization, fetched 2026-10-27 (unofficial)

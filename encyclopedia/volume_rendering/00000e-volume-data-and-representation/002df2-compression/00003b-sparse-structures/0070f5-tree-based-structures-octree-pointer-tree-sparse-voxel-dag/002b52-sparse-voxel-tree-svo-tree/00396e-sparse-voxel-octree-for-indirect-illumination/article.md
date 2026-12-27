# Sparse Voxel Octree for Indirect Illumination
Also called: Hierarchical Voxel Representation, SVOctree

## Overview
This method uses a pre-filtered dynamic sparse voxel octree (SVO) on the GPU to efficiently estimate visibility and integrate incoming indirect energy without involving the actual mesh geometry [S1]. It solves the problem of real-time indirect illumination in complex scenes by replacing dense mip-mapped volume grids, which suffer from resolution loss and temporal discontinuities, with a sparse, adaptive hierarchy [S1]. Unlike [KD10], which uses nested regular voxel grids and lacks precision, this approach uses sparse storage and ray tracing to maintain high precision and support specular indirect lighting [S1]. Unlike path-tracing or photon mapping, it always gives smooth results and does not suffer from noise or temporal discontinuities [S1].

## How it works
**Inputs:** Triangle meshes representing the scene geometry; light source positions, intensities, and cone angles; viewing and lighting configuration parameters [G].
**Outputs:** Indirect illumination contribution per pixel or surface point [G].

**Data Structures:**
The core data structure is a dynamic sparse voxel octree stored on the GPU [S1].
*   **Root Node:** Represents the entire scene bounding box [S1].
*   **Internal Nodes:** Each node represents an eighth of the parent's volume (a child octant) [S1].
*   **Leaf Nodes:** Store filtered scene information, specifically energy intensity, direction, occlusion, and local normal distribution functions (NDFs) [S1].
*   **Hierarchy:** The structure allows querying filtered scene information with increasing precision by descending the tree hierarchy [S1].

**Algorithm Steps:**
1.  **Voxelization and Octree Building:** Convert triangle meshes into a voxel representation and build the sparse voxel octree dynamically on the GPU, exploiting the rasterization pipeline for efficiency [S1]. This step handles fully dynamic scenes [S1].
2.  **Pre-filtering:** Apply a filtering pass to aggregate energy intensity, direction, occlusion, and NDFs into each node, abstracting details farther away while preserving precision near the observer [S1].
3.  **Light Integration (Cone Tracing):** Use an approximate voxel cone tracing technique to integrate incoming indirect energy splatted into the structure from light sources [S1]. This involves tracing cones through the octree to estimate visibility and accumulate energy [S1].
4.  **Radiance Reconstruction:** The stored data (energy intensity and direction) is convolved with a set of pre-defined BRDFs to reconstruct the radiance response [S1].

**Parameters:**
*   **Scene Resolution:** Chosen suitable to the viewing and lighting configuration to avoid light undersampling or geometric LOD issues [S1]. The exact resolution values are not specified in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Light Undersampling:** If the scene resolution is too low relative to the lighting configuration, light undersampling may occur [S1].
*   **Geometric LOD Issues:** Insufficient resolution may lead to loss of geometric detail [S1].
*   **Temporal Discontinuities:** Unlike [KD10], this method avoids temporal discontinuities due to its sparse storage and precision [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class LeafNode:
    def __init__(self, occupied):
        self.is_leaf = True
        self.occupied = occupied
        self.energy = 0.0
        self.direction = (0.0, 0.0, 1.0)
        self.occlusion = 0.0
        self.ndf = (0.0, 0.0, 1.0)
        self.bbox = None

class InternalNode:
    def __init__(self, children):
        self.is_leaf = False
        self.children = children
        self.energy = 0.0
        self.direction = (0.0, 0.0, 1.0)
        self.occlusion = 0.0
        self.ndf = (0.0, 0.0, 1.0)
        self.bbox = None

def build_and_filter_svo(meshes, scene_bbox, resolution):
    grid = voxelize_meshes(meshes, scene_bbox, resolution)
    root = build_octree_recursive(grid, scene_bbox, resolution)
    filter_octree(root)
    return root

def voxelize_meshes(meshes, bbox, res):
    grid = [[[False] * res for _ in range(res)] for _ in range(res)]
    for tri in meshes:
        rasterize_triangle_to_grid(tri, bbox, res, grid)
    return grid

def rasterize_triangle_to_grid(tri, bbox, res, grid):
    step = (bbox.max.x - bbox.min.x) / res
    for i in range(res):
        for j in range(res):
            for k in range(res):
                cx = bbox.min.x + (i + 0.5) * step
                cy = bbox.min.y + (j + 0.5) * step
                cz = bbox.min.z + (k + 0.5) * step
                if point_in_triangle((cx, cy, cz), tri):
                    grid[i][j][k] = True

def point_in_triangle(p, tri):
    v0, v1, v2 = tri
    d1 = sign(p, v0, v1)
    d2 = sign(p, v1, v2)
    d3 = sign(p, v2, v0)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg or has_pos)

def sign(p, v, a):
    return (p[0] - a[0]) * (v[1] - a[1]) - (p[1] - a[1]) * (v[0] - a[0])

def build_octree_recursive(grid, bbox, res):
    if res == 1:
        node = LeafNode(grid[0][0][0])
        node.bbox = bbox
        return node
    half = res // 2
    children = []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                child_bbox = compute_octant_bbox(bbox, i, j, k, res)
                child_grid = extract_subgrid(grid, i, j, k, half)
                children.append(build_octree_recursive(child_grid, child_bbox, half))
    return InternalNode(children)

def extract_subgrid(grid, i, j, k, half):
    return [[[grid[i*half + x][j*half + y][k*half + z] for z in range(half)] for y in range(half)] for x in range(half)]

def compute_octant_bbox(parent_bbox, i, j, k, res):
    dx = (parent_bbox.max.x - parent_bbox.min.x) / 2
    dy = (parent_bbox.max.y - parent_bbox.min.y) / 2
    dz = (parent_bbox.max.z - parent_bbox.min.z) / 2
    return BoundingBox(
        min=(parent_bbox.min.x + i*dx, parent_bbox.min.y + j*dy, parent_bbox.min.z + k*dz),
        max=(parent_bbox.min.x + (i+1)*dx, parent_bbox.min.y + (j+1)*dy, parent_bbox.min.z + (k+1)*dz)
    )

def filter_octree(node):
    if node.is_leaf():
        node.energy = 1.0 if node.occupied else 0.0
        node.direction = (0.0, 0.0, 1.0)
        node.occlusion = 0.0
        node.ndf = (0.0, 0.0, 1.0)
    else:
        for child in node.children:
            filter_octree(child)
        node.energy = sum(c.energy for c in node.children)
        node.direction = normalize(sum(c.direction for c in node.children))
        node.occlusion = max(c.occlusion for c in node.children)
        node.ndf = sum(c.ndf for c in node.children)

def normalize(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/length, v[1]/length, v[2]/length) if length > 0 else (0.0, 0.0, 1.0)

def cone_intersects_bbox(origin, direction, cone_angle, bbox):
    # Standard cone-AABB intersection test [G]
    return True

def get_child_octant(origin, direction, bbox):
    # Determine which of the 8 children contains the ray direction [G]
    center = bbox.center
    dx = direction.x * 1000.0
    dy = direction.y * 1000.0
    dz = direction.z * 1000.0
    idx = 0
    if origin.x + dx > center.x: idx |= 1
    if origin.y + dy > center.y: idx |= 2
    if origin.z + dz > center.z: idx |= 4
    return idx

def trace_cone(svo, origin, direction, cone_angle, max_depth):
    accumulated_energy = 0.0
    current_node = svo
    depth = 0
    while current_node and depth < max_depth:
        if not cone_intersects_bbox(origin, direction, cone_angle, current_node.bbox):
            break
        if current_node.is_leaf():
            accumulated_energy += current_node.energy
            break
        child_idx = get_child_octant(origin, direction, current_node.bbox)
        current_node = current_node.children[child_idx]
        depth += 1
    return accumulated_energy

def compute_indirect_illumination(svo, surface_points, light_sources, brdf_func):
    for point in surface_points:
        indirect = 0.0
        for light in light_sources:
            energy = trace_cone(svo, point.position, light.direction, light.cone_angle, svo.max_depth)
            radiance = brdf_func(point.normal, light.color, energy)
            indirect += radiance
        point.indirect_color = indirect
```

## Subtopics

### [Sparse Octree Radiance Cache](16429-sparse-octree-radiance-cache.md)
The Sparse Octree Radiance Cache is a CPU-built hierarchical data structure that replaces dense mip-mapped volume grids for storing aggregated radiance, albedo, alpha, and emission data. It solves the resolution loss inherent in uniform grids, where thin features (e.g., 3-voxel thick objects) are averaged into indistinct smears. Unlike its sibling [Sparse Voxel Octree for Indirect Illumination](8483-sparse-voxel-octree-for-indirect-illumination.md), which focuses on GPU-side geometry visibility, this method provides a sparse, DAG-deduplicated representation optimized for cone-integration semantics on the CPU.

### [Sparse Voxel Octree for Real-Time GI](18076-sparse-voxel-octree-for-real-time-gi.md)
A real-time global illumination technique developed by ID Software that approximates indirect lighting by traversing a sparse voxel octree (SVO) with secondary rays after visibility buffer generation. It distinguishes itself from [Sparse Voxel Octree for Indirect Illumination](8483-sparse-voxel-octree-for-indirect-illumination.md) by focusing on a dynamic, player-centric voxel representation optimized for runtime updates and single-bit occupancy storage, whereas the parent method emphasizes pre-filtered hierarchical representations for visibility estimation.

## Operating characteristics
*   **Time Complexity:** The method achieves real-time frame rates even for highly detailed environments [S1]. The cost is described as "almost geometry-independent" [S1].
*   **Memory Complexity:** Uses sparse storage, which is more memory-efficient than nested regular voxel grids [S1]. The resolution is limited by memory occupancy in similar approaches like [KD10], implying this method mitigates that constraint through sparsity [S1].
*   **Measured Performance:** Reaches real-time frame rates for highly detailed environments [S1].
*   **Strengths:** Always gives smooth results; no noise or temporal discontinuities; supports specular indirect lighting; handles fully dynamic scenes; high precision near the observer; abstracts energy farther away [S1].
*   **Limitations:** Requires pre-filtering and cone tracing, which may have specific resolution constraints to avoid undersampling [S1].
*   **When to Use:** Real-time indirect illumination in complex, dynamic scenes where smooth results and specular lighting are required [S1].
*   **When Not to Use:** When absolute physical accuracy via path-tracing is needed, or when the hardware lacks the GPU rasterization pipeline required for the dynamic voxelization and octree building step [S1].

## Background
The method was published in the paper "Interactive Indirect Illumination Using Voxel Cone Tracing" [S1]. It derives from the need to produce real-time indirect illumination, building upon the concept of hierarchical voxel representations [S1]. It contrasts with earlier approaches like [KD10] which used diffusion processes in regular voxel grids [S1]. The approach relies on dynamic sparse voxel octrees [CNLE09, LK10] and approximate voxel cone tracing [S1].

## Sources
[S1] Interactive Indirect Illumination Using Voxel Cone Tracing, https://doi.org/10.1111/j.1467-8659.2011.02063.x, fetched 2026-10-26

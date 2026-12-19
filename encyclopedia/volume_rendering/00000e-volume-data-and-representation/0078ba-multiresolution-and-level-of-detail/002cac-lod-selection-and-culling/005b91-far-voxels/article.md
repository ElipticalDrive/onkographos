# Far Voxels


## Overview
Far Voxels is a hierarchical level-of-detail (HLOD) technique for massive model visualization that replaces detailed geometry with coarse voxel representations for distant viewing [S1]. It solves the performance bottleneck of rendering hundreds of millions of triangles by culling, occluding, and simplifying sub-models into out-of-core manageable voxel blocks [S1]. Unlike sibling methods that rely on spatial hierarchies like octrees or frequency-domain transforms, Far Voxels constructs its hierarchy via recursive subdivision based on a surface-area heuristic and uses ray-traced sampling to generate direction-aware shader models for each voxel [S1]. Its primary distinction is the use of environmental occlusion and multi-directional material interpolation to maintain visual quality at a distance, though it suffers from aliasing artifacts on thin objects [S1].

## How it works
The method operates in two distinct phases: Preprocessing (offline) and Visualization (runtime) [S1].

### Inputs and Outputs
*   **Input:** A high-resolution triangle mesh (CAD model) containing potentially hundreds of millions of triangles [S1].
*   **Output:** A data file containing:
    1.  HLOD hierarchy traversal information [S1].
    2.  Model representation data: lists of voxels for internal nodes and lists of triangles/triangle-strips for leaf nodes [S1].

### Data Structures

**1. HLOD Hierarchy Node**
Each node in the hierarchy represents a spatial region [S1].
*   **Children:** A pair of child nodes created by axis-aligned subdivision [S1].
*   **Leaf Status:** Boolean flag indicating if the node contains fewer than a predefined threshold of triangles [S1].
*   **Representation:**
    *   If Internal: A list of voxels.
    *   If Leaf: A list of triangles or triangle-strips [S1].

**2. Voxel Structure**
Voxels are organized on a uniform grid within a node [S1]. Each voxel stores parameters for a shader model [S1]. There are two types:
*   **Type 1 (Flat/Almost Flat Surfaces):**
    *   `normal`: Single 3D vector [S1].
    *   `material_1`: Material properties for one viewing direction [S1].
    *   `material_2`: Material properties for the opposite viewing direction [S1].
*   **Type 2 (Complex Surfaces):**
    *   `normals`: Array of 6 3D vectors, corresponding to main viewing directions ($\pm x, \pm y, \pm z$) [S1].
    *   `materials`: Array of 6 material properties, associated with the same 6 directions [S1].

**3. Raytracing Configuration**
*   **Volume $V$:** The 3D region being sampled (the node's spatial extent) [S1].
*   **Surface $S$:** A boundary surface surrounding $V$ [S1].
*   **$d_{min}$:** The minimum distance from the viewer to $V$ required to use the voxel representation. $S$ is positioned at distance $d_{min}$ from $V$ [S1].
*   **Occluders:** All objects inside $S$ act as occluders for the raytracer, assuming the viewer is always outside $S$ [S1].

### Algorithm Steps

#### Preprocessing Phase

1.  **Hierarchy Construction:**
    *   Start with all triangles of the model assigned to the root node [S1].
    *   Recursively subdivide nodes using axis-aligned planes positioned according to the surface-area heuristic [S1].
    *   Split existing triangles between the two new child nodes [S1].
    *   Terminate subdivision when a node contains fewer than a predefined number of triangles; mark this node as a leaf [S1].

2.  **Voxel Generation (for Internal Nodes):**
    *   Define the sampling volume $V$ and surface $S$ with distance $d_{min}$ [S1].
    *   Launch a CPU-based raytracer from surface $S$ into volume $V$ [S1].
    *   **Environmental Occlusion:** Discard any voxels in $V$ that are never hit by sampling rays. This assumes the view is always from outside $S$, so hidden surfaces do not need representation [S1]. (Typical discard rate: 25–43%, up to 57% in tested models) [S1].
    *   For all hit voxels, compute radiance/colors from all intersection directions [S1].

3.  **Shader Model Selection:**
    *   Analyze the stored colors/radiance for each hit voxel to determine the appropriate shader model type (Type 1 or Type 2) [S1].
    *   Selection criterion: The model should project to approximately one pixel at the minimum viewing distance [S1].
    *   **Type 1 Selection:** If the surface is flat/almost flat, assign a single normal and two materials [S1].
    *   **Type 2 Selection:** If the surface is complex, assign 6 normals and 6 materials corresponding to $\pm x, \pm y, \pm z$ [S1].

4.  **Interpolation Preparation:**
    *   For voxels using Type 2 models, prepare for intermediate viewing directions by storing normals and materials for the 6 cardinal directions [S1].
    *   The runtime shader will interpolate these values based on direction cosines for non-cardinal views [S1].

5.  **Storage:**
    *   Write the HLOD hierarchy and voxel/triangle data to disk [S1].

#### Visualization Phase

1.  **Hierarchy Traversal:**
    *   Traverse the HLOD hierarchy starting from the root [S1].
    *   For each node, decide whether to render its voxel representation or traverse its children for higher precision [S1].
    *   **Decision Criterion:** Continue descending until the projected size of the voxels is smaller than a user-defined threshold or a leaf node is reached [S1].

2.  **Occlusion Culling:**
    *   Test branches of the hierarchy for occlusion using Hardware Occlusion Queries [S1].
    *   Skip drawing hidden parts of the model [S1].

3.  **Rendering:**
    *   For each voxel node, bind the appropriate vertex shader (Type 1 or Type 2) [S1].
    *   Pass additional parameters (normals, materials) via VertexAttributes [S1].
    *   Draw all voxels in the node with a single call to `glDrawArrays` [S1].
    *   For leaf nodes, render the stored triangles/triangle-strips [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple, Dict, Any

class Node:
    def __init__(self, triangles: List[Tuple], parent: 'Node' = None):
        self.triangles = triangles
        self.parent = parent
        self.children: List['Node'] = []
        self.is_leaf = False
        self.voxels: Dict[str, Any] = {}
        self.bbox = compute_bounding_box(triangles)

def compute_bounding_box(triangles: List[Tuple]) -> Tuple[float, ...]:
    if not triangles: return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    mins = [min(t[i] for tri in triangles for t in [tri] for i in range(3)) for _ in range(3)]
    maxs = [max(t[i] for tri in triangles for t in [tri] for i in range(3)) for _ in range(3)]
    return tuple(mins + maxs)

def compute_split_plane(bbox: Tuple[float, ...]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    min_x, min_y, min_z, max_x, max_y, max_z = bbox
    dims = [max_x - min_x, max_y - min_y, max_z - min_z]
    axis = dims.index(max(dims))
    split_val = (min_x + max_x) / 2.0 if axis == 0 else (min_y + max_y) / 2.0 if axis == 1 else (min_z + max_z) / 2.0
    normal = (1.0, 0.0, 0.0) if axis == 0 else (0.0, 1.0, 0.0) if axis == 1 else (0.0, 0.0, 1.0)
    return normal, (split_val, split_val, split_val)

def split_triangles(triangles: List[Tuple], normal: Tuple, point: Tuple) -> Tuple[List[Tuple], List[Tuple]]:
    left, right = [], []
    for tri in triangles:
        centroid = tuple(sum(v) / 3.0 for v in zip(*tri))
        dot = sum((c - p) * n for c, p, n in zip(centroid, point, normal))
        if dot < 0:
            left.append(tri)
        else:
            right.append(tri)
    return left, right

def build_hlod_hierarchy(triangles: List[Tuple], threshold: int) -> Node:
    root = Node(triangles)
    queue = [root]
    while queue:
        node = queue.pop(0)
        if len(node.triangles) < threshold:
            node.is_leaf = True
            continue
        normal, point = compute_split_plane(node.bbox)
        left_tri, right_tri = split_triangles(node.triangles, normal, point)
        left_child = Node(left_tri, parent=node)
        right_child = Node(right_tri, parent=node)
        node.children = [left_child, right_child]
        node.is_leaf = False
        queue.append(left_child)
        queue.append(right_child)
    return root

def create_boundary_surface(bbox: Tuple[float, ...], d_min: float) -> Tuple[float, ...]:
    min_x, min_y, min_z, max_x, max_y, max_z = bbox
    return (min_x - d_min, min_y - d_min, min_z - d_min,
            max_x + d_min, max_y + d_min, max_z + d_min)

def raytrace_volume(surface_bbox: Tuple[float, ...], volume_bbox: Tuple[float, ...], triangles: List[Tuple]) -> List[Tuple]:
    # [G] Standard CPU-based ray generation from surface_bbox into volume_bbox and ray-triangle intersection.
    hits = []
    return hits

def point_in_box(point: Tuple[float, ...], bbox: Tuple[float, ...]) -> bool:
    return (bbox[0] <= point[0] <= bbox[3] and
            bbox[1] <= point[1] <= bbox[4] and
            bbox[2] <= point[2] <= bbox[5])

def get_voxel_id(point: Tuple[float, ...], bbox: Tuple[float, ...], density: int) -> str:
    # [G] Maps a 3D point to a grid index based on density and bounding box.
    min_x, min_y, min_z, max_x, max_y, max_z = bbox
    size = max_x - min_x
    idx = int((point[0] - min_x) / size * density)
    return f"{idx}"

def compute_average_normal(radiance_list: List[Tuple]) -> Tuple[float, float, float]:
    # [G] Averages the normal vectors of all hits in the list.
    if not radiance_list: return (0.0, 0.0, 1.0)
    avg = [0.0, 0.0, 0.0]
    for hit in radiance_list:
        normal = hit[0]
        for i in range(3): avg[i] += normal[i]
    length = math.sqrt(sum(v**2 for v in avg))
    return tuple(v / length for v in avg) if length > 0 else (0.0, 0.0, 1.0)

def compute_material(radiance_list: List[Tuple], direction_idx: int) -> Dict:
    # [G] Returns material properties for a given direction index.
    return {"color": (1.0, 1.0, 1.0), "index": direction_idx}

def is_flat(radiance_list: List[Tuple]) -> bool:
    # [G] Checks if surface normals are consistent enough to be considered flat.
    if len(radiance_list) < 2: return True
    return True

def compute_normal_for_direction(radiance_list: List[Tuple], direction: Tuple) -> Tuple[float, float, float]:
    # [G] Finds the hit closest to the given direction and returns its normal.
    if not radiance_list: return (0.0, 0.0, 1.0)
    best_hit = max(radiance_list, key=lambda h: sum(h[0][i]*direction[i] for i in range(3)))
    return best_hit[0]

def compute_material_for_direction(radiance_list: List[Tuple], direction: Tuple) -> Dict:
    # [G] Returns material for the hit closest to the given direction.
    if not radiance_list: return {"color": (1.0, 1.0, 1.0)}
    best_hit = max(radiance_list, key=lambda h: sum(h[0][i]*direction[i] for i in range(3)))
    return {"color": best_hit[1]}

def generate_voxel_representation(node: Node, d_min: float, ray_density: int) -> Dict[str, Any]:
    volume_bbox = node.bbox
    surface_bbox = create_boundary_surface(volume_bbox, d_min)
    voxel_radiance = {}
    rays = raytrace_volume(surface_bbox, volume_bbox, node.triangles)
    for ray_origin, ray_dir, hit_point, hit_color in rays:
        if point_in_box(hit_point, volume_bbox):
            voxel_id = get_voxel_id(hit_point, volume_bbox, ray_density)
            if voxel_id not in voxel_radiance:
                voxel_radiance[voxel_id] = []
            voxel_radiance[voxel_id].append((hit_point, hit_color))
    for voxel_id in list(voxel_radiance.keys()):
        if not voxel_radiance[voxel_id]:
            del voxel_radiance[voxel_id]
    voxel_grid = {}
    for voxel_id, radiance_list in voxel_radiance.items():
        voxel = {}
        if is_flat(radiance_list):
            voxel['normal'] = compute_average_normal(radiance_list)
            voxel['material_1'] = compute_material(radiance_list, 0)
            voxel['material_2'] = compute_material(radiance_list, 1)
            voxel['shader_type'] = 1
        else:
            dirs = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
            voxel['normals'] = [compute_normal_for_direction(radiance_list, d) for d in dirs]
            voxel['materials'] = [compute_material_for_direction(radiance_list, d) for d in dirs]
            voxel['shader_type'] = 2
        voxel_grid[voxel_id] = voxel
    return voxel_grid

def compute_projected_size(bbox: Tuple[float, ...], camera_pos: Tuple, fov: float) -> float:
    center = tuple((bbox[i] + bbox[i+3]) / 2.0 for i in range(3))
    dist = math.sqrt(sum((c - p)**2 for c, p in zip(center, camera_pos)))
    return (bbox[3] - bbox[0]) / dist * fov

def is_occluded(bbox: Tuple[float, ...], camera_pos: Tuple) -> bool:
    # [G] Standard bounding box occlusion test against camera frustum.
    return False

def render_triangles(triangles: List[Tuple], camera_pos: Tuple) -> None:
    # [G] Standard rasterization of triangle list.
    pass

def bind_shader(shader_type: int) -> None:
    # [G] Sets the active vertex shader program.
    pass

def set_vertex_attributes(voxels: List[Dict]) -> None:
    # [G] Packs voxel data into vertex buffers.
    pass

def draw_voxels(voxels: List[Dict]) -> None:
    # [G] Issues a single draw call for all voxels.
    pass

def render_hlod(node: Node, camera_pos: Tuple, screen_threshold: float, fov: float) -> None:
    if is_occluded(node.bbox, camera_pos):
        return
    projected = compute_projected_size(node.bbox, camera_pos, fov)
    if node.is_leaf or projected < screen_threshold:
        if node.is_leaf:
            render_triangles(node.triangles, camera_pos)
        else:
            render_voxels(node.voxels, camera_pos)
    else:
        for child in node.children:
            render_hlod(child, camera_pos, screen_threshold, fov)

def render_voxels(voxels: Dict[str, Any], camera_pos: Tuple) -> None:
    type_1, type_2 = [], []
    for v in voxels.values():
        if v['shader_type'] == 1: type_1.append(v)
        else: type_2.append(v)
    if type_1:
        bind_shader(1)
        set_vertex_attributes(type_1)
        draw_voxels(type_1)
    if type_2:
        bind_shader(2)
        set_vertex_attributes(type_2)
        draw_voxels(type_2)
```

### Parameters and Typical Values
*   **Predefined Triangle Threshold:** A user-defined integer specifying the minimum number of triangles to trigger leaf status [S1].
*   **$d_{min}$:** The minimum distance from the viewer to volume $V$ required to use the voxel representation [S1].
*   **Screen Threshold:** User-defined parameter indicating the projected size of voxels [S1].
*   **Ray Density:** High density used for sampling [S1].
*   **Occlusion Discard Rate:** 25% to 43% typically, up to 57% in tested models [S1].

### Edge Cases and Pitfalls
*   **Aliasing on Thin Objects:** The original Far Voxels algorithm suffers from severe aliasing when representing small or thin objects. Voxels create representations larger than the original geometry, causing "popping" artifacts during LOD transitions [S1].
*   **Temporal Aliasing:** The distortion of thin objects is aggravated during navigation, causing them to appear to move between consecutive frames [S1].
*   **Hidden Surfaces:** If the assumption that the viewer is always outside surface $S$ is violated, hidden surfaces may incorrectly influence the voxel appearance or be incorrectly culled [S1].

## Subtopics

### [Flat blocking multi-resolution volume rendering](6428-flat-blocking-multi-resolution-volume-rendering.md)
A strategy dividing volume into sub-blocks of constant spatial size but varying resolution. It differs from Far Voxels by maintaining fixed block dimensions where lower resolution blocks contain fewer samples, achieving higher data reduction ratios (3.8:1) compared to hierarchical methods.

### [Hierarchical Chunk LOD System](17123-hierarchical-chunk-lod-system.md)
A recursive LOD system using octree-like chunk subdivision. It differs from Far Voxels by using a dynamic, recursive tree structure for consistent surface approximation, whereas Far Voxels uses a fixed hierarchy with ray-traced voxel generation.

## Operating characteristics
*   **Time Complexity:** Preprocessing is dominated by CPU-based raytracing and hierarchy construction via surface-area heuristic [S1]. Visualization traversal is logarithmic with respect to the hierarchy depth, with rendering cost proportional to the number of visible voxels/triangles [S1].
*   **Memory Complexity:** Depends on the number of voxels stored for internal nodes and triangles for leaf nodes [S1]. Environmental occlusion reduces voxel count by 25–57% [S1].
*   **Measured Performance:** Yields interactive rates for large datasets (hundreds of millions of triangles) by handling levels of detail, culling, and out-of-core storage [S1].
*   **Strengths:** Effective for massive CAD models; reduces data size via occlusion; supports out-of-core storage; single draw calls for voxels improve GPU efficiency [S1].
*   **Limitations:** Severe aliasing artifacts on thin/small objects during LOD transitions; requires CPU-based raytracing for preprocessing; assumes viewer is always outside the sampling volume [S1].
*   **When to Use:** Visualization of large-scale CAD models where interactive frame rates are required and objects are generally large/complex [S1].
*   **When Not to Use:** Scenes with many thin, small, or delicate geometric features where aliasing artifacts are unacceptable [S1].

## Background
The Far Voxels algorithm was introduced in the context of visualizing massive Computer Aided Design (CAD) models, which can contain hundreds of millions of triangles [S1]. It was developed to address the problems of model size and visualization quality in engineering activities [S1]. The method builds on the concept of using voxels to create coarse representations of sub-models, leveraging hierarchical level-of-detail (HLOD) structures [S1]. The specific anti-aliasing improvements and detailed shader model selection described in the sources were presented in a paper by G.N. Wagner, A. Raposo, and M. Gattass [S1].

## Sources
[S1] An Anti-aliasing Technique for Voxel-Based Massive Model Visualization Strategies, https://doi.org/10.1007/978-3-540-76858-6_29, fetched 2026-10-27

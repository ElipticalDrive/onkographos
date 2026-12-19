# Ray-Primitive and Segment Intersection

Also called: Intersection Ordering Optimization, Ray-Primitive and Segment Intersection Ordering

## Overview
This method optimizes volumetric ray tracing by determining the correct processing order of intersection points and segments along a ray [S1, unofficial]. It also provides a device-callable ray query interface for intersecting rays with arbitrary shapes [S2, unofficial]. It solves the problem of redundant or incorrect shading calculations when multiple objects intersect a single ray [S1, unofficial].

## How it works
The method consists of an optimization strategy for ordering intersection evaluations based on bounding boxes [S1, unofficial], and a geometric ray query interface for general shapes [S2, unofficial].

### Inputs and Outputs
**Inputs:**
- Ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ [S1, unofficial].
- List of objects, each with an axis-aligned bounding box (AABB) [S1, unofficial].
- For the ray query interface, a shape type, ray parameters, and bounds $t_{\text{min}}$, $t_{\text{max}}$ [S2, unofficial].

**Outputs:**
- Sorted lists of intersection points and segments to be processed by the shader [S1, unofficial].
- For the ray query interface, a `HitT` structure containing the first surface crossing, direction flag `HitT::m_entering`, finest element, exact flag, and normal [S2, unofficial].

### Data Structures
1. **Intersection Point List ($P$):** Contains objects classified as Class 1 (surface intersections) [S1, unofficial].
2. **Intersection Segment List ($S$):** Contains objects classified as Class 2 or 3 (volumetric/average/max-value projections) [S1, unofficial].
3. **Bounding Box:** Defined by minimum and maximum coordinates, used to compute entry and exit distances for the ray [S1, unofficial].

### Numbered Steps

#### Part 1: Intersection Ordering Optimization [S1, unofficial]

1. **Bounding Box Intersection:** For each object, compute the entry and exit points of the ray with its bounding box to determine potential intersections [S1, unofficial].
2. **Classification:**
   - **Class 1:** Surface intersection objects. Distance metric is the entry point of the bounding box [S1, unofficial].
   - **Class 2:** Average-value projection objects. Distance metric is the exit point of the bounding box [S1, unofficial].
   - **Class 3:** Max-value projection objects. Distance metric is the exit point of the bounding box [S1, unofficial].
3. **Sorting:** Sort lists $P$ and $S$ by their respective distance metrics [S1, unofficial]. The sources imply a unified processing order where Class 1 points are processed before Class 2/3 segments that might contain them, or segments occluded by closer Class 1 points [S1, unofficial].
4. **Initialize Tracker:** Set $D_{\text{min}} = \infty$ to track the closest intersection point [S1, unofficial].
5. **Process Intersection Points (Class 1):** Iterate through sorted list $P$. For each point, if its distance is less than $D_{\text{min}}$, update $D_{\text{min}}$ to this distance [S1, unofficial]. This establishes the closest surface intersection $P_t$ [S1, unofficial].
6. **Process Intersection Segments (Class 2/3):** Iterate through sorted list $S$. Use $D_{\text{min}}$ to cull or terminate calculations:
   - If a Class 1 intersection occurs within a Class 4 segment, compute the average value only for the sub-segment outside the Class 1 intersection, not the entire segment [S1, unofficial].
   - If a Class 1 intersection occurs after a Class 2 or 3 intersection start, perform the Class 1 calculation first. This reduces the segment length for the Class 2/3 calculation or allows early termination of Class 3 [S1, unofficial].
   - **Class 3 Early Termination:** For max-value projection, if the maximum value encountered along the ray up to point $P_t$ is $v_t$, the Class 3 calculation can terminate as soon as a value $v_2$ is encountered such that $v_2 > v_t$. This requires the Class 1 calculation to be performed first to establish $P_t$ [S1, unofficial].

#### Part 2: Ray Query Interface [S2, unofficial]

1. **Query Execution:** Call `firstHit(shape, ray, tMin, tMax)` to find the first surface crossing in either direction [S2, unofficial].
2. **Inside-Ray Handling:** If a ray starts inside a solid, the query reports the exit point to prevent holes or inside-out meshes from passing as outside intersections [S2, unofficial].
3. **Segment Crossing Check:** Call `intersects(shape, a, b)` to check if a segment crosses the surface, using different end signs to answer without marching [S2, unofficial].

### Formulas

**Ray-AABB Intersection Distances:**
For each axis $i \in \{x, y, z\}$:
$$ t_{1,i} = \frac{\text{bbox}_{\min,i} - o_i}{d_i} $$
$$ t_{2,i} = \frac{\text{bbox}_{\max,i} - o_i}{d_i} $$
$$ t_{\text{enter},i} = \min(t_{1,i}, t_{2,i}) $$
$$ t_{\text{exit},i} = \max(t_{1,i}, t_{2,i}) $$
$$ t_{\min} = \max_i(t_{\text{enter},i}) $$
$$ t_{\max} = \min_i(t_{\text{exit},i}) $$
Intersection exists if $t_{\min} \le t_{\max}$ and $t_{\max} \ge 0$ [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_ray_aabb_intersection(origin, direction, bbox):
    """
    Computes t_min and t_max for ray-AABB intersection.
    bbox: {'min': (x,y,z), 'max': (x,y,z)}
    Returns (t_min, t_max) or None if no intersection.
    Handles rays starting inside the box by clamping t_min to 0.0.
    """
    t_min = -float('inf')
    t_max = float('inf')

    for i in range(3):
        if direction[i] == 0:
            if origin[i] < bbox['min'][i] or origin[i] > bbox['max'][i]:
                return None
        else:
            t1 = (bbox['min'][i] - origin[i]) / direction[i]
            t2 = (bbox['max'][i] - origin[i]) / direction[i]
            t_enter = min(t1, t2)
            t_exit = max(t1, t2)

            t_min = max(t_min, t_enter)
            t_max = min(t_max, t_exit)

    if t_max < 0 or t_min > t_max:
        return None

    # Clamp t_min to 0.0 if the ray starts inside the box
    if t_min < 0.0:
        t_min = 0.0

    return (t_min, t_max)

def process_intersection_ordering(ray_origin, ray_dir, objects):
    """
    Optimizes processing order of intersection points and segments.
    objects: list of dicts with 'bbox' (min, max), 'class' (1, 2, 3), 'id'.
    Returns sorted lists of points and segments to process.
    """
    points = []
    segments = []

    for obj in objects:
        result = compute_ray_aabb_intersection(ray_origin, ray_dir, obj['bbox'])
        if result is None:
            continue

        t_min, t_max = result

        if obj['class'] == 1:
            points.append({
                'id': obj['id'],
                'distance': t_min,
                't_min': t_min,
                't_max': t_max
            })
        else:
            segments.append({
                'id': obj['id'],
                'class': obj['class'],
                'distance': t_max,
                't_min': t_min,
                't_max': t_max
            })

    points.sort(key=lambda p: p['distance'])
    segments.sort(key=lambda s: s['distance'])

    d_min = float('inf')
    closest_point = None

    for p in points:
        if p['distance'] < d_min:
            d_min = p['distance']
            closest_point = p

    processed_segments = []

    for seg in segments:
        if seg['t_max'] < d_min:
            continue

        if seg['t_min'] <= d_min <= seg['t_max']:
            processed_segments.append({
                'id': seg['id'],
                'type': 'partial',
                't_start': seg['t_min'],
                't_end': d_min,
                't_start_2': d_min,
                't_end_2': seg['t_max']
            })
        else:
            processed_segments.append({
                'id': seg['id'],
                'type': 'full',
                't_min': seg['t_min'],
                't_max': seg['t_max']
            })

    return points, processed_segments
```

### Parameters and Edge Cases
- **Inside Ray:** If a ray starts inside a solid, it must report the exit point to prevent holes or inside-out meshes from passing as outside intersections [S2, unofficial].
- **Class 1 vs Class 2/3:** Class 1 calculations are generally faster and should be performed first to reduce segment lengths or enable early termination for Class 3 [S1, unofficial].
- **Parallelism:** Not given in the sources.

## Subtopics

### [Linear Edge Intersection](868-linear-edge-intersection.md)
Linear Edge Intersection determines the precise position where an isosurface intersects a grid edge by linearly interpolating between the scalar field values at the two vertices defining that edge. It solves the problem of locating surface geometry within a discrete voxel grid, serving as the fundamental geometric primitive for contouring algorithms like Marching Cubes and ray-marching isosurface extraction. It sets itself apart from its siblings by assuming a strictly linear variation of the scalar field along the edge, providing an exact algebraic solution for the intersection point under that assumption, whereas [Iterative Bisection Intersection Refinement](880-iterative-bisection-intersection-refinement.md) uses numerical approximation and [Hermite Interpolation for Isosurface Extraction](13666-hermite-interpolation-for-isosurface-extraction.md) uses gradient data for higher-order accuracy.

### [Voxel selection via pick ray intersection](893-voxel-selection-via-pick-ray-intersection.md)
This method extracts spatial information from a simulation by mapping 2D screen coordinates to 3D voxel indices, serving as a direct manipulation interface for tasks such as segmentation seed selection. It computes the corresponding seed voxel from user clicks and drags on the image plane.

### [Ray-Segment Intersection](5050-ray-segment-intersection.md)
Computes the intersection between a 2D ray (origin $O$, direction $D$) and a line segment (endpoints $A, B$), returning the intersection point and validity parameters $t$ and $s$. It is distinguished from [Linear Edge Intersection](868-linear-edge-intersection.md) by its explicit handling of the ray's forward direction constraint and the segment's bounded domain via Cramer's rule, rather than solving for infinite lines.

### [Boundary Segment Validity Conditions](7652-boundary-segment-validity-conditions.md)
Boundary Segment Validity Conditions define the geometric and topological constraints required for a line segment connecting two points on a polygonal mesh to be classified as a valid spatial boundary segment. These conditions ensure that the segment represents a true visibility boundary rather than a segment penetrating the geometry. This method is distinct from sibling methods like [Linear Edge Intersection](868-linear-edge-intersection.md) and [Voxel selection via pick ray intersection](893-voxel-selection-via-pick-ray-intersection.md) by explicitly validating the segment against mesh normals and intersection geometry to prevent penetration artifacts.

## Operating characteristics

### Time and Memory Complexity
- Sorting the intersection lists takes $O(N \log N)$ where $N$ is the number of objects intersected by the ray [S1, unofficial]. The processing step is $O(N)$ [S1, unofficial].
- Specific time complexity for the ray query interface is not given in the sources [S2, unofficial].

### Measured Performance
- Specific performance metrics are not given in the sources [S1, unofficial]. The method is designed to reduce total computation by avoiding unnecessary segment evaluations [S1, unofficial].

### Scaling
- The method scales with the number of objects intersected by the ray [S1, unofficial].

### Strengths and Limitations
- **Strengths:** Reduces redundant shading calculations; enables early termination for max-value projections; handles complex ordering of surface and volumetric intersections [S1, unofficial].
- **Limitations:** Requires classification of objects into classes; relies on accurate bounding box intersection; does not solve the analytic intersection itself but orders the results [S1, unofficial].

### When to Use
- Use when rendering scenes with multiple overlapping volumetric objects or mixed surface/volume data where shading costs are high and early termination is possible [S1, unofficial].

### When Not to Use
- Use when only a single primitive intersection is needed (use sibling methods) [S1, unofficial].

## Background

### Origin
The intersection ordering optimization was introduced by Sobierajski et al. in "Volumetric Ray Tracing" [S1, unofficial]. The ray query interface for general shapes was developed as part of the EBGeometry project [S2, unofficial].

### History and Development
The method evolved from the need to optimize volumetric ray tracing, where shading calculations are expensive. By ordering intersections and culling segments, significant performance gains are achieved [S1, unofficial]. The EBGeometry project extended ray queries to support various shape types with device-callable interfaces [S2, unofficial].

### Where it is Used
- Volumetric ray tracers [S1, unofficial].
- General-purpose geometry libraries supporting ray queries on meshes and distance fields [S2, unofficial].

## Sources

[S1] Volumetric Ray Tracing, https://www.cs.drexel.edu/~david/Classes/Papers/p11-sobierajski.pdf, fetched 2026-10-28 (unofficial)
[S2] [DO NOT MERGE] Renderer: ray queries on any shape, a renderer and an SDL2 viewer (1/3), https://github.com/rmrsk/EBGeometry/pull/214, fetched 2026-10-26 (unofficial)

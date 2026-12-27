# Ray-Primitive and Segment Intersection

Also called: Intersection Ordering Optimization, Ray-Primitive and Segment Intersection Ordering

## Overview
This method optimizes the evaluation of multiple ray-primitive and ray-segment intersections along a single ray by enforcing a strict processing order that minimizes redundant computation and enables early termination [S1, unofficial]. It solves the problem of inefficient shading when a ray intersects multiple objects or segments, ensuring that the closest intersection point is determined before segment calculations begin, thereby reducing the length of segments that require expensive shader evaluation [S1, unofficial].

## How it works
**Inputs:**
- A ray $R$ defined by origin $O$ and direction $D$ [S1, unofficial].
- A set of objects, each with a bounding box and an associated intersection class (Class 1: point intersection; Class 2: average-value segment; Class 3: max-value projection segment; Class 4: segment containing a point intersection) [S1, unofficial].
- Intersection lists $P$ (points) and $S$ (segments) derived from bounding box tests [S1, unofficial].

**Outputs:**
- A sorted list of intersection points $P_{sorted}$ [S1, unofficial].
- A processed list of intersection segments $S_{processed}$ ready for shading [S1, unofficial].
- The closest intersection point $P_{closest}$ and its distance $D_{min}$ [S1, unofficial].

**Data Structures:**
- `IntersectionPoint`: fields `object_id`, `distance`, `class_type` (1-4), `value` (if computed) [S1, unofficial].
- `IntersectionSegment`: fields `object_id`, `start_distance`, `end_distance`, `class_type` (2-4) [S1, unofficial].
- `Dmin`: scalar, initialized to $\infty$ [S1, unofficial].

**Steps:**
1. **Bounding Box Test:** For each object, compute the entry ($t_{entry}$) and exit ($t_{exit}$) points of the ray with its bounding box [S1, unofficial].
2. **List Generation:** Generate lists $P$ and $S$ containing potential intersection points and segments for objects whose bounding boxes are intersected by the ray [S1, unofficial].
3. **Sorting:** Sort list $P$ by distance. The sorting distance depends on the class: for Class 1, distance is $t_{entry}$; for Classes 2 and 3, distance is $t_{exit}$ [S1, unofficial]. This ordering ensures that Class 1 calculations are prioritized to establish $P_{closest}$ early [S1, unofficial].
4. **Point Processing:** Initialize $D_{min} = \infty$. Iterate through $P_{sorted}$. Compute the exact intersection for each point. If a point is closer than $D_{min}$, update $D_{min}$ and store $P_{closest}$ [S1, unofficial].
5. **Segment Processing:** Iterate through $S$. Use $D_{min}$ to avoid or terminate calculations early. Only segments occurring closer than $D_{min}$ or containing it are computed [S1, unofficial].
   - If a segment contains $P_{closest}$ (i.e., $S_{start} < D_{min} < S_{end}$) and is Class 4, compute the average value only for the sub-segments outside $P_{closest}$ [S1, unofficial].
   - If a segment is Class 2 or 3 and starts before $P_{closest}$, reduce the segment length to start at $D_{min}$ or allow early termination [S1, unofficial].
   - **Early Termination for Class 3:** Maintain a running maximum value $v_t$ up to the current point $P_t$. If a new value $v_2 > v_t$ is encountered, terminate the segment calculation early [S1, unofficial].
6. **Shading:** Pass $P_{closest}$, $S_{processed}$, and the ray to the shading routine [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_ray_intersections(ray_origin, ray_dir, objects):
    points = []
    segments = []
    # Step 1 & 2: Bounding box test and list generation
    for obj in objects:
        t_entry, t_exit = ray_intersect_bbox(ray_origin, ray_dir, obj.bbox)
        if t_entry is not None:
            cls = obj.intersection_class
            if cls == 1:
                points.append({'object': obj, 'distance': t_entry, 'class': cls})
            elif cls in [2, 3, 4]:
                segments.append({'object': obj, 'start': t_entry, 'end': t_exit, 'class': cls})
    
    # Step 3: Sort points by distance
    # Class 1 sorts by entry, Classes 2/3 sort by exit
    points.sort(key=lambda p: p['distance'])
    
    # Step 4: Process Points
    d_min = float('inf')
    p_closest = None
    
    for p in points:
        # [G] Standard analytic ray-primitive intersection for Class 1 geometry
        dist, val = ray_intersect_primitive(ray_origin, ray_dir, p['object'])
        p['distance'] = dist
        p['value'] = val
        if dist < d_min:
            d_min = dist
            p_closest = p
            
    # Step 5: Process Segments
    processed_segments = []
    
    for seg in segments:
        # Use Dmin to avoid or terminate calculations early
        if seg['start'] >= d_min:
            continue
            
        if seg['start'] < d_min < seg['end']:
            if seg['class'] == 4:
                # Compute average only for sub-segments outside the Class 1 point
                val1 = integrate_segment(ray_origin, ray_dir, seg['object'], seg['start'], d_min)
                val2 = integrate_segment(ray_origin, ray_dir, seg['object'], d_min, seg['end'])
                processed_segments.append({'object': seg['object'], 'values': [val1, val2], 'class': seg['class']})
            elif seg['class'] in [2, 3]:
                if seg['class'] == 3:
                    # Early termination for Class 3
                    v_t = -float('inf')
                    max_val = -float('inf')
                    # [G] March along segment from d_min to seg['end']
                    for t in sample_segment(ray_origin, ray_dir, seg['object'], d_min, seg['end']):
                        v = t
                        if v > v_t:
                            v_t = v
                        if v > v_t:
                            break
                    max_val = v_t
                    processed_segments.append({'object': seg['object'], 'value': max_val, 'class': seg['class']})
                else:
                    val = integrate_segment(ray_origin, ray_dir, seg['object'], d_min, seg['end'])
                    processed_segments.append({'object': seg['object'], 'value': val, 'class': seg['class']})
        else:
            # Segment entirely before Dmin
            if seg['class'] == 2:
                val = integrate_segment(ray_origin, ray_dir, seg['object'], seg['start'], seg['end'])
                processed_segments.append({'object': seg['object'], 'value': val, 'class': seg['class']})
            elif seg['class'] == 3:
                val = max_sample_segment(ray_origin, ray_dir, seg['object'], seg['start'], seg['end'])
                processed_segments.append({'object': seg['object'], 'value': val, 'class': seg['class']})
            elif seg['class'] == 4:
                val = integrate_segment(ray_origin, ray_dir, seg['object'], seg['start'], seg['end'])
                processed_segments.append({'object': seg['object'], 'value': val, 'class': seg['class']})
                
    return p_closest, processed_segments
```

**Parameters:**
- $D_{min}$: Initialized to infinity [S1, unofficial].
- $v_t$: Running maximum value for Class 3 segments [S1, unofficial].
- $v_2$: Current value encountered during Class 3 traversal [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Ray Starting Inside:** If a ray starts inside a solid, it must report the exit point to prevent holes or inside-out meshes from passing as outside intersections [S2, unofficial].
- **Class 1 within Class 4:** If a Class 1 intersection occurs within a Class 4 segment, the segment calculation must exclude the point, requiring careful interval splitting [S1, unofficial].
- **Precision:** Floating-point precision errors at $D_{min}$ can cause segments to be incorrectly skipped or double-processed [G].

## Subtopics

### [Linear Edge Intersection](868-linear-edge-intersection.md)
Linear Edge Intersection determines the precise position of an isosurface intersection on a cube edge by linearly interpolating between the two vertices defining that edge, based on their scalar field values and the target isovalue. It sets itself apart from its siblings by providing an analytic, closed-form solution based on the assumption of linear scalar variation, offering a balance of computational speed and geometric accuracy, whereas [Iterative Bisection Intersection Refinement](880-iterative-bisection-intersection-refinement.md) uses numerical approximation and [Linear Intersection Approximation](1232-linear-intersection-approximation.md) ignores scalar values entirely [G].

### [Voxel selection via pick ray intersection](893-voxel-selection-via-pick-ray-intersection.md)
Voxel selection via pick ray intersection is a method to extract spatial information from a simulation or volume by determining which voxel corresponds to a user's 2D screen input (mouse click or drag). It solves the problem of translating 2D screen coordinates into 3D voxel indices for direct manipulation, such as segmentation seeding or painting. Unlike [Ray-Box Intersection for Interaction](2638-ray-box-interaction-for-interaction.md) which focuses on bounding box entry/exit for editing, this method often employs discrete traversal algorithms (like Bresenham's) or analytic ray-solid intersection to pinpoint the specific voxel index. It differs from [FBO-based Picking / Color Buffer Hit Testing](6454-fbo-based-picking-color-buffer-hit-testing.md) by computing the voxel index mathematically rather than via framebuffer readback.

### [Ray-Segment Intersection](5050-ray-segment-intersection.md)
Computes the intersection between a 2D ray (origin $O$, direction $D$) and a line segment (endpoints $A, B$), returning the intersection point and validity parameters $t$ and $s$. It is distinguished from [Linear Edge Intersection](868-linear-edge-intersection.md) by its explicit handling of the ray's forward direction constraint and the segment's bounded domain via Cramer's rule, rather than solving for infinite lines.

### [Boundary Segment Validity Conditions](7652-boundary-segment-validity-conditions.md)
Boundary Segment Validity Conditions define the geometric and topological constraints required for a line segment connecting two points on a polygonal mesh to be classified as a valid spatial boundary segment. These conditions ensure that the segment represents a true visibility boundary rather than a segment penetrating the geometry. This method is distinct from sibling methods like [Linear Edge Intersection](868-linear-edge-intersection.md) and [Voxel selection via pick ray intersection](893-voxel-selection-via-pick-ray-intersection.md) by explicitly validating the segment against mesh normals and intersection geometry to prevent penetration artifacts.

### Ray Query Interface
Provides device-callable ray queries for any shape type. `firstHit(shape, ray, tMin, tMax)` returns the first surface crossing, including direction (`HitT::m_entering`), finest element (tape leaf or mesh face), exact flag, and normal. `intersects(shape, a, b)` checks segment-surface crossing [S2, unofficial]. A ray starting inside a solid reports the exit point to prevent holes or inside-out meshes from passing as outside [S2, unofficial]. `intersects` uses different end signs to answer without marching [S2, unofficial]. Pitfall: A ray starting inside a solid must report the exit point; otherwise, a hole seen from within or an inside-out mesh could incorrectly pass for an outside intersection [S2, unofficial]. Used in `EBGeometry_Ray.hpp`, forwarded by `Tape::firstHit()` and `Tape::intersects()` [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** $O(N)$ to store the bounding box intersection lists [S1, unofficial].
- **Performance:** Reduces overall computation time by avoiding expensive segment calculations for segments that are occluded by closer point intersections [S1, unofficial].
- **Strengths:** Significant speedup in scenes with many overlapping objects or complex segment projections [S1, unofficial].
- **Limitations:** Requires pre-computation of bounding boxes and classification of intersection types [S1, unofficial].
- **When to Use:** Volumetric ray tracing with multiple projection types (point, average, max) and overlapping objects [S1, unofficial].
- **When Not to Use:** Not given in the sources.

## Background
Originated in the context of volumetric ray tracing optimization, specifically in the work of Sobierajski et al. [S1, unofficial]. The method is used in renderers that support mixed intersection types (e.g., surface points and volume segments) to improve performance [S1, unofficial]. The Ray Query Interface variant is part of the EBGeometry library, providing a generic ray casting API [S2, unofficial].

## Sources
[S1] Volumetric Ray Tracing, https://www.cs.drexel.edu/~david/Classes/Papers/p11-sobierajski.pdf, fetched 2026-10-28 (unofficial)
[S2] [DO NOT MERGE] Renderer: ray queries on any shape, a renderer and an SDL2 viewer (1/3), https://github.com/rmrsk/EBGeometry/pull/214, fetched 2026-10-26 (unofficial)

# Bounding Volume Culling

Also called: Distance-based Culling, Ray Termination by Distance

## Overview
Bounding Volume Culling is an optimization that limits raymarching to a specific bounding volume, dropping rays that exceed a certain distance from the eye or miss the volume entirely to speed up rendering [S1, unofficial][S3, unofficial][S4]. It differs from its parent, [Early Termination and Probabilistic Path Control](1791-early-termination-and-probabilistic-path-control.md), which terminates rays based on accumulated opacity or transmittance thresholds, by discarding rays based on geometric bounds rather than radiometric contribution [S1, unofficial][S3, unofficial][S4]. Unlike [Empty-space skipping](1002-empty-space-skipping.md), which skips empty voxels within a volume, Bounding Volume Culling rejects rays that do not intersect the volume's outer boundary at all [S3, unofficial][S4].

## How it works
The method varies by bounding shape, but the core principle is geometric rejection before or during traversal [S3, unofficial].

### Inputs and Outputs
*   **Input:** Ray origin $O$, ray direction $D$, bounding volume geometry (e.g., sphere, AABB, or cloud boundary) [G].
*   **Output:** Valid ray segment $[t_{enter}, t_{exit}]$ for marching, or a signal to discard the ray and assign a background color [S3, unofficial].

### Data Structures
*   **Bounding Sphere:** Defined by center $C$ and radius $R$ [G].
*   **AABB:** Defined by minimum corner $B_{min}$ and maximum corner $B_{max}$ (6 planes) [G].
*   **Cloud Bounding Box:** Rectangular prism enclosing the cloud volume [S4].

### Steps for Distance-Based Culling (Sphere Tracing)
This variant limits the total distance traveled by the ray [S1, unofficial].

1.  Initialize total distance traveled $t = 0$ [G].
2.  In each iteration, compute the distance to the closest surface $d_{surface}$ and advance the ray: $t \leftarrow t + d_{surface}$ [G].
3.  Track the total distance traveled by the ray ($t$) [S1, unofficial].
4.  Check if $t$ exceeds a predefined limit $t_{max}$ [S1, unofficial].
5.  If $t > t_{max}$, terminate the raymarch process [S1, unofficial].

### Steps for AABB Culling
This variant uses the outer boundaries of the data volume to quickly reject rays [S3, unofficial].

1.  Define the bounding object as the six planar faces of the rectangular grid volume [S3, unofficial].
2.  For each pixel, test the cast ray against the six bounding faces before initiating the full volume trace [S3, unofficial].
3.  If the ray misses the bounding volume, immediately assign a background/empty color to the pixel and skip volume traversal [S3, unofficial].

### Steps for Scene Delimitation (Smits' Algorithm)
This variant uses bounding boxes to delimit cloud volumes [S4].

1.  Calculate the segment of the Euclidean straight line along which rendering must be performed according to the bounding box intersection [S4].
2.  Discard rays that never hit the boundaries of the rectangular prism containing the cloud [S4].
3.  Avoid iterations over spheres outside the camera view frustum [S4].

### Pseudocode: AABB Intersection Test
```python
def aabb_cull(ray_origin, ray_direction, b_min, b_max):
    """
    Returns (t_enter, t_exit) if the ray intersects the AABB, else None.
    Implements the standard slab method for testing ray-AABB intersection [G].
    """
    t_enter = -float('inf')
    t_exit = float('inf')
    
    for i in range(3):
        if abs(ray_direction[i]) < 1e-8:
            # Ray is parallel to the slab planes
            if ray_origin[i] < b_min[i] or ray_origin[i] > b_max[i]:
                return None
        else:
            inv_d = 1.0 / ray_direction[i]
            t1 = (b_min[i] - ray_origin[i]) * inv_d
            t2 = (b_max[i] - ray_origin[i]) * inv_d
            
            if t1 > t2:
                t1, t2 = t2, t1
            
            t_enter = max(t_enter, t1)
            t_exit = min(t_exit, t2)
            
            if t_enter > t_exit:
                return None
                
    if t_exit < 0:
        return None
        
    return (t_enter, t_exit)
```

### Parameters
*   $t_{max}$: Maximum distance from the eye. Typical values depend on scene scale; [S1, unofficial] mentions a maximum step count of 64, implying a distance limit based on step size.

### Edge Cases and Pitfalls
*   **Parallel Rays:** Rays parallel to AABB faces must be handled to avoid division by zero [G].
*   **Origin Inside:** If the ray origin is inside the bounding volume, $t_{enter}$ may be negative; the march should start from $t=0$ or the positive $t_{enter}$ depending on whether back-face culling is desired [G].

## Subtopics

### [Bounding Spheres Optimization](1567-bounding-spheres-optimization.md)
Bounding Spheres Optimization reduces the computational cost of sphere tracing by grouping scene objects into larger enclosing spheres, thereby eliminating unnecessary distance calculations during ray traversal. It differs from its parent, [Bounding Volume Culling](1239-bounding-volume-culling.md), which typically discards rays entirely based on geometric bounds, by deferring the evaluation of individual object distances until the ray actually penetrates the enclosing volume. Unlike [Orthogonal Culling Optimization](4034-orthogonal-culling-optimization.md), which pre-computes object visibility via orthogonal projection to reduce per-step evaluations, Bounding Spheres Optimization dynamically manages the active set of distance fields based on ray proximity.

### Heap-based Bounding Volume Culling for Sphere Tracing
An algorithm to find the closest object in a collection by maintaining a heap of bounding volume distances [S2]. It computes distances to bounding volumes first, then contents, culling based on the smallest bounding volume distance [S2].
1. Compute distances to each bounding volume in the union/collection [S2].
2. Create a heap of these distances [S2].
3. Initialize $d_{min}$ to infinity [S2].
4. Loop: Let $d_{content}$ be $\min(d_{min}, \text{distance to contents of top BV})$ [S2].
5. Remove top of heap [S2].
6. Let $d_{bv}$ be distance to new top BV [S2].
7. Stop if $d_{content} < d_{bv}$ or heap empty [S2].
8. Return $d_{content}$ [S2].
Parameter: $d_{bv}$ is the distance to the bounding volume currently at the top of the heap [S2].

### Axis-Aligned Bounding Box (AABB) Culling
A spatial acceleration technique that uses the outer boundaries of the data volume to quickly reject rays that do not intersect the volume, avoiding unnecessary computation [S3, unofficial]. It defines the bounding object as the six planar faces of the rectangular grid volume and tests the cast ray against these faces before initiating the full volume trace [S3, unofficial]. If the ray misses, it assigns a background color and skips traversal [S3, unofficial].

### Scene Delimitation with Bounding Boxes
Uses bounding boxes to delimit cloud volumes and Smits' algorithm to limit ray-marching to the volume inside the cloud's boundaries, discarding rays that never hit the boundaries [S4]. It calculates the segment of the Euclidean straight line for rendering based on the bounding box intersection [S4]. Each spheroid in the candidates' lists has a pointer to its corresponding voxel grid [S4]. Implementation is typically in a GPU fragment shader with very reduced linear cost [S4].

## Operating characteristics
*   **Time Complexity:** $O(1)$ for simple AABB or Sphere intersection tests per ray [S3, unofficial][S4]. For Heap-based culling, it is $O(N \log N)$ to build the heap and $O(\log N)$ per step to manage the active set, where $N$ is the number of objects [S2].
*   **Memory Complexity:** $O(N)$ to store bounding volumes [S2, S4].
*   **Performance:** Significantly reduces the number of samples taken per ray by eliminating rays that do not intersect the volume [S3, unofficial][S4]. For cloud rendering, it increases frames-per-second (FPS) by discarding rays that never hit the boundaries [S4].
*   **Strengths:** Simple to implement; highly effective for sparse scenes or large empty spaces [S3, unofficial].
*   **Limitations:** The overhead of quick bounding-volume distance checks is, in most cases, a small price to pay for the benefit of avoiding many expensive but useless distance computations [S2].
*   **When to use:** When the volume has a well-defined, compact bounding shape and a significant portion of rays miss the volume entirely [S3, unofficial][S4].

## Background
Bounding volumes have been used since the early days of ray tracing to reduce computation time for locating objects [S3, unofficial]. The technique of using bounding boxes to delimit cloud volumes and optimize ray-marching via Smits' algorithm was applied in real-time GPU volumetric cloud rendering [S4]. The concept of limiting raymarching to a bounding volume to drop rays based on distance was popularized in online tutorials on raymarching distance fields [S1, unofficial]. The heap-based approach for sphere tracing was described as a mechanism for culling processing of intricate geometries irrelevant to the current task [S2].

## Sources
[S1] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S2] (PDF) Sphere Tracing: A Geometric Method for the Antialiased Ray ..., https://www.researchgate.net/publication/2792108_Sphere_Tracing_A_Geometric_Method_for_the_Antialiased_Ray_Tracing_of_Implicit_Surfaces, fetched 2026-10-27
[S3] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
[S4] Efficient Algorithms for Real-Time GPU Volumetric Cloud Rendering with Enhanced Geometry, https://doi.org/10.3390/sym10040125, fetched 2026-10-26

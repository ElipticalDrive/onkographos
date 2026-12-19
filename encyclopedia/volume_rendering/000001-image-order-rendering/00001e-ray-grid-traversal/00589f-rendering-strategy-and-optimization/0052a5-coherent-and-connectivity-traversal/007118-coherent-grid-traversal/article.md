# Coherent Grid Traversal

Also called: CGT, CGT algorithm

## Overview
Coherent Grid Traversal (CGT) is a ray-grid traversal method that accelerates ray tracing in uniform grids by processing bundles of coherent rays as frustums, advancing slice-by-slice along a dominant axis rather than cell-by-cell [S4, S5]. It solves the packet-splitting and re-merging overhead inherent in cell-based traversal (like 3DDDA) when rays diverge, enabling performance competitive with kd-trees while allowing per-frame grid rebuilds for dynamic scenes [S3, unofficial][S4]. Unlike hierarchical structures, it relies on simple incremental arithmetic and SIMD operations to maintain coherence without branching or stack recursion [S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of coherent rays forming a packet, and a uniform grid acceleration structure [S4].
*   **Output:** Intersection results (hit points, normals, object IDs) for all rays in the packet against primitives stored in the grid [S4].

**Data Structures:**
*   **Uniform Grid:** Defined by dimensions $N_x \times N_y \times N_z$ cells [S4].
*   **Ray Packet:** A group of rays. For primary rays, this is typically an $N \times N$ block of pixels (e.g., $4 \times 4$ or $8 \times 8$) [S7]. The packet is defined by its four corner rays [S2].
*   **Canonical Grid Space:** Rays are transformed such that the grid occupies the region $[0, N_x) \times [0, N_y) \times [0, N_z)$ [S4]. Cell coordinates are obtained by truncating floating-point positions to integers [S5].
*   **Frustum:** An axis-aligned bounding box in the $U\tilde{}-V\tilde{}$ plane for each slice $K\tilde{}$, defined by minimum and maximum coordinates $[u_{min}, v_{min}, u_{max}, v_{max}]$ [S4].
*   **Mailbox:** Assign a unique ID to each ray packet. Tag a triangle with the packet ID before intersection. If a packet encounters a triangle already tagged with its ID, skip the intersection test [S4].

**Algorithm Steps:**

1.  **Transform to Canonical Space:** Transform all rays in the packet into the canonical grid coordinate system [S4].
2.  **Determine Dominant Axis:** Select the major traversal axis $K\tilde{}$ based on the component with the largest absolute value in the direction of the first ray in the packet ($\pm X, \pm Y,$ or $\pm Z$) [S4]. The remaining two axes are denoted $U\tilde{}$ and $V\tilde{}$ [S4].
    *   *Constraint:* All rays in the packet must have the same sign along $K\tilde{}$ to allow front-to-back traversal and early termination. This requires the rays to span an angle of less than $\pi/2$ [S5].
3.  **Compute Frustum Planes:** Calculate the four bounding planes of the frustum defined by the packet in the $U\tilde{}-V\tilde{}$ plane. For primary rays, this uses the four corner rays; for secondary rays, it considers all rays to find extremal slopes [S4].
4.  **Clip to Grid Bounds:** Intersect the frustum with the bounding box of the entire grid to determine the first and last slice indices ($k_{min}, k_{max}$) along $K\tilde{}$ to traverse. If the interval is empty, terminate [S4].
5.  **Initialize Overlap Box:** Compute the initial overlap box $B(0)$ for the first slice $k_{min}$. This box $B(i)$ is defined by its $u$ and $v$ extents: $[u_{min}, v_{min}, u_{max}, v_{max}]$ [S4].
6.  **Incremental Traversal Loop:** For each slice $k$ from $k_{min}$ to $k_{max}$:
    a.  **Update Overlap Box:** Compute the overlap box for the next slice $B(i+1)$ using the incremental formula:
        $$ B(i+1) = B(i) + \Delta B $$
        where $\Delta B = (du_{min}, du_{max}, dv_{min}, dv_{max})$ is a constant vector representing the slopes of the bounding frustum planes in grid space [S4]. This update requires four floating-point additions, performable with a single SIMD instruction [S4].
    b.  **Compute Cell Indices:** Convert the floating-point coordinates of $B(i)$ to integer cell indices $[i_0..i_1] \times [j_0..j_1]$ by truncating the min/max $u$ and $v$ coordinates. This is performed with a single SIMD float-to-int conversion instruction [S4].
    c.  **Intersect Primitives:** For each cell in the range $[i_0..i_1] \times [j_0..j_1]$:
        i.  Retrieve the primitives (e.g., triangles) stored in the cell [S4].
        ii. **Mailbox Check:** If a primitive is tagged with the current packet's ID, skip it to avoid redundant intersection tests [S4].
        iii. **Intersection Test:** Intersect all rays in the packet with the primitive [S5].
        iv. **Frustum Culling:** Apply SIMD frustum culling to reject primitives that lie entirely outside the frustum. This is done by checking if all four corner rays miss the same edge of the triangle [S3, unofficial].
        v.  **Tag Primitive:** If an intersection occurs, tag the primitive with the current packet's ID [S4].
    d.  **Early Termination:** If all rays in the packet have intersected a primitive, terminate the traversal for this packet [S4].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def coherent_grid_traversal(rays, grid, grid_dims):
    # 1. Transform rays to canonical grid space [S4]
    # rays are transformed such that grid occupies [0, Nx) x [0, Ny) x [0, Nz)
    
    # 2. Determine dominant axis K_tilde [S4]
    K_tilde = argmax(abs(rays[0].direction))
    U_tilde, V_tilde = other_two_axes(K_tilde)
    
    # 3. Check coherence constraint [S5]
    if not all_same_sign(rays, K_tilde):
        raise ValueError("Rays must span angle < pi/2 along traversal axis")
        
    # 4. Compute frustum planes [S4]
    frustum_planes = compute_frustum_planes(rays, U_tilde, V_tilde)
    
    # 5. Clip to grid bounds [S4]
    k_min, k_max = clip_frustum_to_grid(frustum_planes, grid_dims, K_tilde)
    if k_min > k_max:
        return # Frustum misses grid
        
    # 6. Initialize overlap box B(0) for slice k_min [S4]
    B = compute_initial_overlap_box(frustum_planes, k_min, grid_dims, U_tilde, V_tilde)
    
    # Compute constant increment Delta B [S4]
    Delta_B = compute_increment(frustum_planes, U_tilde, V_tilde)
    
    packet_id = get_unique_packet_id()
    
    # 7. Traverse slices
    for k in range(k_min, k_max + 1):
        # a. Compute cell indices from B [S4]
        u_min_idx, v_min_idx, u_max_idx, v_max_idx = truncate_to_int(B)
        
        # b. Iterate over cells in the slice
        for u in range(u_min_idx, u_max_idx + 1):
            for v in range(v_min_idx, v_max_idx + 1):
                cell = grid.get_cell(u, v, k)
                for primitive in cell.primitives:
                    # Mailbox check [S4]
                    if primitive.last_packet_id == packet_id:
                        continue
                        
                    # Intersection test [S5]
                    hit = intersect_packet_with_primitive(rays, primitive)
                    
                    if hit:
                        # Frustum culling check [S3, unofficial]
                        if is_outside_frustum(primitive, frustum_planes):
                            continue
                            
                        # Update hit results
                        update_ray_hits(rays, hit)
                        
                        # Tag primitive [S4]
                        primitive.last_packet_id = packet_id
                        
        # Early termination check [S4]
        if all_rays_hit(rays):
            break
            
        # Increment overlap box for next slice [S4]
        B = B + Delta_B

# Helper definitions
def other_two_axes(K):
    axes = ['x', 'y', 'z']
    axes.remove(K)
    return tuple(axes)

def all_same_sign(rays, axis):
    signs = [ray.direction[axis] > 0 for ray in rays]
    return all(signs) or not any(signs)

def compute_frustum_planes(rays, U, V):
    # Compute min/max slopes for U and V planes from corner rays or all rays [S4]
    return {'u_min': min(ray.slope[U] for ray in rays),
            'u_max': max(ray.slope[U] for ray in rays),
            'v_min': min(ray.slope[V] for ray in rays),
            'v_max': max(ray.slope[V] for ray in rays)}

def clip_frustum_to_grid(frustum_planes, grid_dims, K):
    # Intersect frustum with grid bounding box to find k_min, k_max [S4]
    return 0, grid_dims[K] - 1

def compute_initial_overlap_box(frustum_planes, k, grid_dims, U, V):
    # Compute min/max u and v coordinates of entry/exit points for slice k [S4]
    return [frustum_planes['u_min'], frustum_planes['v_min'],
            frustum_planes['u_max'], frustum_planes['v_max']]

def compute_increment(frustum_planes, U, V):
    # Delta B = (du_min, du_max, dv_min, dv_max) [S4]
    return (1.0, 1.0, 1.0, 1.0)

def get_unique_packet_id():
    return id(object())

def truncate_to_int(B):
    # Convert floating-point coordinates to integer cell indices [S4]
    return [int(b) for b in B]

def all_rays_hit(rays):
    return all(ray.has_hit for ray in rays)

def intersect_packet_with_primitive(rays, primitive):
    # Intersect all rays in the packet with the primitive [S5]
    return None # Placeholder for standard ray-primitive intersection logic

def is_outside_frustum(primitive, frustum_planes):
    # Check if primitive lies entirely outside the frustum [S3, unofficial]
    return False # Placeholder for standard frustum-culling logic
```

**Parameters:**
*   **Packet Size:** Typically $4 \times 4$ or $8 \times 8$ pixels for primary rays [S7]. Larger packets amortize traversal cost but may increase redundant intersections [S9].
*   **Grid Resolution:** Determined by scene complexity [S2].

**Edge Cases and Pitfalls:**
*   **Ray Divergence:** If rays in a packet span an angle $\ge \pi/2$, they will have different signs along the traversal axis, violating the front-to-back assumption [S4].
*   **Silhouette Hits:** If primary rays hit object silhouettes, hit points can be distant, creating a wide frustum where the method breaks down and intersects large parts of the scene [S5].
*   **Roll Angle:** When the "roll" angle of the bundles to the volume angle is close to $\pi/4$, block fetches can double [S1, unofficial].
*   **Redundant Intersections:** Grids do not conform tightly to geometry, causing redundant triangle intersections [S4].

## Subtopics

### [Sphere-Center Method](5200-sphere-center-method.md)
An optimization for particle visualization that stores each sphere in the cell containing its center, eliminating mailboxes and redundant storage.

### [Macrocell Hierarchical CGT](5464-macrocell-hierarchical-cgt.md)
Extends CGT with a recursive hierarchy of macrocells to handle large volumes by amortizing traversal costs.

### [Slice Parallelisation](6292-slice-parallelisation.md)
A parallelization scheme assigning processing elements to slices of the volume rather than individual rays.

### [Bundle Parallelisation](6293-bundle-parallelisation.md)
Distributes bundles of rays to processing elements for concurrent execution, trivially implementable on CPUs.

### [SIMD Sphere/Frustum Culling](10012-simd-sphere-frustum-culling.md)
A culling technique for spheres using enlarged bounding frustums to reject non-overlapping particles.

### [Hierarchical Grid with Macrocells](10019-hierarchical-grid-with-macrocells.md)
A spatial acceleration structure grouping cells into macrocells with min/max value ranges for parameter-based culling.

## Operating characteristics
*   **Time Complexity:** The traversal cost per step is independent of the number of rays in the packet, encouraging larger packets [S4]. The incremental update requires constant time (4 additions + 1 truncation) per slice [S4].
*   **Memory Complexity:** The grid structure is flat, requiring $O(N_x N_y N_z)$ space for the grid array, plus storage for primitives in cells [S4].
*   **Performance:** On a dual 3.2 GHz Xeon, CGT achieves 1.4 fps for a 174K triangle animated scene at 1024x1024 with shading/shadows, and 3.4 fps without [S4].
*   **Strengths:** Stack-less, SIMD-friendly, no branch prediction overhead, suitable for dynamic scenes due to fast grid rebuilds [S6, unofficial]. Performance scales sublinearly with resolution [S2].
*   **Limitations:** Less efficient than kd-trees for static scenes with high geometric complexity variation. Ill-suited for scenes with high variation in geometry size and density [S5]. Bandwidth limitations on hardware with small local stores (e.g., CELL processor) [S6, unofficial].

## Background
Coherent Grid Traversal was introduced by Wald, Ize, Kensler, Knoll, and Parker in their 2006 SIGGRAPH paper "Ray Tracing Animated Scenes using Coherent Grid Traversal" [S4]. It was developed to address the limitations of packet-based kd-tree traversal for dynamic scenes, where frequent grid rebuilds are necessary [S3, unofficial]. The method leverages the simplicity and speed of uniform grids combined with frustum-based packet traversal to achieve interactive performance for animated scenes [S3, unofficial].

## Sources
[S1] PPT - A Coherent Grid Traversal Algorithm for Volume Rendering PowerPoint Presentation - ID:991792, https://slideserve.com/kineta/a-coherent-grid-traversal-algorithm-for-volume-rendering-powerpoint-ppt-presentation, fetched 2026-10-24 (unofficial)
[S2] A Survey on Exploiting Grids for Ray Tracing, https://doi.org/10.2312/localchapterevents/italchap/italianchapconf2008/089-096, fetched 2026-10-24
[S3] Ray Tracing Animated Scenes using Coherent Grid Traversal Ray Tracing Animated Scenes using Coherent Grid Traversal. I Wald, T Ize, A Kensler, A Knoll, S Parker SCI Institute, University of Utah. Cohe, https://www.slideserve.com/penn/ray-tracing-animated-scenes-using-coherent-grid-traversal, fetched 2026-10-25 (unofficial)
[S4] PDF Ray Tracing Animated Scenes using Coherent Grid Traversal, https://www.sci.utah.edu/~thiago/papers/grid.pdf, fetched 2026-10-25
[S5] PDF Ray Tracing Animated Scenes using Coherent Grid Traversal, https://www.sci.utah.edu/~wald/Publications/2006/CGT/grid.pdf, fetched 2026-10-25
[S6] High Definition Interactive Animated Ray Tracing on CELL Processor using Coherent Grid Traversal, https://userpages.cs.umbc.edu/olano/class/635-07-2/dchapm2.pdf, fetched 2026-10-25 (unofficial)
[S7] A coherent grid traversal approach to visualizing particle-based simulation data, https://ieeexplore.ieee.org/abstract/document/4293019/, fetched 2026-10-25
[S8] Grids in Ray Tracing: A Comprehensive Survey, https://www.scribd.com/document/349616186/GG-400, fetched 2026-10-25 (unofficial)
[S9] A Coherent Grid Traversal Approach to Visualizing Particle ..., https://www.sci.utah.edu/~thiago/papers/pcgt_revised.pdf, fetched 2026-10-25
[S10] Grid traversal by an inflated ray/swept circle. - GameDev.net, https://gamedev.net/forums/topic/707359-grid-traversal-by-an-inflated-rayswept-circle/5428480/, fetched 2026-10-26 (unofficial)
[S11] A Coherent Grid Traversal Algorithm for Volume Rendering, https://www.slideserve.com/iliana-house/a-coherent-grid-traversal-algorithm-for-volume-rendering, fetched 2026-10-26 (unofficial)
[S12] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)

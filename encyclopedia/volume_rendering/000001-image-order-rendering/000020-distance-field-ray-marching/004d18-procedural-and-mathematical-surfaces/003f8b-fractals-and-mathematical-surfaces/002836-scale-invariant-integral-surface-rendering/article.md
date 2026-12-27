# Scale-Invariant Integral Surface Rendering

Also called: SCALIS rendering, method using homothetic distance and quadratic polynomial interpolation

## Overview
Scale-Invariant Integral Surface Rendering (SCALIS) is a rendering algorithm for scale-invariant integral surfaces that reduces computation time by using an initial sampling strategy based on homothetic distance to segment primitives, a field mapping combined with quadratic polynomial interpolation, and an efficient GPU implementation using an A-buffer [S1]. Unlike sphere-tracing, which suffers from a well-known problem of maximal number of steps along grazing rays, this method provides a reduction in the maximal number of steps required along grazing rays [S1].

## How it works
**Inputs:**
- Skeleton primitives (random or procedural) defined by sphere-cone supports and Hermite data (position, radius, derivative) [S1].
- Isosurface threshold (isovalue 0) [S1].
- Ray parameters: six directions along the main axes, uniform origin sampling on the model's bounding-box faces, and a total of 10 million rays per model for statistics [S1].

**Outputs:**
- Rendered image (depth and color) via an A-buffer [S1].
- Per-ray statistics (average, median, and maximal number of steps) [S1].

**Data Structures:**
- **Skeleton Primitives:** Each primitive stores its geometric support (sphere-cone) and Hermite data [S1].
- **A-buffer:** A per-pixel structure storing depth values and primitive IDs to handle overlapping primitives and occlusion [S1].
- **Ray Heap:** A heap structure used during the ray processing loop to store segment primitives; it must be large enough to accommodate all primitives whose supports overlap the initial intervals defined by the argument of the minimum of homothetic distance [S1].

**Algorithm Steps:**
1. **Skeleton Generation:** Generate or update skeleton primitives on the CPU at each parameter change [S1].
2. **Bounding Box:** Compute the axis-aligned bounding-box (AABB) from the sphere-cone supports of all primitives [S1].
3. **Ray Launching:** Launch sets of rays in six directions (three main axes with positive and negative orientations) [S1]. Sample ray origins uniformly in the associated bounding-box's face such that a total of 10 million rays are launched per model [S1].
4. **Initial Sampling:** For each ray, compute the homothetic distance to segment primitives to identify the initial set of primitives whose supports overlap the interval defined by the argument of the minimum of this distance [S1].
5. **Field Evaluation:** Compute the field value $f(\mathbf{x})$ and its gradient $\nabla f(\mathbf{x})$ simultaneously at the current ray position for directional derivative evaluation [S1]. This combined computation costs less than twice the evaluation cost of a single field value [S1]. Fetch segment parameters only once from memory since both values are computed at once [S1].
6. **Quadratic Interpolation & Marching:** Use the field value and gradient to perform quadratic polynomial interpolation along the ray direction to estimate the step size to the root [G]. Maintain a heap of active primitives whose supports overlap the current ray segment [S1]. Advance the ray and check for isosurface crossing [S1].
7. **Termination:** Stop when the isosurface is hit, the ray exits the bounding box, or a maximum step count is reached [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scale_invariant_integral_rendering(skeletons, isovalue=0.0, num_rays=10000000):
    # Step 1: Skeleton Generation & AABB
    global_aabb = compute_aabb(skeletons)
    
    # Step 2: Initialize A-buffer
    a_buffer = initialize_a_buffer(global_aabb.resolution)
    
    # Step 3: Ray Launching (6 directions)
    directions = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
    rays_per_dir = num_rays // len(directions)
    stats = {'avg_steps': 0.0, 'median_steps': 0.0, 'max_steps': 0, 'missed_rays': 0}
    total_steps = 0
    max_steps_seen = 0
    MAX_STEPS = 1000
    
    for direction in directions:
        origins = sample_origins_on_face(global_aabb, direction, rays_per_dir)
        
        for origin in origins:
            ray = Ray(origin, direction)
            steps = 0
            hit = False
            current_pos = origin
            
            # Step 4: Initial Sampling (Homothetic Distance)
            initial_prims = get_primitives_by_homothetic_distance(ray, skeletons)
            active_heap = Heap(initial_prims)
            
            while steps < MAX_STEPS:
                # Step 5: Field Evaluation
                field_val, gradient = compute_field_and_gradient(current_pos, active_heap)
                
                if abs(field_val - isovalue) < 1e-6:
                    hit = True
                    break
                
                # Step 6: Quadratic Interpolation & Advance
                step_size = compute_quadratic_step_size(field_val, gradient, direction)
                current_pos = tuple(a + b * step_size for a, b in zip(current_pos, direction))
                steps += 1
                
                update_heap(active_heap, current_pos, skeletons)
                
                if not global_aabb.contains(current_pos):
                    break
            
            # Step 7: Update A-buffer
            if hit:
                update_a_buffer(a_buffer, ray, current_pos)
            
            total_steps += steps
            if steps > max_steps_seen:
                max_steps_seen = steps
            if not hit and is_grazing_ray(ray, skeletons):
                stats['missed_rays'] += 1
                
    stats['avg_steps'] = total_steps / num_rays
    stats['max_steps'] = max_steps_seen
    return a_buffer, stats

def compute_aabb(primitives):
    min_pt = (float('inf'), float('inf'), float('inf'))
    max_pt = (float('-inf'), float('-inf'), float('-inf'))
    for p in primitives:
        for corner in p.sphere_cone_corners():
            min_pt = tuple(min(a, b) for a, b in zip(min_pt, corner))
            max_pt = tuple(max(a, b) for a, b in zip(max_pt, corner))
    return AABB(min_pt, max_pt)

def initialize_a_buffer(resolution):
    return [[None] * resolution[0] for _ in range(resolution[1])]

def sample_origins_on_face(aabb, direction, count):
    return [aabb.random_point_on_face(direction) for _ in range(count)]

class Ray:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction

class Heap:
    def __init__(self, items):
        self.items = list(items)
    def push(self, item):
        self.items.append(item)
    def __len__(self):
        return len(self.items)

def compute_field_and_gradient(pos, heap):
    f = 0.0
    grad = (0.0, 0.0, 0.0)
    for prim in heap.items:
        val, g = prim.evaluate(pos)
        f += val
        grad = tuple(a + b for a, b in zip(grad, g))
    return f, grad

def compute_quadratic_step_size(field_val, gradient, direction):
    # Quadratic interpolation along ray direction r: f(t) = f0 + (grad.r)t + 0.5*(d2f/dt2)t^2
    d = sum(g * dr for g, dr in zip(gradient, direction))
    if abs(d) < 1e-8:
        return 1e-3
    d2 = 2.0 # Approximate second directional derivative [G]
    disc = d*d - 2*field_val*d2
    if disc < 0:
        return 1e-3
    t = (-d + (disc**0.5)) / d2
    return max(t, 1e-3)

def get_primitives_by_homothetic_distance(ray, skeletons):
    min_dist = float('inf')
    for prim in skeletons:
        dist = prim.homothetic_distance(ray)
        if dist < min_dist:
            min_dist = dist
    candidates = []
    for prim in skeletons:
        if prim.homothetic_distance(ray) <= min_dist * 1.1:
            candidates.append(prim)
    return candidates

def update_heap(heap, pos, skeletons):
    for prim in skeletons:
        if prim.overlaps(pos):
            heap.push(prim)

def update_a_buffer(a_buffer, ray, hit_pos):
    pass # Project hit_pos to pixel and store depth [G]

def is_grazing_ray(ray, skeletons):
    return False # Heuristic placeholder [G]
```

**Edge Cases and Pitfalls:**
- **Grazing Rays:** Less than $10^{-3}\%$ of rays miss an isosurface crossing; these are exclusively grazing rays caused by Hermite data configurations where the control polygons of the interpolant do not cross the isovalue 0 [S1].
- **Heap Size:** The heap storing segment primitives must be large enough to accommodate all primitives whose supports overlap the initial intervals defined by the argument of the minimum of homothetic distance; this limitation could be mitigated by adding an additional break condition in the loop based on the current heap size [S1].
- **Finely Tessellated Curves:** High tessellation increases the number of arguments for the homothetic distance minimum along the ray and increases the A-buffer cost due to overlaps between primitive supports [S1].

## Operating characteristics
- **Time Complexity:** The method reduces the maximal number of steps required along grazing rays compared to sphere-tracing, achieving up to 70% faster rendering times than previous work [S1].
- **Memory Complexity:** Requires an A-buffer for occlusion handling, which can become expensive for finely tessellated curves due to overlaps between primitive supports [S1]. The heap size is bounded by the number of primitives overlapping the initial ray interval [S1].
- **Performance:** Achieves interactive rendering times, allowing real-time exploration of kernel parameters [S1].
- **Strengths:** Significant reduction in steps for grazing rays; efficient GPU implementation; simultaneous field and gradient computation [S1].
- **Limitations:** Potential for missed crossings in grazing rays due to interpolation heuristic limitations; A-buffer cost for high tessellation; output invariance could be improved by combining the strategy with occluders generated from primitives considered in isolation [S1].

## Background
The SCALIS rendering method was introduced in the paper "Fast Ray Tracing of Scale‐Invariant Integral Surfaces" [S1]. It builds on the shared principles of [Procedural and Mathematical Surfaces](13400-procedural-and-mathematical-surfaces.md). The method was developed to address the inefficiencies of sphere-tracing when rendering complex, scale-invariant integral surfaces defined by skeletons with varying radii, utilizing a new initial sampling strategy based on homothetic distance and quadratic polynomial interpolation to improve performance on GPU architectures [S1].

## Sources
[S1] Fast Ray Tracing of Scale‐Invariant Integral Surfaces, https://doi.org/10.1111/cgf.14208, fetched 2026-10-26

# Bounding Shape Optimization
Also called: Bounding Shape Culling

## Overview
Bounding Shape Optimization reduces the computational cost of volumetric rendering by skipping density evaluations in empty space using pre-defined geometric boundaries [S1, unofficial]. It solves the problem of wasted samples in sparse or mostly empty density fields by restricting ray marching to regions where density is non-zero [S1, unofficial]. This method relies on analytical surface intersections to define the volume extent [S1, unofficial].

## How it works
**Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$ (normalized), bounding shape definition (e.g., sphere, box, cylinder), the volumetric density field, and a color sampling function [S1, unofficial][G].
**Outputs:** Accumulated color and opacity for the ray segment inside the bounding shape [S1, unofficial][G].

**Data Structures:**
The bounding shape is defined by geometric parameters appropriate to its type, such as center $\mathbf{c}$ and radius $r$ for a sphere [S1, unofficial][G]. The density field is accessed via a sampling function at arbitrary positions [G].

**Steps:**
1. **Define Boundaries:** Establish the geometric shape(s) that enclose the non-zero density regions [S1, unofficial]. The closer the shape is to the actual density onset, the fewer "useless" steps are performed [S1, unofficial].
2. **Ray-Shape Intersection:** Use a surface rendering technique to find the entry and exit points of the ray with the bounding shape [S1, unofficial]. For a sphere with center $\mathbf{c}$ and radius $r$, solve for $t$ in $|\mathbf{o} + t\mathbf{d} - \mathbf{c}|^2 = r^2$ [S1, unofficial]. Let $t_{entry}$ and $t_{exit}$ be the smallest positive roots [G]. If no intersection exists, the ray contributes nothing [S1, unofficial].
3. **Volumetric Rendering:** Perform classical volumetric rendering only for the segment $[t_{entry}, t_{exit}]$ [S1, unofficial]. Initialize accumulated color $C = \mathbf{0}$ and opacity $\alpha = 0$ [G]. Iterate from $t_{entry}$ to $t_{exit}$ with an adaptive step size $\Delta t$ [S1, unofficial]. Evaluate density at the sample position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [G]. Update accumulation using standard volume integration logic [G].
4. **Step Size Adaptation:** The implementation in [S1, unofficial] uses increasingly larger steps as the ray progresses through the medium, based on the hypothesis that imprecisions have less impact further along the path [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def length(v):
    return math.sqrt(dot(v, v))

def render_with_bounding_shape(ray_origin, ray_direction, sphere_center, sphere_radius, density_func, color_func, base_step):
    # Normalize ray direction to ensure correct t values
    d = ray_direction / length(ray_direction)
    
    # 1. Ray-Sphere Intersection
    oc = [ray_origin[i] - sphere_center[i] for i in range(3)]
    a = dot(d, d)  # Equals 1.0 after normalization
    b = 2.0 * dot(oc, d)
    c = dot(oc, oc) - sphere_radius * sphere_radius
    discriminant = b * b - 4 * a * c

    if discriminant < 0:
        return [0.0, 0.0, 0.0], 0.0  # No intersection

    sqrt_disc = math.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2.0 * a)
    t2 = (-b + sqrt_disc) / (2.0 * a)

    # Ensure we march forward and handle tangent rays
    t_start = max(0.0, t1)
    t_end = t2

    if t_start >= t_end:
        return [0.0, 0.0, 0.0], 0.0

    # 2. Volumetric Rendering inside bounds
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    t = t_start
    
    while t < t_end:
        # Adaptive step size: increases with distance as per [S1, unofficial]
        step = base_step * (1.0 + t)
        # Clamp step to prevent overshooting the exit boundary
        step = min(step, t_end - t)
        
        pos = [ray_origin[i] + t * d[i] for i in range(3)]
        density = density_func(pos)
        
        # Standard volume integration step [G]
        alpha_step = 1.0 - math.exp(-density * step)
        sample_color = color_func(pos)
        
        # Pre-multiplied alpha compositing [G]
        accumulated_color = [accumulated_color[i] + (1.0 - accumulated_opacity) * sample_color[i] * alpha_step for i in range(3)]
        accumulated_opacity += (1.0 - accumulated_opacity) * alpha_step
        
        if accumulated_opacity >= 1.0:
            break
            
        t += step
        
    return accumulated_color, accumulated_opacity
```

**Parameters:**
*   **Bounding Shape Choice:** Sphere Marching is selected for the implementation described in [S1, unofficial].
*   **Container Definition Fineness:** Finer container definitions improve volume render efficiency by reducing the volume of empty space marched [S2, unofficial].
*   **Base Step Size:** Not given in the sources. Typical values range from $0.01$ to $0.1$ depending on scene scale [G].

**Edge Cases:**
*   **Ray misses shape:** Handled by discriminant check [S1, unofficial].
*   **Tangent ray:** Discriminant is $0$; $t_{entry} = t_{exit}$; no volume is marched [G].
*   **Precision:** Floating point errors in intersection calculation may cause rays to start slightly inside or outside; clamping $t_{start}$ to $0.0$ is recommended [G].
*   **Non-unit direction:** Ray direction must be normalized before intersection tests to ensure correct $t$ values [G].

## Subtopics

### [Convex Polyhedron Bounding](8027-convex-polyhedron-bounding.md)
Convex Polyhedron Bounding constructs a convex polyhedron around an object to enable space-leaping. It serves as an alternative to bounding boxes for volumes containing only a few objects, building on the general concept of [Bounding Shape Optimization](7750-bounding-shape-optimization.md). It is chosen when the object's geometry is well-approximated by a convex hull and the overhead of polyhedron intersection is justified by tighter culling than a box.

### Container-based Ray Marching
Container-based Ray Marching uses closed geometry as a bounding container to ray march only where there actually is density, improving efficiency [S2, unofficial]. It is a technique to optimize volume rendering by restricting ray marching to regions where density exists, using closed geometry as a bounding container [S2, unofficial]. Finer container definitions improve volume render efficiency compared to coarse or non-existent containers [S2, unofficial]. It is chosen when the volume has a distinct, closed boundary that can be efficiently represented by a container mesh [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N_{inside})$ where $N_{inside}$ is the number of samples inside the bounding shape. The intersection test is $O(1)$ [G].
*   **Memory Complexity:** $O(1)$ for the bounding shape parameters [G].
*   **Performance:** Significant speedup for sparse or mostly empty density fields [S1, unofficial]. The method reduces the number of "useless" steps by tightening the bounding shape to the density onset [S1, unofficial].
*   **Strengths:** Simple to implement; effective for isolated objects or sparse fields; no complex data structures required [S1, unofficial].
*   **Limitations:** Ineffective for dense, fully occupied volumes where the bounding shape encloses mostly density; requires analytical intersection functions for each shape type [S1, unofficial].
*   **When to use:** Sparse volumetric data, procedural noise fields with empty regions, isolated objects [S1, unofficial].
*   **When not to use:** Dense, fully occupied volumes; complex, non-convex shapes that require many bounding primitives [G].

## Background
The method was developed to optimize volumetric rendering for scenes with mostly empty density fields, such as procedural noise fields [S1, unofficial]. It leverages the hypothesis that skipping steps in empty space yields greater performance [S1, unofficial]. It is also discussed in the context of production volume rendering using containers [S2, unofficial].

## Sources
[S1] Sculpting procedural noise: real-time rendering of interstellar dust clouds and solar flares, https://openalex.org/W4293584834, fetched 2026-10-26 (unofficial)
[S2] PDF Production Volume Rendering - Clemson University, https://jtessen.people.clemson.edu/reports/papers_files/ProdVolRender.pdf, fetched 2026-10-27 (unofficial)

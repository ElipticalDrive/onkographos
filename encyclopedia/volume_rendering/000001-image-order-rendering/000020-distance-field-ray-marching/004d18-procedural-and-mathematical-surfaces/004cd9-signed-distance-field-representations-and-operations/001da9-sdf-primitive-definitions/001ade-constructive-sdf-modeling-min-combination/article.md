# Constructive SDF Modeling (Min Combination)

Also called: Min Combination, Min SDF, SDF Union, Union of SDFs, SDF Union via Min, SDF Min Operation

## Overview
Constructive SDF Modeling via Min Combination is a method for representing the geometric union of multiple signed distance field (SDF) primitives by computing the minimum distance from a query point to any of the constituent shapes [S1, unofficial][S2, unofficial][S3, unofficial][S5, unofficial][S8, unofficial][S9, unofficial][S10, unofficial]. It solves the problem of rendering complex scenes composed of many objects without requiring triangle meshes, by providing a single scalar field that serves as a conservative lower bound on the distance to the nearest surface [S9, unofficial][S10, unofficial]. What sets it apart from [Smooth SDF Composition](2685-smooth-sdf-composition.md) is that it produces sharp, non-smooth boundaries (discontinuous derivatives) at the intersection of objects, whereas smooth composition blends them [S10, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $\mathbf{p}$ in 3D space, and a collection of $N$ SDF primitives $\{P_0, P_1, \dots, P_{N-1}\}$ [S9, unofficial]. Each primitive $P_i$ provides a function $d_i(\mathbf{p})$ returning the signed distance to that specific shape [S1, unofficial].
*   **Output:** A single scalar value $D_{scene}(\mathbf{p})$ representing the signed distance to the closest surface in the combined scene [S1, unofficial].

**Data Structures:**
The scene is typically represented as a collection of primitive objects [S4, unofficial]. A common layout (as seen in C++ implementations) stores primitives in separate vectors for type-specific access [S4, unofficial].
*   `World` structure:
    *   `world_spheres`: `std::vector<Sphere*>`
    *   `world_boxes`: `std::vector<Box*>`
    *   `world_mandelbulbs`: `std::vector<MandelBulb*>`
    *   `world_toruses`: `std::vector<Torus*>`
    *   Alternatively, a unified list of SDF functions or a PyTorch `nn.ModuleList` of SDF modules [S5, unofficial].

**Formulas:**
The core operation is the minimum of individual distances [S2, unofficial][S3, unofficial][S4, unofficial][S5, unofficial][S8, unofficial][S9, unofficial][S10, unofficial]:
$$ D_{union}(\mathbf{p}) = \min_{i=0}^{N-1} (d_i(\mathbf{p})) $$
For two shapes $A$ and $B$:
$$ D_{union}(\mathbf{p}) = \min(d_A(\mathbf{p}), d_B(\mathbf{p})) $$
This is distinct from intersection ($\max$) and complement ($-$) [S2, unofficial].

**Parameters:**
*   $N$: The number of primitives in the scene.
*   Primitive-specific parameters (e.g., sphere radius $r$, center $\mathbf{c}$; box half-sizes $\mathbf{b}$; torus radii $t_x, t_y$) are defined within each primitive's SDF function [S1, unofficial][S6, unofficial].

**Numbered Steps:**
1.  Initialize a variable `min_dist` to positive infinity (or a sufficiently large value) [S4, unofficial].
2.  Iterate through each primitive $i$ in the scene:
    a. Evaluate the signed distance $d_i$ for the current primitive at point $\mathbf{p}$ [S1, unofficial].
    b. If $d_i < \text{min\_dist}$, update $\text{min\_dist} = d_i$ [S4, unofficial].
3.  Return `min_dist` [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def scene_sdf_union(p, primitives):
    """
    Computes the union of multiple SDF primitives using the min combination.
    
    Args:
        p (tuple or list): The query point (x, y, z).
        primitives (list of callables): A list of functions, each taking p and returning a float distance.
        
    Returns:
        float: The minimum distance to any primitive.
    """
    # Initialize with infinity to ensure any valid distance replaces it
    min_dist = float('inf')
    
    for primitive in primitives:
        # Evaluate the distance for the current primitive
        dist = primitive(p)
        
        # Keep the smallest distance found so far
        if dist < min_dist:
            min_dist = dist
            
    return min_dist

# Example primitive definitions for context
def sd_sphere(p, center, radius):
    return math.sqrt((p[0]-center[0])**2 + (p[1]-center[1])**2 + (p[2]-center[2])**2) - radius

def sd_plane(p, height):
    return p[1] - height
```

**Edge Cases and Pitfalls:**
*   **Initialization:** Initializing `min_dist` to a hardcoded finite value (e.g., 999) is a common pitfall; if all objects are farther than this value, the function returns an incorrect distance. It must be initialized to infinity or the distance of the first object [S4, unofficial].
*   **Derivative Discontinuity:** The standard `min` operator results in non-smooth unions with discontinuous derivatives (slopes) at the intersection of objects [S10, unofficial].
*   **Overshooting:** The method relies on the SDF being a conservative lower bound. If the primitive SDFs underestimate the distance, the ray marcher may skip over surfaces [S2, unofficial][S9, unofficial].

## Subtopics

### [CSG Difference](1238-csg-difference.md)
The CSG Difference operation subtracts one implicit shape from another, resulting in a volume that is solid where the second function is solid, except where the first function is solid. It serves as the fundamental boolean subtraction operator for Signed Distance Fields (SDFs). Unlike [Object Combination Operators](1801-object-combination-operators.md) which may offer union or intersection, or [Smooth SDF Composition](2685-smooth-sdf-composition.md) which provides continuous blending, the standard CSG Difference produces a sharp boundary defined by the maximum of the negated first distance and the second distance.

### [Object Combination Operators](1801-object-combination-operators.md)
Object Combination Operators are constructive SDF modeling primitives that combine two scalar distance fields $a$ and $b$ to produce rounded edges, chamfers, stairs, or other geometric features, rather than the sharp boolean edges produced by standard min/max operators. They solve the problem of creating smooth transitions between shapes while aiming to preserve Lipschitz continuity better than popular 'smooth minimum' approximations. Unlike [Constructive SDF Modeling (Min Combination)](871-constructive-sdf-modeling-min-combination.md) which uses the nearest surface for safe stepping, these operators modify the distance value itself to alter the geometry's topology and smoothness.

### [Smooth SDF Composition](2685-smooth-sdf-composition.md)
Smooth SDF Composition blends multiple primitive Signed Distance Functions (SDFs) into a single continuous field using a smooth minimum operator, avoiding the sharp creases produced by standard constructive SDF modeling. Unlike the nearest-surface control of [Constructive SDF Modeling (Min Combination)](871-constructive-sdf-modeling-min-combination.md), this method creates a transitional volume between objects, enabling organic merging effects in ray marching.

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of primitives in the scene, as each primitive's SDF must be evaluated at least once per query point [S4, unofficial][S9, unofficial][S10, unofficial].
*   **Memory Complexity:** $O(N)$ to store the primitive definitions and their parameters [S4, unofficial][S5, unofficial].
*   **Measured Performance:** Performance scales linearly with the number of objects [S4, unofficial][S9, unofficial][S10, unofficial]. In GPU implementations, this is often parallelized across threads or vectorized using tensor operations (e.g., `torch.stack` and `.min`) [S5, unofficial].
*   **Strengths:** Simple to implement; provides a guaranteed safe step size for sphere tracing (ray marching) because the minimum distance is a lower bound on the true distance to the scene [S2, unofficial][S9, unofficial]; no need for complex mesh data structures.
*   **Limitations:** Sharp artifacts at intersections due to discontinuous derivatives [S10, unofficial].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The method is based on the approach described by Iñigo Quilez in his "Distance Functions" tutorials, which established the foundation for ray marching with SDFs [S9, unofficial]. It is a fundamental technique in procedural geometry and real-time ray marching, allowing artists and developers to create complex scenes using simple mathematical functions [S10, unofficial]. The concept of using the minimum of distance fields for union operations is a standard result in constructive solid geometry (CSG) applied to implicit surfaces [S2, unofficial][S3, unofficial][S8, unofficial].

## Sources
[S1] Delyc/rayMarched-volumetric-rendering, https://github.com/Delyc/rayMarched-volumetric-rendering, fetched 2026-10-26 (unofficial)
[S2] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S3] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S4] kuvsamja/lidar-sphere-tracing, https://github.com/kuvsamja/lidar-sphere-tracing, fetched 2026-10-26 (unofficial)
[S5] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
[S6] MohammadHossinzehi/sdf-raymarcher, https://github.com/MohammadHossinzehi/sdf-raymarcher, fetched 2026-10-26 (unofficial)
[S7] EmmetOT/IsoMesh, https://github.com/EmmetOT/IsoMesh, fetched 2026-10-26 (unofficial)
[S8] https://github.com/swiftcoder/isosurface, https://github.com/swiftcoder/isosurface, fetched 2026-10-26 (unofficial)
[S9] Ray Marching: Signed Distance Fields, Sphere Tracing, and SDF Shading, https://tutorials.tektite.studio/ray-marching/, fetched 2026-10-27 (unofficial)
[S10] Painting with Math: A Gentle Study of Raymarching, https://blog.maximeheckel.com/posts/painting-with-math-a-gentle-study-of-raymarching/, fetched 2026-10-27 (unofficial)

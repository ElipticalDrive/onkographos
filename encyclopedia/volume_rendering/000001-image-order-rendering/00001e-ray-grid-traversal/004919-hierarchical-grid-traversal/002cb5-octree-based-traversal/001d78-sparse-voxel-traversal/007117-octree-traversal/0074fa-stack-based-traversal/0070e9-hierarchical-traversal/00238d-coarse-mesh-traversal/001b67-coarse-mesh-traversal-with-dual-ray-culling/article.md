# Coarse Mesh Traversal with Dual-Ray Culling

Also called: Front/back face culling traversal, Two-ray coarse mesh traversal

## Overview
This method determines the entry and exit distances of a ray through a non-convex coarse tetrahedral mesh by tracing two rays—one with front-face culling and one with back-face culling—against the mesh geometry [S1, unofficial]. It solves the problem of accurately identifying the current coarse element and the transition point to the next element in complex geometries with holes or non-convex boundaries, which single-ray traversal cannot handle robustly [S1, unofficial]. Unlike standard hierarchical traversal that assumes convexity or simple entry/exit, this approach explicitly distinguishes between entering, exiting, and traversing internal elements using the dual-ray intersection results [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$, and a coarse tetrahedral mesh indexed by a spatial acceleration structure [S1, unofficial].
- **Output:** A tuple $(\text{coarseID}, t_{back}, t_{next})$, where $\text{coarseID}$ is the identifier of the current coarse tetrahedron, $t_{back}$ is the exit distance of the current element, and $t_{next}$ is the entry distance for the subsequent coarse element [S1, unofficial]. If the ray is outside the mesh, it returns $(-1, 0, 0)$ [S1, unofficial].

**Data Structures:**
- **Ray Record:** Contains the hit distance $t$, the hit point coordinates, and the `coarseTetID` of the intersected coarse mesh face [S1, unofficial].
- **Coarse Mesh:** A collection of tetrahedral elements that cluster fine-level primitives, where each element stores its geometric bounds and optional macrocell statistics [S1, unofficial].

**Algorithm Steps:**
1. **Front-Face Trace:** Trace the ray against the coarse mesh faces with front-face culling enabled [S1, unofficial].
    - If the ray misses, return $(-1, 0, 0)$, indicating the ray is outside the coarse mesh [S1, unofficial].
    - If it hits, store the hit distance as $t_{back}$ and the tetrahedron ID as $\text{coarseID}$ [S1, unofficial].
2. **Back-Face Trace:** Trace the same ray against the coarse mesh faces with back-face culling enabled [S1, unofficial].
    - Let the result be `rayRecord_back` [S1, unofficial].
3. **Determine Transition Distance ($t_{next}$):**
    - If `rayRecord_back` misses: The ray is inside the last element of the mesh and will exit the volume [S1, unofficial]. Set $t_{next} = \text{nextafterf}(t_{back}, \infty)$ [S1, unofficial].
    - If `rayRecord_back` hits:
        - If `rayRecord_back.coarseTetID` equals $\text{coarseID}$: The ray is inside a single element (Case 2 in source) [S1, unofficial]. Set $t_{next} = \text{nextafterf}(t_{back}, \infty)$ and update the ray's $t$ for the next iteration to $\text{nextafterf}(t_{front}, \infty)$, where $t_{front}$ is the hit distance of the back-face ray [S1, unofficial].
        - If `rayRecord_back.coarseTetID` differs from $\text{coarseID}$: The ray has exited the current element and entered a new one (Case 1 in source) [S1, unofficial]. Set $t_{next} = \text{nextafterf}(t_{front}, \infty)$ [S1, unofficial].
4. **Return:** Return $(\text{coarseID}, t_{back}, t_{next})$ [S1, unofficial].

**Formulas:**
- $t_{next} = \text{nextafterf}(t, \infty)$: Advances the traversal distance to the next representable floating-point number to prevent re-intersection artifacts [S1, unofficial].
- $t_{front} = \text{rayRecord\_back}.t$: The hit distance from the back-face culling trace [S1, unofficial].
- $t_{back} = \text{rayRecord\_front}.t$: The hit distance from the front-face culling trace [S1, unofficial].

**Parameters:**
- `nextafterf(t, direction)`: A function that returns the next representable floating-point number after `t` in the direction of `direction` (e.g., `INFINITY` or `-INFINITY`) [S1, unofficial]. This is critical for preventing re-intersection artifacts [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision Artifacts:** When exiting a face, using the exact hit distance $t$ in the next iteration can cause the ray to re-intersect the same geometry due to floating-point inaccuracies [S1, unofficial]. The `nextafterf` function must be used to perturb $t$ slightly [S1, unofficial].
- **Non-Convexity:** Standard single-ray traversal fails for non-convex shapes or meshes with holes because a single entry/exit pair is insufficient [S1, unofficial]. The dual-ray approach handles these cases by explicitly checking both face orientations [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def nextafterf(t, direction):
    """Returns the next representable floating-point number after t towards direction."""
    return math.nextafter(t, direction)

def trace_ray(ray, cull_mode):
    """Traces ray against the coarse tetrahedral mesh faces.
    Returns a record with .t (hit distance), .missed (bool), .coarse_tet_id (int).
    cull_mode is 'FRONT' or 'BACK' to enable/disable face culling [G]."""
    # Standard BVH traversal routine for the coarse mesh faces [G].
    # Returns closest hit or miss flag.
    pass

def traverse_coarse_mesh(ray):
    # Step 1: Trace with front-face culling
    ray_record = trace_ray(ray, cull_mode='FRONT')
    if ray_record.missed:
        return -1, 0, 0

    t_back = ray_record.t
    coarse_id = ray_record.coarse_tet_id

    # Step 2: Trace with back-face culling
    ray_record = trace_ray(ray, cull_mode='BACK')
    t_front = ray_record.t

    t_next_face = 0.0
    if not ray_record.missed:
        if coarse_id == ray_record.coarse_tet_id:
            # Ray is inside the same element
            ray.t = nextafterf(t_front, float('inf'))
            t_next_face = nextafterf(t_back, float('inf'))
        else:
            # Ray entered a new element
            t_next_face = nextafterf(t_front, float('inf'))
    else:
        # Ray is inside the last element, exiting the volume
        t_next_face = nextafterf(t_back, float('inf'))

    return coarse_id, t_back, t_next_face
```

## Subtopics

### [Back-Face Culling for Ray Casting](1236-back-face-culling-for-ray-casting.md)
An optimization that renders the back faces of the volume's bounding box to a texture to determine ray entry/exit points, avoiding analytical ray-cube intersection computations in the shader. It builds on the dual-ray principle by offloading geometry processing to the GPU rasterizer in a two-pass pipeline: the first pass captures back-face depth/position, and the second pass initializes the ray march, skipping empty space outside the volume.

### [Bunyk et al. Ray Casting](6729-bunyk-et-al-ray-casting.md)
A software-based technique for unstructured grids that handles non-convex geometries by projecting boundary faces into screen space to determine ray re-entry points. Unlike hierarchical spatial structures, it exploits the discrete nature of the image plane, making it simpler and more robust to floating-point errors, though it is memory-intensive and unsuitable for large grids.

### Coarse Mesh Macrocell Optimization
Treats coarse mesh elements as macrocells storing pre-computed minimum and maximum density values of their child elements [S1, unofficial]. Before processing a coarse element, the algorithm checks if the maximum macrocell density is zero; if so, it skips the element entirely [S1, unofficial]. Densities are post-classification values obtained by applying the transfer function to child scalars and are recalculated via a CUDA kernel when the transfer function changes [S1, unofficial]. This enables empty space skipping and tighter majorant estimation for Woodcock tracking, reducing sample rejection rates [S1, unofficial].

### View-dependent Early Tree Traversal Return
An optimization that early-returns from refinement tree traversal based on the normalized screen space area of the tetrahedron [S1, unofficial]. The normalized area is calculated by summing the areas of the four triangles formed by the tetrahedron's vertices [S1, unofficial]. A user-defined threshold controls the refinement criteria; this threshold can be converted to true screen space area by multiplying by the total screen space [S1, unofficial].

## Operating characteristics
- **Time Complexity:** The traversal requires two BVH traces per coarse element step [S1, unofficial].
- **Memory Complexity:** Requires storing the BVH for the coarse mesh and, if macrocells are used, the min/max density values for each coarse element [S1, unofficial].
- **Measured Performance:** The method enables interactive frame rates on tested datasets when macrocell densities are recalculated via a CUDA kernel alongside rendering [S1, unofficial].
- **Scaling:** Performance improves with tighter majorant estimation from macrocells, which reduces sample rejection rates in Woodcock tracking [S1, unofficial].
- **Strengths:** Robustly handles non-convex geometries and holes without analytical intersection logic in the shader [S1, unofficial]. Integrates well with macrocell optimizations for empty space skipping [S1, unofficial].
- **Limitations:** The dual-ray trace increases overhead per coarse element [S1, unofficial]. Precision handling requires careful use of `nextafterf` [S1, unofficial].
- **When to Use:** Ideal for non-convex volumes or meshes with complex topology where single-ray entry/exit detection fails [S1, unofficial].

## Background
The method originates from research on direct volume rendering of tree-based tetrahedral adaptive mesh refinement (AMR) data [S1, unofficial]. It was developed to address the challenges of rendering non-convex coarse meshes where traditional hierarchical traversal methods fail due to ambiguous entry/exit points [S1, unofficial]. The approach leverages GPU ray tracing capabilities to simplify the geometric logic for complex boundaries [S1, unofficial].

## Sources
[S1] Direct volume rendering of tree-based tetrahedral adaptive mesh refinement data, https://repository.bilkent.edu.tr/items/fcbc592a-2646-49af-8b84-67308b6fd3e9, fetched 2026-10-27 (unofficial)

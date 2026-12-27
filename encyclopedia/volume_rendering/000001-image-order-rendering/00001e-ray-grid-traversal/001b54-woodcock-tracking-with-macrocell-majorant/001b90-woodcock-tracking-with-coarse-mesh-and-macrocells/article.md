# Woodcock Tracking with Coarse Mesh and Macrocells

Also called: Null-collision Woodcock with macrocell majorant, Woodcock ray casting on AMR

## Overview
This method performs volume rendering using Woodcock tracking (null-collision) within coarse mesh elements, utilizing macrocell densities to determine the majorant extinction value [S1, unofficial]. It builds on [Woodcock Tracking with Macrocell Majorant](986-woodcock-tracking-with-macrocell-majorant.md) by integrating the traversal of a coarse mesh structure to manage the underlying adaptive mesh refinement (AMR) data [S1, unofficial]. Using macrocell majorant values provides a tighter majorant than using only transfer function opacity, reducing null collisions and improving performance [S1, unofficial].

## How it works
**Inputs:** Ray origin, ray direction, current ray parameter $t$, maximum ray length $t_{\text{max}}$, coarse mesh structure, macrocell density values, transfer function parameters, and scalar field data [S1, unofficial].
**Outputs:** Final pixel color [S1, unofficial].

**Data Structures:**
*   **Coarse Mesh:** A hierarchy of coarse tetrahedra [S1, unofficial]. Each coarse element has an associated `macrocellMajorant` value [S1, unofficial].
*   **Macrocell Values:** An array or map where `macrocellValues[coarseID]` stores the maximum macrocell density for that coarse element [S1, unofficial].
*   **Transfer Function:** Provides a constant opacity scaling factor `tf.opacity` for the element, a color lookup `tf.getColor(scalar)`, and a range check `tf.inRange(scalar)` [S1, unofficial].
*   **Refinement Tree:** Used to locate the specific fine tetrahedron within a coarse element [S1, unofficial].

**Algorithm Steps:**

1.  **Coarse Element Traversal:**
    Call `TraverseCoarseMesh(ray)` to determine the current coarse element ID (`coarseID`), the back face distance (`tBack`), and the next face distance (`tNextFace`) [S1, unofficial].
    *   If `coarseID` is -1, the ray has exited the volume. Return the background color [S1, unofficial].

2.  **Majorant Calculation:**
    Retrieve the macrocell majorant: `macrocellMajorant = macrocellValues[coarseID]` [S1, unofficial].
    Call `WoodcockElem` with this majorant [S1, unofficial].
    *   Inside `WoodcockElem`, calculate the effective majorant:
        $$ \sigma_{\text{max}} = \text{tf.opacity} \times \text{macrocellMajorant} $$
    *   If $\sigma_{\text{max}} \le 0$, return `false` (no emission/absorption possible) [S1, unofficial].

3.  **Free Path Sampling:**
    Sample a free path length using the majorant $\sigma_{\text{max}}$:
    $$ t_{\text{step}} = -\frac{\log(1 - \text{rand}())}{\sigma_{\text{max}}} $$
    Update the ray position:
    $$ t_{\text{ray}} = t_{\text{ray}} + t_{\text{step}} $$
    *   If $t_{\text{ray}} \ge t_{\text{exit\_coarse}}$, return `false` [S1, unofficial].

4.  **Tetrahedron Location:**
    Calculate the sample point:
    $$ P = \text{ray.org} + t_{\text{ray}} \times \text{ray.dir} $$
    If the sample point is outside the current tetrahedron (checked against `tExit`), traverse the refinement tree to find the specific fine tetrahedron (`sampleTetID`) and its vertices (`tetVertices`) [S1, unofficial].
    *   Update `tExit` to the absolute $t$ coordinate of the exit face, computed via ray-tetrahedron intersection [S1, unofficial].

5.  **Scalar Sampling and Acceptance:**
    Sample the scalar value at $P$ using `sampleTetID` and `tetVertices` [S1, unofficial].
    *   If the scalar is not in the transfer function range, continue the loop (null collision) [S1, unofficial].
    *   Get the color: `color = tf.getColor(scalar)` [S1, unofficial].
    *   Perform the null-collision acceptance test:
        $$ \text{color.opacity} \times \text{tf.opacity} \ge \text{rand}() \times \sigma_{\text{max}} $$
    *   If accepted, return `color` [S1, unofficial].
    *   Otherwise, treat as a null collision and continue the loop [S1, unofficial].

6.  **Boundary Handling:**
    When stepping over to the next coarse element, if the previous volume was less dense, the free path might overstep the boundary [S1, unofficial]. To fix this, set `ray.t` to just after the next coarse element's minimum $t$ value in front of the ray, effectively taking a step back to the beginning of the next coarse element [S1, unofficial]. This step is not needed if macrocell majorant values are not used [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def woodcock_coarse(ray, macrocell_values, tf, t_max_global):
    """Main loop for Woodcock tracking on coarse mesh."""
    while True:
        coarse_id, t_back, t_next_face = traverse_coarse_mesh(ray)
        if coarse_id == -1:
            return (0.0, 0.0, 0.0, 0.0)
        macrocell_majorant = macrocell_values[coarse_id]
        color = woodcock_elem(ray, t_back, coarse_id, macrocell_majorant, tf, t_max_global)
        if color is not None:
            return color
        ray.t = t_next_face

def woodcock_elem(ray, t_exit_coarse, coarse_tet_id, macrocell_majorant, tf, t_max_global):
    """Woodcock tracking inside a single coarse element."""
    sigma_max = tf.opacity * macrocell_majorant
    if sigma_max <= 0:
        return None
    t_exit = ray.t - 1e-9  # nextafterf(ray.t, -INFINITY)
    sample_tet_id = 0
    tet_vertices = []
    while True:
        ray.t = ray.t - math.log(1.0 - random.random()) / sigma_max
        if ray.t >= t_exit_coarse:
            return None
        sample_point = ray.org + ray.t * ray.dir
        if ray.t > t_exit:
            sample_tet_id, tet_vertices = traverse_refinement_tree(sample_point, coarse_tet_id)
            t_exit = intersect_faces(ray.t, sample_point, ray.dir, tet_vertices)
        scalar = sample_data(sample_point, sample_tet_id, tet_vertices)
        if not tf.in_range(scalar):
            continue
        color = tf.get_color(scalar)
        if color.opacity * tf.opacity >= random.random() * sigma_max:
            return color

def traverse_coarse_mesh(ray):
    """Standard ray-tetrahedron intersection for coarse mesh elements [G]."""
    t_min, t_max_hit = ray_tet_intersect(ray.org, ray.dir, coarse_mesh_tet)
    if t_min is None:
        return -1, 0, 0
    return coarse_id, t_max_hit, t_min

def traverse_refinement_tree(point, coarse_tet_id):
    """Standard AMR tree traversal to find leaf tetrahedron [G]."""
    return leaf_tet_id, leaf_vertices

def intersect_faces(t_current, point, direction, vertices):
    """Ray-tetrahedron exit intersection returning absolute t [G]."""
    t_exit = ray_tet_exit_intersect(point, direction, vertices)
    return t_exit

def sample_data(point, tet_id, vertices):
    """Barycentric interpolation of scalar field [G]."""
    bary = compute_barycentric(point, vertices)
    return sum(bary[i] * scalars[tet_id][i] for i in range(4))

def ray_tet_intersect(origin, direction, vertices):
    """Returns (t_min, t_max) for ray-tet intersection [G]."""
    # Standard Möller-Trumbore / ray-tetrahedron intersection logic
    pass

def compute_barycentric(point, vertices):
    """Computes barycentric coordinates of point within tetrahedron [G]."""
    # Standard barycentric coordinate calculation
    pass

def ray_tet_exit_intersect(origin, direction, vertices):
    """Computes absolute t where ray exits tetrahedron [G]."""
    # Standard ray-tetrahedron exit intersection logic
    pass
```

## Operating characteristics
*   **Performance:** Using macrocell majorant values reduces null collisions compared to using only transfer function opacity, leading to better performance [S1, unofficial].
*   **Complexity:** The complexity depends on the coarse mesh traversal and the refinement tree depth. The method allows for interactive frame rates on tested datasets [S1, unofficial].
*   **Memory:** Requires storing coarse mesh structures, macrocell values, and the refinement tree. The transfer function and scalars reside in GPU memory [S1, unofficial].
*   **Limitations:** Only emission and absorption are implemented; secondary effects are not supported [S1, unofficial].

## Background
This method is part of a volume rendering system for tree-based tetrahedral adaptive mesh refinement (AMR) data [S1, unofficial]. It was implemented alongside a ray marching method [S1, unofficial]. The approach leverages the fact that transfer functions and scalars reside in GPU memory, allowing recalculation during rendering [S1, unofficial].

## Sources
[S1] Direct volume rendering of tree-based tetrahedral adaptive mesh refinement data, https://repository.bilkent.edu.tr/items/fcbc592a-2646-49af-8b84-67308b6fd3e9, fetched 2026-10-27 (unofficial)

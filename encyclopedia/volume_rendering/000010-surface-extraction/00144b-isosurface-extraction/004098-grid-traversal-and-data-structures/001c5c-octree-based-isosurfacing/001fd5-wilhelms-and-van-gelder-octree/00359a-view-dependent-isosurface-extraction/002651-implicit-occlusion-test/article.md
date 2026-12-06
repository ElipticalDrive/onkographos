# Implicit Occlusion Test

Also called: Implicit Occluders

## Overview
Implicit Occlusion Test is a visibility-culling technique for optimizing the computation and rendering of opaque isosurfaces that exploits the continuity of a scalar field $f(\mathbf{x})$ to determine conservative visibility bounds implicitly, without computing the isosurface $f^{-1}(w)$ [S3, unofficial]. It sets itself apart from sibling methods like [Interactive Iso-surface Rendering via Shear-Warp and Visibility Extraction](6633-interactive-iso-surface-rendering-via-shear-warp-and-visibil.md) by generating occluders from generic scalar field sign changes rather than from pre-computed surface geometry, allowing occluder generation to be cheaper and valid across multiple resolutions [S3, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A continuous scalar field $f(\mathbf{x})$ defined on a domain $D$, and an isovalue $w$.
*   **Output:** A set of implicit occluders (regions in screen space or domain space) that identify parts of the domain completely occluded by the isosurface, allowing those regions to be skipped during traversal or rendering.

**Data Structures**
The method relies on the classification of sub-regions of the domain $D$ based on the sign of the scalar field relative to the isovalue.
*   **Region A:** A subset of $D$ where $f(\mathbf{x}) > w$ for all $\mathbf{x} \in A$.
*   **Region B:** A subset of $D$ where $f(\mathbf{x}) < w$ for all $\mathbf{x} \in B$.
*   **Occluder $A^*$:** The central projection of region $A$ onto the boundary of region $B$ from the viewpoint.

**Parameters**
*   **Isovalue $w$:** The threshold value for the isosurface $f(\mathbf{x}) = w$. [S3, unofficial]

**Method Steps**
1.  **Normalize the Scalar Field:** If the isovalue $w$ is not zero, define an auxiliary function $f^*(\mathbf{x}) = f(\mathbf{x}) - w$. Use $f^*$ in place of $f$ for all subsequent steps, effectively assuming $w=0$ [S3, unofficial].
2.  **Identify Sign-Change Regions:** Identify two disjoint regions $A$ and $B$ within the domain $D$ such that:
    *   $f^*(\mathbf{x}) > 0$ for all $\mathbf{x} \in A$.
    *   $f^*(\mathbf{x}) < 0$ for all $\mathbf{x} \in B$.
    *   These regions are typically identified during a coarse-to-fine traversal of a multiresolution representation (e.g., an octree) where node bounds are tested against the scalar field values [S3, unofficial].
3.  **Verify Convexity Constraint:** Ensure the domain $D$ is convex (e.g., a rectilinear grid). This guarantees that any ray segment connecting a point in $A$ to a point in $B$ lies entirely within $D$ [S3, unofficial].
4.  **Compute Central Projection:** Given a specific viewpoint $\mathbf{v}$, compute the central projection $A^*$ of region $A$ onto the boundary of region $B$. This projection maps the 3D region $A$ to a 2D screen-space region (or a set of screen-space primitives) [S3, unofficial].
5.  **Define Occluder:** Use $A^*$ as an implicit occluder. Any ray segment connecting the viewpoint $\mathbf{v}$ to any point in $A^*$ must intersect the isosurface $f^{-1}(w)$ due to the continuity of $f^*$ and the sign change between $A$ and $B$. Consequently, the region $R$ behind $A^*$ (from the viewpoint's perspective) is completely occluded [S3, unofficial].
6.  **Cull Occluded Regions:** Mark region $R$ as occluded. No further isosurface computation or rendering is required for any geometry within $R$ [S3, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_implicit_occluder(scalar_field, domain, viewpoint, isovalue):
    """
    Computes implicit occluders for an isosurface defined by scalar_field on domain.
    
    Args:
        scalar_field: Function f(x) returning scalar value at x.
        domain: Convex domain D (e.g., bounding box of grid).
        viewpoint: 3D vector representing the camera position.
        isovalue: Scalar threshold w.
        
    Returns:
        occluders: List of screen-space regions (or primitives) representing occluded areas.
    """
    # Step 1: Normalize scalar field
    def f_star(x):
        return scalar_field(x) - isovalue

    # Step 2: Identify regions A and B
    # In practice, this is done via traversal of a hierarchical structure (e.g., Octree).
    # For each node, we check if all values in the node are > 0 or < 0.
    # Here we assume a simplified function that returns candidate regions.
    regions_A = find_regions_where_f_gt_zero(f_star, domain)
    regions_B = find_regions_where_f_lt_zero(f_star, domain)
    
    occluders = []
    
    for region_A in regions_A:
        for region_B in regions_B:
            # Step 3: Verify convexity (assumed true for rectilinear grids)
            if not is_domain_convex(domain):
                raise ValueError("Domain must be convex for this method.")
            
            # Step 4: Compute central projection of A onto boundary of B
            # The projection is from the viewpoint.
            # A* is the projection of region_A onto the boundary of region_B.
            # In screen space, this often results in a polygon or set of pixels.
            occluder_region = central_projection(region_A, region_B, viewpoint)
            
            # Step 5: Add to occluders
            # Any ray from viewpoint through occluder_region intersects the isosurface.
            occluders.append(occluder_region)
            
    return occluders

def find_regions_where_f_gt_zero(f_star, domain):
    """
    Finds sub-regions of the domain where f_star(x) > 0 for all x in the sub-region.
    Implementation detail: This typically involves traversing an octree and checking
    min/max values of f_star in each node. If min > 0, the entire node is in A.
    """
    # Not given in the sources. Implementation depends on the specific data structure
    # (e.g., Octree) used to store the scalar field.
    pass

def find_regions_where_f_lt_zero(f_star, domain):
    """
    Finds sub-regions of the domain where f_star(x) < 0 for all x in the sub-region.
    Implementation detail: Similar to above, checking if max < 0.
    """
    # Not given in the sources.
    pass

def central_projection(region_A, region_B, viewpoint):
    """
    Computes the central projection of region_A onto the boundary of region_B
    from the viewpoint.
    
    Returns a screen-space representation of the occluder.
    """
    # Not given in the sources.
    # Conceptually, this involves casting rays from the viewpoint through the
    # vertices of region_A and determining where they intersect the boundary
    # of region_B, or projecting region_A directly onto the image plane if
    # region_B acts as a "backstop".
    pass
```

**Edge Cases and Pitfalls**
*   **Non-Convex Domains:** The method assumes the domain $D$ is convex (e.g., rectilinear grids) to ensure ray segments between $A$ and $B$ are contained in $D$. Non-convex domains complicate implementation and are not supported by the basic formulation [S3, unofficial].
*   **Conservative Estimate:** Implicit Occluders provide only a conservative estimate of occlusion. The occluder $A^*$ may be larger than the actual occluding surface, leading to over-culling (discarding visible geometry) if the regions $A$ and $B$ are not tightly bound to the isosurface [S3, unofficial].
*   **Resolution Independence:** While occluders generated from coarse levels are valid for finer resolutions, the conservatism may increase, potentially reducing the practical advantage in rendering stages if the estimate is too loose [S3, unofficial].

## Subtopics

### From-Point Approach
A specific implementation strategy that uses hardware occlusion queries to test visibility against the generated implicit occluders. This approach classifies octree nodes as fully above or below the isosurface query value and uses the first sign change along a ray to determine occlusion [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** The cost of generating occluders is lower than computing the isosurface itself, as it relies on scalar field sign checks rather than geometric intersection calculations [S3, unofficial].
*   **Memory Complexity:** Requires storage for the scalar field and the hierarchical structure (e.g., octree) used to identify regions $A$ and $B$. No additional geometry storage is needed for the occluders themselves, as they are derived implicitly [S3, unofficial].
*   **Measured Performance:** In the illustrated example, only 4.5% of the isosurface was rendered, demonstrating significant rendering savings [S1, unofficial][S2, unofficial][S4, unofficial].
*   **Strengths:**
    *   Does not require computing the isosurface to create occluders [S3, unofficial].
    *   Occluders are valid for multiple resolutions, enabling coarse-to-fine traversal strategies [S3, unofficial].
    *   Can be implemented using well-known hardware occlusion queries [S3, unofficial].
*   **Limitations:**
    *   Provides only a conservative estimate of occlusion, which may be too conservative to provide a practical advantage depending on the input data [S3, unofficial].
    *   Limited to convex domains [S3, unofficial].

## Background
Implicit Occluders were proposed by Sinésio Pesco, Peter Lindstrom, Valerio Pascucci, and Cláudio T. Silva from Lawrence Livermore National Laboratory and the Scientific Computing and Imaging Institute, University of Utah [S3, unofficial]. The technique was introduced to optimize the computation and rendering of opaque isosurfaces by exploiting the continuity of the scalar field [S3, unofficial]. It is cited in surveys of GPU-based volume rendering of unstructured grids and in theses on ray tracing implicit surfaces [S1, unofficial][S5, unofficial].

## Sources
[S1] A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S2] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S3] Implicit Occluders, https://digital.library.unt.edu/ark:/67531/metadc1411304/?q=marching cubes, fetched 2026-10-28 (unofficial)
[S4] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
[S5] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)

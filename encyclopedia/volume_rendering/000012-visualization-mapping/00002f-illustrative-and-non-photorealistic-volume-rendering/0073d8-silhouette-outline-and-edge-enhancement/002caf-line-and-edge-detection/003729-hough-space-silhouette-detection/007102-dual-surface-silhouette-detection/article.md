# Dual Surface Silhouette Detection
Also called: Duality Map Silhouette Detection
## Overview
Dual Surface Silhouette Detection is a geometric method for identifying object silhouettes by transforming surface geometry into a dual space, where silhouette detection is reduced to the intersection of the viewplane with the dual surface [S1]. Unlike Gauss maps, which are ideally suited for orthographic projections but require additional searching under perspective projections, dual surfaces provide a general approach applicable to both projection types [S1].
## How it works
**Inputs:** A 3D surface mesh and a camera configuration (viewpoint and viewplane) [S1].
**Outputs:** A set of 2D silhouette points on the viewplane [S1].

**Data Structures:**
- **Dual Surface:** The representation of the input surface in dual space, containing corresponding dual points or dual planes for primal points or edges [S1].
- **Viewpoint Dual Plane:** The representation of the camera's viewpoint in dual space [S1].

**Steps:**
1. **Transform to Dual Space:** Apply a duality map to the input surface geometry, transforming primal points/edges into a dual surface [S1].
2. **Intersect with Viewplane:** Compute the intersection of the viewplane with the dual surface to yield the silhouette points [S1].
3. **Visibility Testing (Optional):** Apply hierarchical visibility methods for acceleration [S1]. Testing for silhouette visibility is reduced to searching hierarchies on these planes, achieving performance logarithmic in the number of edges [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dual_surface_silhouette_detection(surface_primitives, viewplane):
    # Step 1: Transform surface into dual space using a duality map
    dual_surface = []
    for primitive in surface_primitives:
        # Apply projective duality transformation to map primal points/edges to dual space
        # Exact mathematical formulation of the duality map is not specified in the sources [G].
        dual_primitive = apply_duality_map(primitive)
        dual_surface.append(dual_primitive)
        
    # Step 2: Intersect the viewplane with the dual surface
    silhouette_points = []
    for dual_primitive in dual_surface:
        # Compute intersection between the camera's viewplane and the dual primitive
        # Standard plane-primitive intersection routine [G].
        intersection = intersect_plane_primitive(viewplane, dual_primitive)
        if intersection is not None:
            silhouette_points.append(intersection)
            
    return silhouette_points

def apply_duality_map(primitive):
    # Apply projective duality transformation to map primal points/edges to dual space
    # Exact mathematical formulation of the duality map is not specified in the sources [G].
    return primitive

def intersect_plane_primitive(viewplane, dual_primitive):
    # Compute geometric intersection between the viewplane and the dual primitive
    # Standard plane-primitive intersection routine [G].
    return viewplane
```

**Parameters:**
- **Duality Map:** The specific mathematical transformation mapping primal primitives to dual space [S1]. Not given in the sources.
- **Hierarchical Structure:** Octrees or BSP trees may be used for acceleration [S1].

**Edge Cases and Pitfalls:**
- **Perspective vs. Orthographic:** Gauss maps require additional searching for perspective projections, whereas dual surfaces handle both generally [S1].
- **Precision:** Intersection calculations in dual space may suffer from numerical precision issues with large coordinate ranges [G].

## Subtopics

### Edge/Point Dual Silhouette Extraction
A method by Pop et al. that derives silhouettes by intersecting point or edge duals with the viewpoint dual plane [S1]. It is a specific instantiation of the dual surface approach where the dual elements are discrete points or edges rather than continuous surfaces [S1].

## Operating characteristics
**Time Complexity:** When hierarchical visibility methods are used, silhouette visibility testing achieves performance logarithmic in the number of edges [S1].
**Memory Complexity:** Not given in the sources [S1].
**Strengths:** General applicability to both orthographic and perspective projections; efficient visibility testing via hierarchies [S1].
**Limitations:** Requires transformation to dual space [S1].

## Background
The method was introduced by Hertzmann and Zorin [HZ00] using the notion of a dual surface to detect silhouettes [S1]. A similar approach was employed by Pop et al. [PDB*01], deriving silhouettes by intersecting point (or edge) duals with the viewpoint dual plane [S1]. The technique belongs to the broader field of non-photorealistic rendering (NPR) and edge enhancement [S1].

## Sources
[S1] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26

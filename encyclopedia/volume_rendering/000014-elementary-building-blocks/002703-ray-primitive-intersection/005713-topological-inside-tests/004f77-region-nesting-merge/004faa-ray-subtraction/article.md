# Ray Subtraction

Also called: RaySubstraction

## Overview
Ray Subtraction is a boolean operation for volume rendering that removes material from a target ray (Ray A) using a source ray (Ray B), effectively computing $A \setminus B$ [S1]. It solves the problem of sculpting or occlusion removal by inverting the normals of the subtracting geometry and merging it into the target ray's sample list, allowing a subsequent region merge to eliminate the inner volume [S1]. It differs from [Ray Union](13990-ray-union.md) by inverting normals before merging, and from [Shape Removal with Occlusion Handling](15960-shape-removal-with-occlusion-handling.md) by operating on discrete sample lists rather than zeroing density modes during integration [S1, S2].

## How it works
**Inputs:**
*   `Ray A`: The target ray containing a list of samples `A.list` representing the material to be kept [S1].
*   `Ray B`: The subtracting ray containing a list of samples `B.list` representing the material to be removed [S1].
*   `Ray.direction`: The direction vector of the rays (assumed identical for both inputs in the context of the boolean operation) [S1].

**Outputs:**
*   `Ray A`: Modified such that `A.list` contains only the regions of the original A that are not inside B [S1].

**Data Structures:**
*   `Sample`: A structure containing at least:
    *   `z`: The position along the ray (scalar) [S1].
    *   `normal`: The surface normal at the intersection point (vector) [S1].
*   `Ray.list`: A dynamic array or list of `Sample` objects [S1].

**Steps:**
1.  Iterate through each sample `s` in `B.list` [S1].
2.  Invert the normal of `s`: $s.normal \leftarrow -s.normal$ [S1].
3.  Append `s` to `A.list` [S1].
4.  Sort `A.list` in ascending order by `z` value [S1].
5.  Call `MergeRegion(A)` to remove inner regions based on the nesting level logic defined in [Region Nesting Merge](13991-region-nesting-merge.md) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def RaySubtraction(Ray_A, Ray_B):
    # Step 1-3: Invert normals and merge samples
    for s in Ray_B.list:
        s.normal = -s.normal
        Ray_A.list.append(s)
    
    # Step 4: Sort by z-value
    Ray_A.list.sort(key=lambda sample: sample.z)
    
    # Step 5: Remove inner regions
    MergeRegion(Ray_A)

def MergeRegion(Ray_R):
    """
    Removes inner regions from Ray R based on normal direction.
    Builds on [Region Nesting Merge](13991-region-nesting-merge.md).
    """
    level = 0
    T = [] # Temporary list for kept samples
    
    for s in Ray_R.list:
        # Dot product of sample normal and ray direction
        dot_val = dot(s.normal, Ray_R.direction)
        
        if dot_val < 0:
            # Normal points against ray direction (exit face)
            level = level - 1
            if level == 0:
                T.append(s)
        else:
            # Normal points with ray direction (entry face)
            if level == 0:
                T.append(s)
            level = level + 1
            
    Ray_R.list = T
```

**Parameters:**
*   Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** Sorting stability and floating-point precision in `z` values may affect the order of samples at identical depths, potentially leading to incorrect nesting level calculations if normals are ambiguous [G].
*   **Boundaries:** The method assumes `Ray A` and `Ray B` are defined over the same ray direction; if directions differ, the boolean operation is undefined in this context [G].
*   **Degenerate Input:** If `B.list` is empty, `A` remains unchanged; if `A.list` is empty, the result is empty [G].

## Subtopics

### [Shape Removal with Occlusion Handling](15960-shape-removal-with-occlusion-handling.md)
Shape Removal with Occlusion Handling is a procedure for removing an object part that is in front of another visible object. It differs from basic Ray Subtraction by zeroing out the first mode of density along the ray instead of using simple interval subtraction. Choose it when occlusion removal is needed for visualization purposes without altering the underlying data structure [G]. [Shape Removal with Occlusion Handling](15960-shape-removal-with-occlusion-handling.md)

### Volume Carving
Volume Carving is a minor variant that removes occluding structures by skipping ray integration steps that intersect with a specified geometric shape (e.g., sphere, cone, cylinder) [S2]. It uses an Init shader to compute start and stopping coordinates, adjusting `currentDistance` to the intersection point if the ray intersects the shape [S2].

**Definition:**
A technique to remove occluding structures by skipping ray integration steps that intersect with a specified geometric shape [S2].

**Steps:**
1.  Use an Init shader to compute start and stopping coordinates of the carving shape [S2].
2.  If the ray intersects the shape, adjust the integration start position (`currentDistance`) to the intersection point [S2].

**Parameters:**
*   `interactionPoint1`: A user-defined 3D coordinate used to determine the center of the carving shape (e.g., sphere) [S2].
*   `currentDistance`: A built-in variable specifying the next integration position along the ray [S2].

**Pseudocode (Volume Carving Init Shader):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Determine if ray is intersecting the sphere
# rayStart: Ray origin
# rayDir: Ray direction (normalized)
# interactionPoint1: Center of the sphere
# sphereRadius: Radius of the carving sphere

centerDir = interactionPoint1 - rayStart
centerProjDist = dot(centerDir, rayDir)
centerProj = rayStart + rayDir * centerProjDist
distCenterProjCenter = length(centerProj - interactionPoint1)

# if we have an intersection, adjust ray integration start
if distCenterProjCenter < sphereRadius:
    dcpc2 = distCenterProjCenter * distCenterProjCenter
    sr2 = sphereRadius * sphereRadius
    intersectDistance = centerProjDist + sqrt(sr2 - dcpc2)
    if intersectDistance > 0.0:
        currentDistance = intersectDistance
```

## Operating characteristics
*   **Time Complexity:** Dominated by the sorting step, $O(N \log N)$ where $N$ is the total number of samples in `A.list` and `B.list` [G]. The merge step is $O(N)$ [G].
*   **Memory Complexity:** $O(N)$ to store the combined sample list [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Strengths:** Simple to implement; leverages existing union/merge logic; effective for sculpting applications [S1].
*   **Limitations:** Requires sorting; discrete sample-based approach may miss thin structures if sampling is sparse; not suitable for continuous density carving without modification [G].
*   **When to use:** When performing boolean sculpting of volume datasets where geometry is represented as discrete ray intersections [S1].
*   **When not to use:** When occlusion removal is needed for visualization purposes without altering the underlying data structure, or when continuous density modification is preferred [G].

## Background
The method was introduced as Algorithm 3 in the paper "Detail sculpting using cubical marching squares" [S1]. It is used in sculpting applications to remove materials from a target object, such as subtracting a sphere from a cube [S1]. A related but distinct technique, Volume Carving, was developed in the context of the PRISM framework for interactive GPU volume rendering shaders, allowing users to carve away occluding structures like blood flow from CTA scans [S2].

## Sources
[S1] Detail sculpting using cubical marching squares, https://doi.org/10.1145/1152399.1152402, fetched 2026-11-06
[S2] PRISM: An open source framework for the interactive design of GPU volume rendering shaders., https://doi.org/10.1371/journal.pone.0193636, fetched 2026-10-26

# SIMD Sphere/Frustum Culling

Also called: Sphere/Frustum Culling

## Overview
A culling technique to reject non-overlapping spheres by checking if the sphere center is contained within an enlarged bounding frustum, thereby avoiding unnecessary ray/sphere intersection tests caused by discretization artifacts or spheres smaller than the maximum radius $r_{max}$ [S1]. It sets itself apart from the SIMD shaft culling used in the original Coherent Grid Traversal (CGT) by being appropriate for spheres, which lack the planar edges required for shaft culling [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A bounding frustum $\mathcal{F}$ defined by four planes derived from the ray packet's corner rays, an enlarged frustum $\mathcal{F}'$ shifted outward by $r_{max}$, and a sphere defined by center $\mathbf{c}$ and radius $r$ [S1].
*   **Output:** A boolean indicating whether the sphere might intersect the ray packet (true) or can be culled (false) [S1].

**Data Structures:**
The frustum planes are represented as 4D vectors $(\mathbf{n}, d)$ where $\mathbf{n}$ is the normal and $d$ is the distance from the origin [G]. The enlarged frustum $\mathcal{F}'$ uses planes shifted outward by $r_{max}$ [S1].

**Steps:**
1.  **Enlarged Frustum Construction:** Construct the enlarged frustum $\mathcal{F}'$ by shifting the original frustum planes $\mathcal{F}$ outward by the maximum possible sphere radius $r_{max}$ [S1]. This shift accounts for discretization artifacts where a sphere might be assigned to a cell traversed by the frustum but not actually overlap the frustum volume [S1].
2.  **Center Containment Test:** For each sphere, determine if its center $\mathbf{c}$ is contained within the enlarged frustum $\mathcal{F}'$ [S1].
    *   For each of the four planes $i$ of $\mathcal{F}'$ with normal $\mathbf{n}_i$ and distance $d'_i$:
        *   Calculate the signed distance from the center to the plane: $dist_i = \mathbf{n}_i \cdot \mathbf{c} + d'_i$ [G].
        *   If $dist_i < 0$ for any plane, the center is outside $\mathcal{F}'$ [G].
3.  **Culling Decision:**
    *   If the center is **not** contained in $\mathcal{F}'$ (i.e., it lies outside at least one plane), the sphere is culled [S1]. None of the rays in the packet bounded by the original frustum can intersect the sphere [S1].
    *   If the center **is** contained in $\mathcal{F}'$, an intersection test is required [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def simd_sphere_frustum_cull(sphere_centers, frustum_planes_enlarged):
    """
    sphere_centers: Array of sphere centers (N, 3)
    frustum_planes_enlarged: List of 4 plane definitions (normal, distance) for the enlarged frustum
    
    Returns: Boolean array indicating which spheres pass the cull (True = keep, False = cull)
    """
    cull_mask = [True] * len(sphere_centers)
    
    for i in range(len(sphere_centers)):
        center = sphere_centers[i]
        inside = True
        for plane_normal, plane_dist in frustum_planes_enlarged:
            dist = plane_normal[0] * center[0] + plane_normal[1] * center[1] + plane_normal[2] * center[2] + plane_dist
            if dist < 0:
                inside = False
                break
        if not inside:
            cull_mask[i] = False
            
    return cull_mask
```

**Parameters:**
*   $r_{max}$: The maximum radius of any sphere in the dataset, used to compute the enlarged frustum [S1].

**Edge Cases and Pitfalls:**
*   **Small Spheres:** This approach does not cull spheres with radii $r < r_{max}$ that are contained by the enlarged frustum $\mathcal{F}'$ but do not overlap the original frustum $\mathcal{F}$ [S1]. These spheres require an intersection test [S1].
*   **Discretization Artifacts:** Without the enlarged frustum, spheres assigned to cells due to grid discretization but not actually intersecting the ray packet would trigger unnecessary intersection tests [S1].

## Subtopics

### Frustum Culling for Coherent Grid Traversal
An optimization where objects are tested against the frustum planes before testing against individual rays [S2, unofficial]. Only objects intersecting the frustum are tested for ray intersection [S2, unofficial]. Given four frustum planes, it determines if a sphere intersects the frustum by comparing the sphere's position with the plane equations [S2, unofficial]. If the object intersects, the ray-object test is performed; otherwise, it is skipped [S2, unofficial]. This introduces an unpredictable branch, but is beneficial because the cull check cost is significantly less than the ray-sphere intersection test (e.g., for 16 rays) [S2, unofficial]. Wald et al. [2006] found it reduced ray-object intersections by a factor of 4-8 on traditional CPUs [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The culling check requires a dot product per plane per sphere, requiring minimal additional memory beyond the frustum plane definitions [S1].

**Measured Performance:**
On a test machine with 16 threads, the method improved interactive performance by a factor of 1.17–1.68 [S1]. It reduced the number of ray/sphere intersection tests to 38–81% of the total potential tests [S1]. Specific culling statistics are shown below [S1]:

| Dataset     | Potential tests | # skipped | Culled |
|-------------|-----------------|-----------|--------|
| Cylinder    | 219470          | 135722    | 61.84% |
| JP8         | 284990          | 231832    | 81.34% |
| Bullet      | 161938          | 108858    | 67.22% |
| Thunder     | 593191          | 346076    | 58.34% |
| Foam        | 2120452         | 1179271   | 55.61% |
| BulletTorso | 925835          | 355538    | 38.40% |

Frame rates with culling vs. no culling (16 threads) [S1]:

| Dataset     | No culling | Culling | Speed-up |
|-------------|------------|---------|----------|
| Cylinder    | 71.04      | 99.16   | 1.40     |
| JP8         | 59.13      | 99.79   | 1.68     |
| Bullet      | 87.20      | 123.37  | 1.41     |
| Thunder     | 29.22      | 40.78   | 1.40     |
| Foam        | 9.64       | 14.21   | 1.47     |
| BulletTorso | 15.69      | 18.31   | 1.17     |

**Strengths and Limitations:**
*   **Strengths:** It is simpler than SIMD shaft culling and appropriate for spheres [S1]. It cancels the behavior of uniform grids requiring more primitive intersection tests than kd-trees or BVHs due to lack of adaptation to local density variations [S1].
*   **Limitations:** It cannot cull small spheres ($r < r_{max}$) that are inside the enlarged frustum but outside the original frustum [S1]. It introduces branching, which can be problematic on architectures like the SPU if not managed, though the cost savings usually outweigh this [S2, unofficial].

## Background
This method was introduced in the context of adapting Coherent Grid Traversal for particle-based simulation data visualization [S1]. It was developed to replace SIMD shaft culling, which relies on planar edges and is thus unsuitable for spherical primitives [S1]. The technique leverages the shifted bounding planes generated as a by-product of the sphere-center method [S1].

## Sources
[S1] A coherent grid traversal approach to visualizing particle-based simulation data, https://ieeexplore.ieee.org/abstract/document/4293019/, fetched 2026-10-25
[S2] High Definition Interactive Animated Ray Tracing on CELL Processor using Coherent Grid Traversal, https://userpages.cs.umbc.edu/olano/class/635-07-2/dchapm2.pdf, fetched 2026-10-25 (unofficial)

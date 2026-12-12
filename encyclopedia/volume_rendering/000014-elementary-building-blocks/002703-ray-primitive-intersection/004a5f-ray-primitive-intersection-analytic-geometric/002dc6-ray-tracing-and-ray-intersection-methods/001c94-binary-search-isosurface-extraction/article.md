# Binary Search IsoSurface Extraction

Also called: Isosurface Raycasting with Bisection, Isovalue Stepping, RayEvaluationSteppingIso

## Overview
Binary Search IsoSurface Extraction is a ray-primitive intersection method that approximates the position of an isosurface between two sample points by iteratively halving the interval based on scalar field values [S1, S2, S3, unofficial]. It solves the problem of locating the precise intersection of a ray with a specific isovalue within a 3D scalar volume without generating an explicit polygonal mesh [S1, S4, unofficial]. Unlike [Trilinear Isosurface Intersection](2213-trilinear-isosurface-intersection.md), which computes an analytic solution assuming linear interpolation between samples, this method uses a fixed number of discrete bisection steps to refine an initial bracket, trading analytic precision for robustness against non-linear transfer functions and discrete sampling artifacts [S1, S3, unofficial]. It serves as a foundational step for [Neubauer Iso-surface Ray Casting](7024-neubauer-iso-surface-ray-casting.md) and [IsoSurface Ray Marching](11315-isosurface-ray-marching.md) by providing a mechanism to pinpoint surface locations after a coarse hit is detected [S1, S2, unofficial].

## How it works
**Inputs:**
*   `left`: A 3D point in world space where the scalar field value is less than or equal to the isovalue [S1, unofficial].
*   `right`: A 3D point in world space where the scalar field value is greater than the isovalue [S1, unofficial].
*   `iso`: The target scalar density value defining the surface [S1, S2, unofficial].
*   `texVol`: A 3D texture object representing the volume scalar field, sampled via trilinear interpolation [S1, unofficial].
*   `rec_depth`: The fixed number of bisection iterations [S1, unofficial].

**Outputs:**
*   `surf`: A 3D point representing the estimated intersection location on the isosurface [S1, unofficial].

**Data Structures:**
The method operates on standard 3D vectors and scalar floats [G]. In GPU implementations, parameters are packed into a struct for constant memory access [S2, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct Parameters {
    scalar_t stepsize;          // World space step size
    int binarySearchSteps;      // Number of bisection iterations
    scalar_t isovalue;          // Target isovalue (scalar case)
    scalar_t isocontourRange;   // Range for curvature mapping
    cudaTextureObject_t isocontourTexture; // Texture for curvature features
    // In batched cases, isovalue may be a Tensor1Read accessor [S2, unofficial]
};
```

**Algorithm Steps:**
1.  Initialize the recursion depth limit `rec_depth` to 5 [S1, unofficial].
2.  Loop `iter` from 0 to `rec_depth - 1`:
    a.  Compute the midpoint between the current boundaries:
        $$mid = \frac{right + left}{2.0}$$
    b.  Sample the scalar value from the volume texture at `mid`:
        $$curIso = texture(texVol, mid).x$$
    c.  Compare `curIso` with `iso`:
        *   If `curIso <= iso`, the surface lies in the right half. Update `left = mid` [S1, unofficial].
        *   Else (`curIso > iso`), the surface lies in the left half. Update `right = mid` [S1, unofficial].
3.  After the loop, compute the final surface position as the midpoint of the final interval:
    $$surf = \frac{right + left}{2.0}$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def binary_search_iso_surface(left: Vec3, right: Vec3, iso: float, tex_vol: Texture3D, rec_depth: int = 5) -> Vec3:
    """
    Locates the isosurface intersection between left and right using binary search.
    
    Args:
        left: Point where volume value <= iso.
        right: Point where volume value > iso.
        iso: Target isovalue.
        tex_vol: 3D volume texture for sampling.
        rec_depth: Number of bisection iterations.
        
    Returns:
        surf: Estimated intersection point.
    """
    for _ in range(rec_depth):
        # Calculate midpoint
        mid = (right + left) / 2.0
        
        # Sample scalar value at midpoint
        cur_iso = tex_vol[mid].x
        
        # Update boundaries based on comparison
        if cur_iso <= iso:
            left = mid
        else:
            right = mid
            
    # Return final midpoint
    surf = (right + left) / 2.0
    return surf
```

**Parameters and Typical Values:**
*   `rec_depth`: Fixed at 5 in the primary implementation [S1, unofficial]. Other sources refer to this as `binarySearchSteps`, with a range of 0-20 and a default of 0 (implying no refinement if not explicitly set) [S2, unofficial].
*   `iso`: Default 0.5 [S2, unofficial].
*   `stepsize`: Determined by `getStepsizeWorld()` in GPU implementations [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Flat Surfaces:** On flat surfaces or regions with low gradient, the density value may remain constant over a large interval, potentially causing the search to converge slowly or stall if tolerance checks are not implemented [S5, unofficial].
*   **Aliasing:** Standard sampling may miss thin features or cause coverage gaps. Adaptive sampling or endpoint value checks can mitigate this [S3, S1, unofficial].
*   **Bracketing Requirement:** The algorithm assumes `left` and `right` correctly bracket the isosurface (i.e., $f(left) \le iso < f(right)$) [G].

## Subtopics

### [Surface Location via Segment Endpoint Values](3756-surface-location-via-segment-endpoint-values.md)
This variant locates isosurface intersections as a function of the scalar field values at the segment endpoints along a ray to eliminate coverage gaps that cause aliasing artifacts. It builds on [Binary Search IsoSurface Extraction](1316-binary-search-isosurface-extraction.md) by using endpoint values to determine surface presence without intermediate sampling checks [G].

### [Isocontour Shading with Curvature](3819-isocontour-shading-with-curvature.md)
Isocontour Shading with Curvature is a shading method for isosurfaces that uses surface features including first curvature ($k_1$), second curvature ($k_2$), mean curvature ($(k_1+k_2)/2$), Gaussian curvature ($k_1 \cdot k_2$), or a curvature texture. It distinguishes itself from sibling methods like [Surface Location via Segment Endpoint Values](3756-surface-location-via-segment-endpoint-values.md) and [Multi-Stage Rasterization for Shaded Isosurfaces](5394-multi-stage-rasterization-for-shaded-isosurfaces.md) by explicitly incorporating curvature data and multi-level isocontour highlighting into the shading kernel. The method builds on [Binary Search IsoSurface Extraction](1316-binary-search-isosurface-extraction.md) to refine surface positions before applying the curvature-aware shading pass.

### [Multi-Stage Rasterization for Shaded Isosurfaces](5394-multi-stage-rasterization-for-shaded-isosurfaces.md)
Multi-Stage Rasterization for Shaded Isosurfaces adapts the Fast Shaded Isosurfaces method for PC hardware using multi-stage rasterization and 2D textures to efficiently render shaded isosurfaces. It replaces iterative ray-marching with a two-pass register combiner pipeline that interpolates voxel gradients and computes dot-product lighting, extracting a specific isosurface boundary instead of integrating opacity.

### [IsoSurface Ray Marching](11315-isosurface-ray-marching.md)
IsoSurface Ray Marching is a ray casting technique that renders an isosurface by sampling a 3D volume scalar field and comparing values against a threshold. It avoids explicit polygon extraction by detecting zero crossings during ray traversal, refining hit positions via bisection, and shading with Phong lighting. Unlike [Binary Search IsoSurface Extraction](1316-binary-search-isosurface-extraction.md), which approximates position by iteratively halving an interval, this method integrates the marching process directly into the ray traversal loop with a fixed step size, refining only upon crossing detection.

### [Bisection Isosurface Extraction](19917-bisection-isosurface-extraction.md)
Bisection Isosurface Extraction is a meshfree method for locating isosurfaces within scalar fields by performing a line search using the bisection algorithm. It sets itself apart from sibling methods by decoupling the field evaluation from the meshing process, using an octree to identify relevant regions and applying bisection only along specific search lines to find intersection points, thereby significantly reducing computational costs compared to volume-meshed approaches.

### Isosurface Function
A ray function that computes whether a given isovalue $\sigma$ exists along the ray. It produces the same result as marching cubes but with higher accuracy [S4, unofficial].

### Axis-Aligned Edge Intersection
Finds the precise intersection point of an isosurface (density=0) along a voxel edge aligned with the X, Y, or Z axis using binary search [S5, unofficial].
**Steps:**
1.  Determine search bounds `xa` and `xb` based on which endpoint has negative density [S5, unofficial]. If `p0.density < 0`, `xa = p0.pos.x`, `xb = p1.pos.x`; else swap [S5, unofficial].
2.  Binary search loop: Calculate midpoint `xm = (xa + xb) * 0.5f` [S5, unofficial]. Evaluate density `d = GetDensity(xm, y, z)` [S5, unofficial].
3.  Update bounds: If `d < 0`, set `xa = xm`; else set `xb = xm` [S5, unofficial].
**Parameters:**
*   `ToleranceDensity`: Floating point tolerance for density value convergence. Loop breaks if `Mathf.Abs(d) < ToleranceDensity` [S5, unofficial].
*   `ToleranceCoord`: Floating point tolerance for coordinate distance convergence. Loop breaks if `Mathf.Abs(xa - xb) < ToleranceCoord` [S5, unofficial].
**Pitfall:**
*   Loop terminates if density is within tolerance or coordinate distance is within tolerance, preventing infinite loops on flat surfaces or precision limits [S5, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   Time Complexity: $O(k)$, where $k$ is the number of bisection steps (`rec_depth`) [S1, S3, unofficial]. Since $k$ is fixed (typically 5), the complexity is $O(1)$ per ray intersection [S1, S3, unofficial].
*   Memory Complexity: $O(1)$ auxiliary memory per ray, excluding the volume texture storage [S1, unofficial].

**Measured Performance:**
*   In GPU-based volume ray-casting with advanced illumination, using a fixed number of bisection steps has virtually no impact on performance [S3, unofficial].
*   Performance scales with sampling distance: At a sampling distance of 1.0, performance is 24 fps; at a sampling distance of 5.0, performance is 66 fps [S3, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Simple to implement; robust against non-linear scalar fields where analytic interpolation fails; low computational overhead [S1, S3, unofficial].
*   **Limitations:** Approximate; accuracy depends on the initial bracketing quality and the number of iterations; may miss very thin features if the initial step size is too large [S1, S3, unofficial].
*   **When Not to Use:** When analytic precision is required (use [Trilinear Isosurface Intersection](2213-trilinear-isosurface-intersection.md)) or when rendering extremely thin structures without adaptive sampling [S3, unofficial].

## Background
The method originates from early volume ray-casting techniques that sought to avoid the overhead of polygon extraction (e.g., Marching Cubes) while maintaining visual fidelity [S4, unofficial]. It was further refined in the context of GPU-based volume ray-casting with advanced illumination techniques, where it was used to refine intersection points detected by coarse ray marching to improve shading accuracy at silhouettes and small features [S3, unofficial].

## Sources
[S1] ShashwatC/Ray, https://github.com/ShashwatC/Ray, fetched 2026-10-26 (unofficial)
[S2] shamanDevel/fV-SRN, https://github.com/shamanDevel/fV-SRN, fetched 2026-10-26 (unofficial)
[S3] GPU-Based Volume Ray-Casting with Advanced Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2008/advanced_illumination.pdf, fetched 2026-10-29 (unofficial)
[S4] PDF CS 519: Scientific Visualization - University of Illinois Urbana-Champaign, https://courses.grainger.illinois.edu/cs519/fa2017/Lecture%2012%20-%20Volume%20Visualization.pdf, fetched 2026-10-27 (unofficial)
[S5] theSoenke/ProceduralTerrain, https://github.com/theSoenke/ProceduralTerrain, fetched 2026-10-27 (unofficial)

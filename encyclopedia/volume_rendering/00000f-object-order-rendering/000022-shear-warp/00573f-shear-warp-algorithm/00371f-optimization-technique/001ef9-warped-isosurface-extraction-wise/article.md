# Warped Isosurface Extraction (WISE)


## Overview
Warped Isosurface Extraction (WISE) is a method to accelerate visibility tests in volume rendering by using shear-warp factorization to replace expensive perspective projections with cheaper orthographic-like projections on a warped plane [S1, book]. It sets itself apart from standard perspective projection by precomputing slice-dependent shear and scale coefficients, reducing the per-vertex arithmetic cost significantly [S1, book].

## How it works
WISE accelerates the visibility testing phase of isosurface extraction by projecting geometry onto a warped plane where visibility is preserved relative to the final image plane, but projection costs are lower [S1, book].

**Inputs and Outputs:**
*   **Inputs:** 3D scalar field data (grid or isosurface triangles), eye position ($eye_x, eye_y, eye_z$), data scaling vector ($s_x, s_y, s_z$), and the assumption that the warped projection plane is $Z=0$ [S1, book].
*   **Outputs:** Projected 2D coordinates $(x, y)$ for grid points or triangle vertices on the warped plane, used for visibility culling [S1, book].

**Data Structures:**
*   Precomputed arrays for each Z-slice index $Z$:
    *   `scalex[Z]`: float
    *   `scaley[Z]`: float
    *   `shearx[Z]`: float
    *   `sheary[Z]`: float
*   These arrays are computed once per viewpoint change [S1, book].

**Numbered Steps:**

1.  **Factor the viewing transformation:** Decompose the perspective view into a shear transformation followed by a warp transformation [S1, book].
2.  **Precompute coefficients:** For the current viewpoint, calculate shear and scale factors for every Z-slice in the dataset [S1, book].
3.  **Project Grid Points (for meta-cells/volume):** Use the precomputed coefficients to project grid points $p(x, y, z)$ to the warped plane [S1, book].
4.  **Project Isosurface Vertices:** For explicit isosurface triangles, project vertices using a specific orthographic-like formula derived from the shear-warp factorization [S1, book].
5.  **Perform Visibility Tests:** Conduct occlusion/visibility tests on the warped projection plane instead of the image plane, as visibility is preserved [S1, book].
6.  **Warp (Optional for Visibility):** If the final image is required, apply the 2D warping transformation to the intermediate image [S1, book].

**Formulas:**

Let $[X, Y, Z]$ be the dataset coordinate system and $[s_x, s_y, s_z]$ be the scaling vector [S1, book]. The eye position is $[eye_x, eye_y, eye_z]$ [S1, book]. The warped projection plane is $Z=0$ [S1, book].

**Precomputation (per Z-slice):**
For each $Z$ in the dataset:
$$ s = \frac{Z \cdot s_z}{Z \cdot s_z - eye_z} $$
$$ scalex[Z] = (1 - s) \cdot s_x $$
$$ scaley[Z] = (1 - s) \cdot s_y $$
$$ shearx[Z] = s \cdot eye_x $$
$$ sheary[Z] = s \cdot eye_y $$

**Projection of Grid Point $p(p_x, p_y, p_z)$:**
$$ x = p_x \cdot scalex[p_z] + shearx[p_z] $$
$$ y = p_y \cdot scaley[p_z] + sheary[p_z] $$
Cost: 2 multiplications, 2 additions [S1, book].

**Projection of Isosurface Triangle Vertex $p(p_x, p_y, p_z)$:**
$$ s = \frac{p_z}{p_z - eye_z} $$
$$ x = p_x + s \cdot (eye_x - p_x) $$
$$ y = p_y + s \cdot (eye_y - p_y) $$
Cost: 2 multiplications, 5 additions, 1 division [S1, book].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def precompute_wise_coefficients(eye_x, eye_y, eye_z, scale_x, scale_y, scale_z, num_z_slices):
    """
    Precompute shear and scale coefficients for WISE visibility testing.
    Assumes warped projection plane is Z=0.
    """
    scalex = [0.0] * num_z_slices
    scaley = [0.0] * num_z_slices
    shearx = [0.0] * num_z_slices
    sheary = [0.0] * num_z_slices

    for z in range(num_z_slices):
        denominator = z * scale_z - eye_z
        if denominator == 0:
            # Guard against division by zero when eye lies on the slice plane [G]
            s = 0.0 
        else:
            s = (z * scale_z) / denominator

        scalex[z] = (1.0 - s) * scale_x
        scaley[z] = (1.0 - s) * scale_y
        shearx[z] = s * eye_x
        sheary[z] = s * eye_y

    return scalex, scaley, shearx, sheary

def project_grid_point_wise(px, py, pz, scalex, scaley, shearx, sheary):
    """
    Project a grid point to the warped plane.
    """
    x = px * scalex[pz] + shearx[pz]
    y = py * scaley[pz] + sheary[pz]
    return x, y

def project_isosurface_vertex_wise(px, py, pz, eye_x, eye_y, eye_z):
    """
    Project an isosurface triangle vertex to the warped plane.
    """
    denominator = pz - eye_z
    if denominator == 0:
        # Guard against division by zero when vertex lies at eye level [G]
        return None, None
    
    s = pz / denominator
    x = px + s * (eye_x - px)
    y = py + s * (eye_y - py)
    return x, y
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** Occurs if $Z \cdot s_z = eye_z$ during precomputation or $p_z = eye_z$ during vertex projection [S1, book]. This implies the eye is located on the plane of the slice or vertex [G].
*   **Visibility Preservation:** The method assumes visibility is identical on the warped plane and the image plane [S1, book].

## Operating characteristics
*   **Time Complexity:** Projection of grid points is reduced to 2 multiplications and 2 additions per vertex, compared to 16 multiplications, 12 additions, and 2 divisions for standard perspective projection [S1, book]. Isosurface vertex projection requires 2 multiplications, 5 additions, and 1 division [S1, book].
*   **Memory Complexity:** Requires storing 4 arrays (`scalex`, `scaley`, `shearx`, `sheary`) of size equal to the number of Z-slices in the dataset [S1, book].
*   **Strengths:** Significant reduction in per-vertex arithmetic cost for visibility testing. Precomputation is done once per viewpoint [S1, book].
*   **Limitations:** Only accelerates visibility tests. The final image still requires warping if not using the "Shear but No Warp" visibility-only optimization [S1, book]. Not given in the sources: specific hardware performance metrics or scaling with resolution beyond the arithmetic count [S1, book].
*   **When to use:** When visibility testing is the bottleneck in isosurface extraction and the dataset is structured with Z-slices [S1, book].
*   **When not to use:** When the final image rendering cost dominates visibility testing, or when the dataset does not have a clear Z-axis alignment for shear-warp factorization [S1, book].

## Background
The method is based on the shear-warp factorization of the viewing transformation, originally presented by Lacroute in 1994 for volume rendering [S1, book]. WISE adapts this factorization specifically for accelerating visibility tests in isosurface extraction, leveraging the fact that visibility is preserved on the warped projection plane [S1, book]. It is used in real-time ray-tracing and large-scale isosurface extraction applications [S1, book].

## Sources
[S1] Fast Isosurface Extraction Methods for Large Image Data sets, https://publications.sci.utah.edu/publications/livnat08/Large-scale-isosurface08.pdf, fetched 2026-10-28 (book)

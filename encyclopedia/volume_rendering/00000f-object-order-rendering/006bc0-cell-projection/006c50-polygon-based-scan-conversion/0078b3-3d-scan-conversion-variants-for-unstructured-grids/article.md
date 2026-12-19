# 3D Scan Conversion Variants for Unstructured Grids

Also called: 3D Scan Conversion

## Overview
3D Scan Conversion computes cell contributions for unstructured grids by projecting cells and integrating color and opacity between front and back faces [S1, unofficial]. It differs from its siblings, [3D Cube Projection and Rasterization](6678-3d-cube-projection-and-rasterization.md) and [Incoherent Projection](7541-incoherent-projection.md), by leveraging standard polygon rasterization hardware for compositing rather than voxelization or incoherent ray casting [S1, unofficial].

## How it works
**Inputs:** Unstructured grid cells (e.g., tetrahedra, hexahedra), camera parameters, transfer function mapping scalar values to color and opacity [G].
**Outputs:** A 2D image with accumulated color and opacity [G].

**Data Structures:**
*   **Cell:** Defined by vertices $V_i$ and scalar values $S_i$ at each vertex [G].
*   **Face:** Planar polygon defined by a subset of cell vertices [G].

**Steps:**
1.  **Viewpoint Ordering:** Determine the depth ordering of cells relative to the viewpoint by comparing cell depths [S1, unofficial]. Schemes using cell adjacency data structures can reduce the run time complexity of the sort [S1, unofficial].
2.  **Projection:** Project cell vertices to screen space [G].
3.  **Face Classification:** Identify front-facing and back-facing faces of each cell relative to the camera [G].
4.  **Contribution Computation:** Compute the cell's contribution using one of three variants [S1, unofficial]:
    *   **Variant 1:** Average opacity and color of front and back faces, then use a nonlinear approximation to the exponent [S1, unofficial].
    *   **Variant 2:** Average opacity and color of front and back faces, then exactly compute the exponential [S1, unofficial].
    *   **Variant 3:** Use numerical linear integration of color and opacity between front and back faces, and exactly compute the exponentials [S1, unofficial].
5.  **Hardware Acceleration:** If an exponential approximation is evaluated at the vertices, colors and opacities are interpolated across faces using Gouraud shading hardware [S1, unofficial]. This allows rasterization and compositing steps to be accelerated by existing graphics pipelines [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_cell_contribution(cell, camera, variant):
    # 1. Project vertices to screen space
    screen_verts = [project_to_screen(v, camera) for v in cell.vertices]
    # 2. Classify faces as front/back based on normal vs view direction
    front_faces = [f for f in cell.faces if dot(f.normal, camera.view_direction) > 0]
    back_faces = [f for f in cell.faces if dot(f.normal, camera.view_direction) <= 0]
    # 3. Compute average color and opacity for front and back faces
    avg_color = (sum(f.color for f in front_faces) / len(front_faces) +
                 sum(f.color for f in back_faces) / len(back_faces)) / 2.0
    avg_opacity = (sum(f.opacity for f in front_faces) / len(front_faces) +
                   sum(f.opacity for f in back_faces) / len(back_faces)) / 2.0
    # 4. Compute projected depth d of the cell
    d = max(v.z for v in screen_verts) - min(v.z for v in screen_verts)

    if variant == 1:
        # Nonlinear approximation to the exponent
        # The exact nonlinear function is not specified in the sources [G]
        approx_exp = nonlinear_approx(avg_opacity, d)
        return avg_color * approx_exp
    elif variant == 2:
        # Exactly compute the exponential
        alpha_term = 1.0 - math.exp(-avg_opacity * d)
        return avg_color * alpha_term
    elif variant == 3:
        # Numerical linear integration of color and opacity between front and back faces
        # The exact integration scheme is not specified in the sources [G]
        samples = integrate_linear(cell, front_faces, back_faces, camera)
        total_opacity = sum(s.opacity for s in samples)
        weighted_color = sum(s.color * s.opacity for s in samples)
        # Exactly compute exponentials for accumulated opacity
        exp_term = math.exp(-total_opacity)
        return weighted_color * (1.0 - exp_term) / total_opacity if total_opacity > 0 else 0

def project_to_screen(v, camera):
    return (v.x * camera.proj_matrix, v.y * camera.proj_matrix, v.z * camera.proj_matrix)

def dot(a, b):
    return a.x * b.x + a.y * b.y + a.z * b.z

def nonlinear_approx(alpha, d):
    # Placeholder for unspecified nonlinear function [G]
    return alpha * d

def integrate_linear(cell, front_faces, back_faces, camera):
    # Placeholder for unspecified linear integration scheme [G]
    return [sample_along_ray(cell, camera) for _ in range(10)]

def sample_along_ray(cell, camera):
    # Standard ray-cell intersection and sampling [G]
    return type('Sample', (), {'color': (0.0, 0.0, 0.0), 'opacity': 0.0})()
```

## Operating characteristics
*   **Time Complexity:** Proportional to the number of polygons remaining after culling [S1, unofficial]. Sorting overhead is mitigated by cell adjacency data structures [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Leverages existing graphics hardware for rasterization and compositing via Gouraud shading [S1, unofficial]. Correctly handles overlapping cells and semi-transparent regions between projected polygons [S1, unofficial].
*   **Limitations:** Requires viewpoint-dependent sorting for each frame [S1, unofficial].
*   **When to Use:** Interactive rendering of unstructured grids where hardware acceleration is desired [S1, unofficial].

## Background
The method was investigated by Wilhelms and Van Gelder [S1, unofficial]. It is part of the broader effort to make unstructured volume rendering interactive by utilizing geometry acceleration and polygon rasterization [S1, unofficial]. Earlier work explored hardware acceleration with parallel compositing on PixelFlow [S1, unofficial].

## Sources
[S1] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)

# Background Inversion for Unit Sphere

Also called: Inverted Background Mapping, Sphere Inversion Background

## Overview
This method maps 3D background points located outside a unit sphere into the interior of the unit sphere, enabling volume rendering of unbounded scenes without requiring foreground masks [S1, unofficial]. It differs from sibling methods like [Inverted Sphere Parameterization](5573-inverted-sphere-parameterization.md) by explicitly utilizing a separate density voxel grid, feature grid, and shallow MLP to represent the inverted background, rather than relying on a single continuous field or different parameterization strategies [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D query points $\mathbf{x} = (x, y, z)$ where the Euclidean radius $r > 1$ [S1, unofficial].
*   **Output:** A mapped point $\mathbf{x}'$ inside the unit sphere, along with associated density and color values retrieved from the background representation structures [S1, unofficial].

**Data Structures:**
The background is represented using three distinct components [S1, unofficial]:
1.  **Density Voxel Grid:** A 3D grid storing density values ($\sigma$) for the inverted background space [S1, unofficial].
2.  **Feature Grid:** A 3D grid storing feature vectors (e.g., for color or appearance) corresponding to the density grid [S1, unofficial].
3.  **Shallow MLP:** A small multi-layer perceptron that processes features to predict final color or refine density, taking inputs from the feature grid [S1, unofficial].

**Algorithm Steps:**
1.  **Radius Calculation:** For a query point $\mathbf{x} = (x, y, z)$, compute its Euclidean distance from the origin [S1, unofficial]:
    $$ r = \sqrt{x^2 + y^2 + z^2} $$
2.  **Inversion Mapping:** If $r > 1$, map the point to the interior of the unit sphere using the inversion formula [S1, unofficial]:
    $$ x' = \frac{x}{r^2}, \quad y' = \frac{y}{r^2}, \quad z' = \frac{z}{r^2} $$
    The resulting point $\mathbf{x}' = (x', y', z')$ satisfies $|\mathbf{x}'| < 1$ [G].
3.  **Feature Retrieval:** Query the **Feature Grid** at position $\mathbf{x}'$ to obtain the background feature vector $\mathbf{f}_{bg}$ [G].
4.  **Density Retrieval:** Query the **Density Voxel Grid** at position $\mathbf{x}'$ to obtain the background density $\sigma_{bg}$ [G].
5.  **Color Prediction:** Pass $\mathbf{f}_{bg}$ through the **Shallow MLP** to predict the background color $\mathbf{c}_{bg}$ [S1, unofficial].
6.  **Rendering Integration:** Use $\sigma_{bg}$ and $\mathbf{c}_{bg}$ in the standard volumetric rendering equation during the ray marching process for rays passing through the background region [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def invert_background_point(x, y, z):
    """
    Maps a point outside the unit sphere to the inside.
    Returns the inverted coordinates and a boolean indicating if inversion was needed.
    """
    r_sq = x*x + y*y + z*z
    if r_sq <= 1.0:
        return (x, y, z), False
    inv_x = x / r_sq
    inv_y = y / r_sq
    inv_z = z / r_sq
    return (inv_x, inv_y, inv_z), True

def render_background_point(x, y, z, density_grid, feature_grid, mlp):
    """
    Retrieves density and color for a background point using the inverted coordinate system.
    """
    inv_coords, is_inverted = invert_background_point(x, y, z)
    if not is_inverted:
        raise ValueError("Background inversion expects r > 1")
    # Query feature grid at inv_coords using trilinear interpolation [G]
    feature_bg = feature_grid.query(inv_coords)
    # Query density grid at inv_coords using trilinear interpolation [G]
    sigma_bg = density_grid.query(inv_coords)
    # Pass feature vector through shallow MLP to predict color [S1, unofficial]
    color_bg = mlp.forward(feature_bg)
    return sigma_bg, color_bg
```

**Parameters:**
*   **Unit Sphere Radius:** Fixed at $1.0$ [G].
*   **Grid Resolution:** Not given in the sources [S1, unofficial].
*   **MLP Depth/Width:** Described as "shallow"; specific dimensions not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision at Boundary:** Points exactly on $r=1$ map to themselves. Numerical stability near $r=1$ should be handled to avoid discontinuities if the foreground model also operates near the boundary [G].
*   **Origin Singularity:** The mapping is undefined at the origin ($r=0$), but this is irrelevant for background points where $r > 1$ [G].

## Subtopics

### Background Point Handling
A strategy for point-based radiance fields where standard Multi-View Stereo (MVS) fails on uniform color regions [S2, unofficial]. It represents the background using points extracted from a mesh, keeps human and background points separate, and combines them during final rendering [S2, unofficial]. This variant is chosen when the scene contains complex human subjects and uniform backgrounds that confuse standard MVS initialization [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the grid query and MLP inference [G].
*   **Memory Complexity:** Proportional to the volume of the unit sphere discretized by the voxel grids plus the MLP parameters [G].
*   **Strengths:** Enables rendering of unbounded backgrounds without foreground masks, as demonstrated in ablation studies [S1, unofficial].
*   **Limitations:** Requires maintaining separate data structures for background [S1, unofficial].
*   **Performance on uniform color regions may still require specific handling (see Subtopics) if using point-based variants [S2, unofficial].**
*   **When to use:** When rendering unbounded scenes with NeRF-like architectures and no clean foreground masks are available [S1, unofficial].

## Background
The method is based on the approach described in "Voxurf: Voxel-based Efficient and Accurate Neural Surface Reconstruction" [S1, unofficial]. It builds upon the concept of inverting background points outside the unit sphere, a technique also referenced in NeRF++ [S1, unofficial]. The specific implementation using separate voxel grids and a shallow MLP is detailed in the supplementary material of the Voxurf paper [S1, unofficial].

## Sources
[S1] Voxurf: Voxel-based Efficient and Accurate Neural Surface Reconstruction, https://doi.org/10.48550/arxiv.2208.12697, fetched 2026-10-26 (unofficial)
[S2] Point-Based Radiance Fields for Controllable Human Motion Synthesis, https://doi.org/10.48550/arXiv.2310.03375, fetched 2026-10-29 (unofficial)

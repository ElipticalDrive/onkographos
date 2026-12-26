# Spherical Coordinate Volume Rendering

Also called: Geodetic Volume Rendering, Spherical Coordinate Volume Rendering for Atmospheric Data, Spherical coordinate volume ray casting, Weather radar volume rendering implementation

## Overview
Spherical Coordinate Volume Rendering is a volume ray casting technique designed to render radar or atmospheric data directly in spherical coordinates, eliminating the need for preprocessing or resampling to a uniform Cartesian grid [S1, book][S2, unofficial]. It solves the accuracy loss and memory trade-offs associated with Cartesian resampling or the geometric gaps left by textured conic surface approximations [S1, book].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset stored as stacked 2D images representing radar sweeps, where each image corresponds to a specific elevation angle [S1, book]. The dataset contains non-uniform elevation spacing [S1, book].
*   **Output:** A rendered 2D image composited via the general volume ray casting accumulation process [S1, book].

**Data Structures:**
The volume is stored in memory as a single large image formed by stacking 2D images vertically [S1, book].
*   **Image Layout:** Each 2D image represents one elevation sweep [S1, book].
    *   **Columns:** 360 columns, spaced 1 degree apart in azimuth ($\phi$) [S1, book].
    *   **Rows:** 400 rows, spaced 250 meters apart in range ($r$) [S1, book].
*   **Coordinate System:** The data is indexed by spherical coordinates $(r, \phi, \theta)$, where $\theta$ is the elevation angle [S1, book].

**Algorithm Steps:**
The method extends general volume ray casting [S1, book] by modifying the sample lookup process to handle spherical coordinates and non-uniform elevation spacing.

1.  **Ray Traversal:** For each pixel, traverse the ray through the volume in tens to hundreds of steps (e.g., 200 steps for an 800×800 canvas) [S1, book].
2.  **Coordinate Conversion:** At each step, let the current sample point in Cartesian coordinates be $(x, y, z)$. Convert these to spherical coordinates $(r, \phi, \theta)$ using the following equations [S1, book]:
    $$ r = \sqrt{(x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2} $$
    $$ \phi = \arctan(y, x) + \pi $$
    $$ \theta = \arccos(z/\phi) $$
    The source explicitly uses $\phi$ in the denominator of the $\theta$ equation, which differs from standard spherical definitions where $r$ is typically used [S1, book].
3.  **Azimuth and Range Lookup:** Map $\phi$ to the column index (0–359) and map $r$ to the row index within the elevation slice (0–399) [S1, book].
4.  **Elevation Search (Handling Non-Uniform Spacing):** Because elevation angles are not uniformly incremented, there is no direct linear mapping from $\theta$ to the slice index in the stacked image [S1, book]. Perform a search to find the two elevation slices (images) immediately above and below the current sample point's $\theta$ value [S1, book].
5.  **Interpolation:** Retrieve the values from the two bounding elevation slices at the calculated $(r, \phi)$ position and interpolate between these two values to determine the final volume value at the sample point [S1, book].
6.  **Compositing:** Accumulate the color and opacity of the sample using the general volume ray casting accumulation process [S1, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_spherical_volume(ray_origin, ray_direction, ray_length, volume_data, elevation_angles):
    """
    ray_origin: (x, y, z)
    ray_direction: (dx, dy, dz) assumed normalized
    ray_length: total distance to traverse
    volume_data: List of 2D arrays (images), one per elevation angle.
                 Each image is 400 rows (range) x 360 cols (azimuth).
    elevation_angles: List of theta values corresponding to each image in volume_data.
    """
    num_steps = 200
    step_size = ray_length / num_steps
    accumulated_color = (0.0, 0.0, 0.0)
    accumulated_opacity = 0.0

    def find_bounding_elevation(theta, angles):
        """Linear search for indices k such that angles[k] <= theta < angles[k+1]."""
        for k in range(len(angles) - 1):
            if angles[k] <= theta < angles[k+1]:
                return k, k + 1
        return len(angles) - 2, len(angles) - 1

    for i in range(num_steps):
        step_t = i * step_size
        x = ray_origin[0] + ray_direction[0] * step_t
        y = ray_origin[1] + ray_direction[1] * step_t
        z = ray_origin[2] + ray_direction[2] * step_t

        # Convert to spherical coordinates [S1, book]
        r = ((x - 0.5)**2 + (y - 0.5)**2 + (z - 0.5)**2)**0.5
        phi = math.atan2(y, x) + math.pi
        theta = math.acos(z / phi)

        # 1. Find bounding elevation slices [S1, book]
        lower_idx, upper_idx = find_bounding_elevation(theta, elevation_angles)

        # 2. Map r and phi to image coordinates [S1, book]
        row_idx = r / 250.0
        col_idx = (phi / (2 * math.pi)) * 360.0

        # Clamp indices to valid range [0, 399] and [0, 359]
        row_idx = max(0, min(399, row_idx))
        col_idx = max(0, min(359, col_idx))

        # 3. Interpolate between elevation slices [S1, book]
        theta_lower = elevation_angles[lower_idx]
        theta_upper = elevation_angles[upper_idx]
        t_theta = (theta - theta_lower) / (theta_upper - theta_lower) if theta_upper != theta_lower else 0.0

        val_lower = volume_data[lower_idx][int(row_idx)][int(col_idx)]
        val_upper = volume_data[upper_idx][int(row_idx)][int(col_idx)]

        volume_value = val_lower + t_theta * (val_upper - val_lower)

        # 4. Apply transfer function to get color and opacity [G]
        color = (volume_value, volume_value, volume_value)
        opacity = volume_value

        # 5. Composite using general volume ray casting accumulation [S1, book]
        alpha_contrib = opacity * (1.0 - accumulated_opacity)
        accumulated_color = tuple(c + col * alpha_contrib for c, col in zip(accumulated_color, color))
        accumulated_opacity += alpha_contrib

        if accumulated_opacity >= 1.0:
            break

    return accumulated_color
```

**Parameters:**
*   **Ray Traversal Steps:** Tens to hundreds per ray. Example: 200 steps for 800×800 rendering [S1, book].
*   **Azimuth Resolution:** 360 columns, 1 degree spacing [S1, book].
*   **Range Resolution:** 400 rows, 250 meters spacing [S1, book].

**Edge Cases and Pitfalls:**
*   **Non-Uniform Elevation Spacing:** The irregular spacing of elevation angles prevents direct index calculation, necessitating a search process to find bounding slices, which increases computational complexity [S1, book].
*   **Precision:** The conversion formulas must be implemented carefully. The source formula for $\theta$ uses $\phi$ in the denominator, which may lead to division by zero or incorrect values if $\phi$ is near 0 or if the standard definition of spherical coordinates is assumed [S1, book].
*   **Performance:** The method requires a high number of non-trivial computations (trigonometric functions, searches, interpolations) per pixel, resulting in complex shaders [S1, book].

## Operating characteristics
*   **Time Complexity:** High per-pixel cost due to trigonometric conversions and elevation searches for every sample point along every ray [S1, book].
*   **Memory Complexity:** Efficient in terms of preprocessing; no resampling to a larger Cartesian grid is required, avoiding the memory bloat associated with uniform grid resampling [S1, book].
*   **Performance:** Requires powerful hardware and specific WebGL implementations (e.g., Firefox with native OpenGL, Opera) to compile and run the complex shaders efficiently [S1, book]. Not feasible for real-time use on older or less capable hardware [S1, book].
*   **Strengths:** Preserves original data detail without resampling artifacts; avoids gaps associated with conic surface approximations [S1, book].
*   **Limitations:** Computationally intensive; dependent on specific browser/hardware capabilities for WebGL shader compilation [S1, book].
*   **When to use:** Real-time interactive weather radar data visualization where preserving native spherical resolution is critical [S1, book].
*   **When not to use:** Scenes requiring uniform Cartesian grids or running on hardware incapable of compiling complex WebGL shaders [S1, book].

## Background
The method was developed for real-time interactive weather radar data visualization using WebGL [S1, book]. It addresses issues identified in previous approaches where resampling caused memory/detail trade-offs and textured conic surfaces left geometric gaps [S1, book]. The implementation details and formulas are documented in the source [S1, book]. A related concept for curvilinear grids is discussed in research on volume rendering for unstructured grids, which highlights the benefits of using spherical coordinates to avoid Cartesian-to-geodetic conversion errors [S2, unofficial].

## Sources
[S1] Volume Ray Casting in WebGL, https://www.vicomtech.org/upload/download/publicaciones/20120330_JohnEdgarCongote_ComputerG_inbook_14.pdf, fetched 2026-10-29 (book)
[S2] Volume rendering for curvilinear and unstructured grids, https://www.researchgate.net/publication/4023713_Volume_rendering_for_curvilinear_and_unstructured_grids, fetched 2026-10-30 (unofficial)

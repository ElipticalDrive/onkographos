# Slice-Parallel Ray-Casting

Also called: Beam-parallel raycasting (preliminary proposal context)

## Overview
Slice-parallel ray-casting is a volume rendering algorithm that processes consecutive data slices parallel to a face of the volume dataset (the base-plane) in scanline order, using tri-linear interpolation to compute interpolated sample values between slices [S1]. It differs from its parent, [Slice-by-Slice Ray Tracing](22901-slice-by-slice-ray-tracing.md), by simultaneously processing beams of two adjacent data slices to compute interpolated samples, thereby enabling accurate 3D resampling and shading estimation [S1]. It is distinct from shear-warp factorization methods by incorporating ray-casting advantages directly into the object-order data traversal rather than relying on geometric warping of the entire volume [S1].

## How it works
**Inputs:** A volumetric dataset stored as a 3D regular grid of voxels [S1]; viewing parameters including projection type and half field-of-view angle $\theta$ [S1].
**Outputs:** A 2D rendered image on the viewing plane [G].

**Data Structures:**
*   **Volume Grid:** 3D array of voxels [S1].
*   **Base-Plane:** The face of the volume memory most perpendicular to the major component of the viewing direction [S1].
*   **Interpolated Slices:** Buffers holding sample values computed between voxel slices [S1].
*   **Lookup Table:** Pre-computed resampling weights for ray-casting [S1].

**Steps:**

1.  **Identify Base-Plane:** Determine the face of the volume memory most perpendicular to the major component of the viewing direction [S1].
2.  **Traverse Slices:** Traverse consecutive data slices parallel to the base-plane in scanline order [S1].
3.  **Process Beams:** Simultaneously process beams of two adjacent data slices of voxels (e.g., slice $i$ and slice $i+1$) [S1].
4.  **Compute Interpolated Samples:**
    *   Use orthogonal voxel neighborhoods between the two adjacent data slices to perform accurate 3D resampling using tri-linear interpolation [S1].
    *   Use a lookup-table based ray-casting technique to reduce the computation of resampling weights [S1].
    *   If correct 3D resampling along rays leads to multiple samples between data slices, compute more than one interpolated data slice between the voxel slices [S1].
5.  **Estimate Gradients:** Use the interpolated sample values from the "ahead," "current," and "behind" slices to estimate gradients at each sample position for shading and classification [S1]. This avoids further access to volume memory after tri-linear interpolation [S1].
6.  **Shading and Classification:** Perform shading and classification using the estimated gradients [S1].
7.  **Compositing:** Perform compositing of the samples [S1].
8.  **Projection Handling:**
    *   **Parallel Projection:** Warp the distorted intermediate base-plane image onto the viewing plane to produce the final image [S1].
    *   **Perspective Projection:**
        *   For the first slice of data, uniformly sample and scale by a factor of one (one ray per pixel of the base-plane) [S1].
        *   For subsequent slices, scale the slices according to the viewing transformation and sample a larger portion of the slice [S1].
        *   Implement averaging of larger neighborhoods using additional interpolation stages that perform a simple box-filtering of slices [S1].
        *   Use three additional interpolation stages to handle the maximum box filter extent [S1].
        *   After samples from averaged slices are computed, the subsequent algorithm remains the same as for parallel projections [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def slice_parallel_ray_casting(volume, view_params):
    # 1. Identify base-plane axis
    base_plane_axis = get_major_viewing_axis(view_params.direction)

    # 2. Traverse slices
    # volume is a 3D list [slice][row][col] aligned with base_plane_axis
    num_slices = len(volume)
    lookup_table = build_lookup_table(view_params)
    image = create_empty_image(view_params.resolution)

    # Handle perspective vs parallel projection scaling factors
    if view_params.projection_type == 'perspective':
        max_filter_extent = 1 + 2 * math.tan(view_params.fov_half_angle)
        num_interpolation_stages = 3 if max_filter_extent <= 3 else int(max_filter_extent)
    else:
        max_filter_extent = 1
        num_interpolation_stages = 1

    # Initialize buffers for gradient estimation (ABC slices)
    slice_behind = None
    slice_current = None
    slice_ahead = None

    for slice_idx in range(num_slices - 1):
        # 3. Process beams of two adjacent data slices
        slice_a = volume[slice_idx]
        slice_b = volume[slice_idx + 1]

        # 4. Compute interpolated samples between slice_a and slice_b
        # If correct 3D resampling along rays leads to multiple samples between data slices,
        # compute more than one interpolated data slice between the voxel slices.
        samples_per_gap = max(1, int(view_params.ray_density))
        interpolated_slices = []
        for k in range(samples_per_gap):
            t = k / samples_per_gap
            interpolated_slice = tri_linear_interpolate(
                slice_a, slice_b, t, view_params, lookup_table
            )
            interpolated_slices.append(interpolated_slice)

        # 5. Estimate gradients using interpolated samples
        # Use 'ahead', 'current', and 'behind' slices to estimate gradients
        # This avoids further access to volume memory after tri-linear interpolation.
        if slice_behind is None:
            slice_behind = interpolated_slices[0]
        if slice_current is None:
            slice_current = interpolated_slices[0]
        slice_ahead = interpolated_slices[-1]

        gradient = estimate_gradient(slice_behind, slice_current, slice_ahead)

        # 6. Shading and classification
        sample_values = classify_and_shade(
            slice_ahead, gradient, view_params.transfer_function
        )

        # 7. Compositing
        composite_image = composite_samples(
            sample_values, view_params.compositing_mode
        )

        # 8. Projection Handling
        if view_params.projection_type == 'perspective':
            # Scale and average larger neighborhoods for perspective
            # Use additional interpolation stages for box-filtering
            composite_image = apply_perspective_scaling_and_filtering(
                composite_image, slice_idx, view_params, num_interpolation_stages
            )

        # Update buffers for next iteration
        slice_behind = slice_current
        slice_current = slice_ahead

    # Final warping for parallel projection
    if view_params.projection_type == 'parallel':
        final_image = warp_base_plane_to_viewing_plane(
            composite_image, view_params.transformation_matrix
        )
    else:
        final_image = composite_image

    return final_image

def get_major_viewing_axis(direction):
    # Returns the index (0, 1, or 2) of the axis with the largest absolute component
    return max(range(3), key=lambda i: abs(direction[i]))

def build_lookup_table(view_params):
    # Pre-computes resampling weights based on viewing parameters
    # Uses a lookup-table based ray-casting technique to reduce computation of resampling weights [S1]
    # Returns a dictionary mapping coordinate offsets to weights
    # Not given in the sources.
    return {}

def create_empty_image(resolution):
    # Returns a 2D list initialized to zero
    return [[0.0 for _ in range(resolution[0])] for _ in range(resolution[1])]

def tri_linear_interpolate(slice_a, slice_b, t, view_params, lookup_table):
    # Performs accurate 3D resampling using tri-linear interpolation
    # based on orthogonal voxel neighborhoods between data slices [S1].
    # t is the interpolation factor between 0 and 1.
    # Uses lookup-table based ray-casting technique to reduce computation of resampling weights [S1].
    # Returns a 2D interpolated slice.
    rows, cols = len(slice_a), len(slice_a[0])
    result = [[0.0] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            result[r][c] = slice_a[r][c] * (1 - t) + slice_b[r][c] * t
    return result

def estimate_gradient(slice_behind, slice_current, slice_ahead):
    # Estimates gradients on each sample position using interpolated samples
    # from the ahead, behind, and current (ABC) slices [S1].
    # This avoids further access to volume memory after tri-linear interpolation [S1].
    # Returns a 2D gradient field.
    rows, cols = len(slice_current), len(slice_current[0])
    gradient = [[0.0] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            gradient[r][c] = (slice_ahead[r][c] - slice_behind[r][c]) / 2.0
    return gradient

def classify_and_shade(interpolated_slice, gradient, transfer_function):
    # Performs shading and classification using the estimated gradients [S1].
    # Returns sample values with opacity and color.
    rows, cols = len(interpolated_slice), len(interpolated_slice[0])
    sample_values = [[None] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            sample_values[r][c] = transfer_function(interpolated_slice[r][c], gradient[r][c])
    return sample_values

def composite_samples(sample_values, compositing_mode):
    # Performs compositing of the samples [S1].
    # Returns the composited image buffer.
    rows, cols = len(sample_values), len(sample_values[0])
    image = [[0.0] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            val = sample_values[r][c]
            if val is not None:
                image[r][c] += val.get('color', 0.0) * val.get('opacity', 0.0)
    return image

def apply_perspective_scaling_and_filtering(image, slice_idx, view_params, num_stages):
    # Scales the slice according to the viewing transformation.
    # Implements averaging of larger neighborhoods using additional interpolation stages
    # that perform a simple box-filtering of slices [S1].
    # Uses three additional interpolation stages to handle the maximum box filter extent [S1].
    # Returns the filtered and scaled image.
    # Not given in the sources.
    return image

def warp_base_plane_to_viewing_plane(image, transformation_matrix):
    # Warps the distorted intermediate base-plane image onto the viewing plane
    # to produce the final image [S1].
    # Returns the final rendered image.
    # Not given in the sources.
    return image
```

**Parameters:**
*   **Field-of-View Angle ($\theta$):** Half of the field-of-view angle. For $\theta < 45^\circ$ (field-of-view less than $90^\circ$), the maximum extent of the box filter is 3 voxels [S1].

**Edge Cases and Pitfalls:**
*   **Perspective Projection Scaling:** Incorrect scaling of slices in perspective projection can lead to artifacts. The scaling must be consistent with the viewing transformation [S1].
*   **Box Filter Extent:** The maximum extent of the box filter for perspective projections is $1 + 2 \tan \theta$ [S1]. If $\theta \ge 45^\circ$, more than three interpolation stages may be needed [S1].
*   **Gradient Estimation:** Accurate gradient estimation is crucial for shading and classification. Using interpolated samples from adjacent slices is preferred to avoid additional memory accesses [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** The algorithm accesses each voxel of the dataset exactly once per projection, which is efficient for memory bandwidth [S1].
*   **Performance:** The algorithm is designed for real-time volume rendering, as indicated by the Cube-4 architecture [S1].
*   **Strengths:** Efficient memory access pattern (each voxel accessed once), accurate 3D resampling, supports both parallel and perspective projections [S1].
*   **Limitations:** Requires careful handling of perspective projection scaling and filtering [S1]. The lookup table size may depend on the viewing parameters [S1].
*   **When to use:** When real-time volume rendering is required and memory bandwidth is a bottleneck. Suitable for both parallel and perspective projections [S1].
*   **When not to use:** If the field-of-view is very large ($\ge 90^\circ$), the increased number of interpolation stages for perspective projection may impact performance [S1].

## Background
*   **Origin:** The slice-parallel approach was presented as a fully pipelined version of slice-parallel ray-casting that accesses each voxel of the dataset exactly once per projection [S1]. It builds on preliminary proposals towards beam-parallel raycasting architectures [S1].
*   **History:** Slice-parallel algorithms have been used in various forms by other researchers. Reynolds et al. and Lacroute and Levoy use a shear-warp factorization of the viewing transformation to project the volume in a slice-parallel fashion onto the base-plane [S1]. Cameron and Underill and Schröder and Stoll have used slice-parallel approaches on massive datasets [S1]. The lookup-table based ray-casting technique was first introduced by Yagel and Kaufman and used in the Cube-3 architecture [S1].
*   **Usage:** Used in scalable architectures for real-time volume rendering, such as the Cube-4 architecture [S1].

## Sources
[S1] Cube-4 a scalable architecture for real-time volume rendering, https://scispace.com/pdf/cube-4-a-scalable-architecture-for-real-time-volume-zjw30r9gcs.pdf, fetched 2026-12-26

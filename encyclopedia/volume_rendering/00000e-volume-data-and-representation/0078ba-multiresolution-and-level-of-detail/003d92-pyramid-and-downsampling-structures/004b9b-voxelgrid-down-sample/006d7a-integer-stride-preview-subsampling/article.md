# Integer-Stride Preview Subsampling

Also called: integer-stride sampling, nearest-neighbour voxel subsampling

## Overview
Integer-Stride Preview Subsampling generates low-resolution volume previews by subsampling the source volume using integer strides along each axis (Z, Y, X) [S1, unofficial]. It preserves exact original physical voxel positions by adjusting spacing while keeping origin and direction unchanged, making it suitable for navigation and rapid overview rather than diagnostic quality [S1, unofficial]. It differs from diagnostic resampling methods like trilinear or cubic interpolation by using nearest-neighbour subsampling, which is faster but not diagnostic-quality [S1, unofficial].

## How it works
**Inputs:** Source volume voxels (array), source geometry (shape, spacing, origin, direction), and a target `max_dimension` parameter [S1, unofficial].
**Outputs:** A `PreparedVolume` object containing the subsampled voxel array and updated geometry [S1, unofficial].

**Data Structures:**
*   `PreparedVolume`:
    *   `voxels`: array, `float32`, C-contiguous, shape `(Z, Y, X)`.
    *   `geometry`: `VolumeGeometry` object containing:
        *   `shape_zyx`: tuple of integers.
        *   `spacing_xyz_mm`: tuple of floats.
        *   `origin_lps`: tuple of floats.
        *   `direction_lps`: tuple of floats or matrix.
    *   `level`: integer (pyramid level index).
    *   `is_preview`: boolean.
    *   `source_shape_zyx`: tuple (original source dimensions).
    *   `stride_zyx`: tuple (subsampling strides).

**Steps:**
1.  **Calculate Strides:** For each axis $a \in \{Z, Y, X\}$, compute the stride $s_a$ based on the source dimension size $N_a$ and the target `max_dimension` $M$:
    $$ s_a = \max\left(1, \left\lceil \frac{N_a}{M} \right\rceil \right) $$
    [S1, unofficial]
2.  **Calculate New Shape:** Compute the preview dimensions using integer division:
    $$ N'_a = \left\lfloor \frac{N_a - 1}{s_a} \right\rfloor + 1 $$
    [S1, unofficial]
3.  **Extract Voxels:** Sample the voxels using slice notation with the calculated strides:
    $$ V_{preview} = V_{source}[::s_z, ::s_y, ::s_x] $$
    [S1, unofficial]
4.  **Ensure Contiguity:** Convert the result to a contiguous array in memory using `np.ascontiguousarray()` [S1, unofficial].
5.  **Handle Memory Sharing:** If the contiguous array shares memory with the source (which occurs when the stride is 1 in all directions), create a deep copy to ensure separation [S1, unofficial].
6.  **Mark Write-Only:** Set the preview pixel buffer to write-only (read-only for the application) using `setflags(write=False)` [S1, unofficial].
7.  **Update Geometry:** Keep the original `origin_lps` and `direction_lps`, but multiply the original `spacing_xyz_mm` by the respective strides ($s_x, s_y, s_z$) [S1, unofficial].

**Parameters:**
*   `max_dimension`: The maximum allowed dimension size for any axis of the preview volume [S1, unofficial]. Typical values are derived from `DEFAULT_PREVIEW_DIMENSIONS` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Stride 1:** If the stride is 1 in every direction, slicing returns a view that shares memory with the original buffer [S1, unofficial]. This must be detected and handled by forcing a copy to avoid unintended side effects on the source data [S1, unofficial].
*   **Precision:** The method uses nearest-neighbour sampling, which is fast but does not preserve intensity averages, making it unsuitable for diagnostic tasks where intensity accuracy is critical [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def build_preview_volume(source_voxels, source_shape, source_spacing, source_origin, source_direction, max_dimension):
    # 1. Calculate strides
    strides = []
    for size in source_shape:
        s = max(1, (size + max_dimension - 1) // max_dimension)
        strides.append(s)
    z_step, y_step, x_step = strides

    # 2. Calculate new shape
    new_shape = []
    for size, s in zip(source_shape, strides):
        new_size = (size - 1) // s + 1
        new_shape.append(new_size)
    new_z, new_y, new_x = new_shape

    # 3. Extract voxels
    preview_voxels = source_voxels[::z_step, ::y_step, ::x_step]

    # 4. Ensure contiguity
    preview_voxels = np.ascontiguousarray(preview_voxels)

    # 5. Handle memory sharing (stride 1 case)
    if np.shares_memory(preview_voxels, source_voxels):
        preview_voxels = preview_voxels.copy()

    # 6. Mark write-only
    preview_voxels.flags.writeable = False

    # 7. Update geometry
    new_spacing = tuple(sp * s for sp, s in zip(source_spacing, strides))
    new_origin = source_origin
    new_direction = source_direction

    return {
        "voxels": preview_voxels,
        "geometry": {
            "shape_zyx": (new_z, new_y, new_x),
            "spacing_xyz_mm": new_spacing,
            "origin_lps": new_origin,
            "direction_lps": new_direction
        },
        "level": 0,
        "is_preview": True,
        "source_shape_zyx": source_shape,
        "stride_zyx": strides
    }
```

## Subtopics

### Preview Pyramid Generation
A method to generate a hierarchy of low-resolution volume levels from a full-resolution volume [S1, unofficial]. It differs from single-level subsampling by producing independent contiguous previews for various `max_dimension` limits, enabling rapid level-of-detail navigation [S1, unofficial]. Choose it when the application requires multiple resolution tiers for interactive zooming or thumbnail generation without recomputing strides each time [S1, unofficial]. Builds on [Integer-Stride Preview Subsampling](integer-stride-preview-subsampling.md).

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Preserves physical position (origin/direction) while reducing data size; very low computational overhead [S1, unofficial].
*   **Limitations:** Not diagnostic quality; loses intensity information (nearest-neighbour); may produce aliasing artifacts if strides are large [S1, unofficial].
*   **When to use:** Rapid overview, navigation, thumbnail generation [S1, unofficial].
*   **When not to use:** Diagnostic analysis, quantitative measurements requiring intensity accuracy [S1, unofficial].

## Background
Originating from the implementation details of the Sinus 3D Viewer Pro project, this method is part of a broader strategy for handling large medical volumes efficiently [S1, unofficial]. It is designed to support user interfaces that require quick access to volume data without the latency of full-resolution rendering or complex resampling [S1, unofficial].

## Sources
[S1] sarfrazkhan66003/sinus-3d-viewer-pro, https://github.com/sarfrazkhan66003/sinus-3d-viewer-pro, fetched 2026-10-26 (unofficial)

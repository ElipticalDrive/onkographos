# Three-faced Image Filter

Also called: Mid-plane Slicing, Orthogonal Slice Display, Orthogonal Slice Visualization, Slice Extraction

## Overview
The Three-faced Image Filter extracts and renders three orthogonal 2D cross-sections (xy, xz, and yz planes) from a 3D scalar volume array simultaneously [S1, unofficial][S3]. It provides a simultaneous view of internal volume structure without requiring full 3D raycasting [S3]. It differs from single-slice methods by displaying all three cross-sections at once [S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume represented as a 1D array of length $size^3$ with values in $[0, 255]$ [S1, unofficial].
*   **Outputs:** Three 2D images (RGBA) corresponding to the xy, xz, and yz planes [S1, unofficial].

**Data Structures:**
*   **Volume Array:** 1D array of length $size^3$ [S1, unofficial].
*   **Parameters:**
    *   `size`: The dimension of the cubic volume [S1, unofficial].
    *   `mid`: The fixed slice index, calculated as `floor(size / 2)` [S1, unofficial].
    *   `colorLevel`: Brightness/center of the display window applied to all slices [S2, unofficial].
    *   `colorWindow`: Contrast/width of the display window applied to all slices [S2, unofficial].
    *   `offset`: The distance between the projected image and the volume [S3].

**Steps:**
1.  Compute `mid = floor(size / 2)` [S1, unofficial].
2.  For each plane (xy, xz, yz), iterate $a$ from $0$ to $size-1$ and $b$ from $0$ to $size-1$ [S1, unofficial].
3.  Compute the 1D index in the volume array:
    *   **xy plane:** $index = a \cdot size^2 + b \cdot size + mid$ [S1, unofficial].
    *   **xz plane:** $index = a \cdot size^2 + mid \cdot size + b$ [S1, unofficial].
    *   **yz plane:** $index = mid \cdot size^2 + a \cdot size + b$ [S1, unofficial].
4.  Retrieve the scalar value $v$ at $index$ [S1, unofficial].
5.  Normalize the value to $[0, 1]$ via $v_{norm} = v / 255$ [S1, unofficial].
6.  Apply a color ramp to $v_{norm}$ to determine RGBA components [S1, unofficial].
7.  Write the RGBA data to the output image buffer at pixel offset $(b \cdot size + a) \cdot 4$ [S1, unofficial].
8.  Instantiate three slice actors and add them to the renderer [S2, unofficial].
9.  On `colorLevel` input change, update the `colorLevel` property for all three slice actors and trigger a render [S2, unofficial].
10. On `colorWindow` input change, update the `colorWindow` property for all three slice actors and trigger a render [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def three_faced_image_filter(volume_array, size, color_level, color_window):
    """
    Extracts and renders three orthogonal mid-plane slices.
    
    Args:
        volume_array: 1D list/array of length size^3, values in [0, 255].
        size: Integer dimension of the cubic volume.
        color_level: Float, brightness center.
        color_window: Float, contrast width.
        
    Returns:
        dict: Three 2D RGBA arrays for 'xy', 'xz', 'yz' planes.
    """
    mid = size // 2
    slices = {'xy': [], 'xz': [], 'yz': []}
    for plane in slices:
        slices[plane] = [[(0, 0, 0, 0) for _ in range(size)] for _ in range(size)]
        
    for a in range(size):
        for b in range(size):
            idx_xy = a * (size ** 2) + b * size + mid
            idx_xz = a * (size ** 2) + mid * size + b
            idx_yz = mid * (size ** 2) + a * size + b
            
            val_xy = volume_array[idx_xy]
            val_xz = volume_array[idx_xz]
            val_yz = volume_array[idx_yz]
            
            norm_xy = val_xy / 255.0
            norm_xz = val_xz / 255.0
            norm_yz = val_yz / 255.0
            
            # Standard grayscale-to-RGBA mapping [G]
            rgba_xy = (int(norm_xy * 255), int(norm_xy * 255), int(norm_xy * 255), 255)
            rgba_xz = (int(norm_xz * 255), int(norm_xz * 255), int(norm_xz * 255), 255)
            rgba_yz = (int(norm_yz * 255), int(norm_yz * 255), int(norm_yz * 255), 255)
            
            slices['xy'][a][b] = rgba_xy
            slices['xz'][a][b] = rgba_xz
            slices['yz'][a][b] = rgba_yz
            
    return slices
```

**Edge Cases and Pitfalls:**
*   **Interpolation:** Canvas scaling must disable interpolation to preserve sharp voxel boundaries: set `imageSmoothingEnabled = false` before drawing [S1, unofficial].
*   **Boundary Conditions:** The mid-plane index is fixed at `floor(size / 2)` [S1, unofficial].
*   **Color Mapping:** The color level and window must be applied consistently across all three slices to maintain visual coherence [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method extracts three orthogonal cross-sections simultaneously [S3]. It is used in visualization contexts such as DICOM image viewers [S2, unofficial]. The technique is also referenced in scientific visualization tools like the DF3 Viewer [S3].

## Sources
[S1] dueyama/gray-scott-3d, https://github.com/dueyama/gray-scott-3d, fetched 2026-10-27 (unofficial)
[S2] abbas695/DICOM-image-viewer, https://github.com/abbas695/DICOM-image-viewer, fetched 2026-10-27 (unofficial)
[S3] DF3 Viewer Oosawa, https://qcganime.web.fc2.com/OOSAWA/MANUAL/FilterE.html, fetched 2026-10-29

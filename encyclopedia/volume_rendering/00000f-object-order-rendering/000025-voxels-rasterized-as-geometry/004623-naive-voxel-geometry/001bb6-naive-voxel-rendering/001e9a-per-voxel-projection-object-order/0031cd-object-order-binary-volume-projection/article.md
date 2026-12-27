# Object-order Binary Volume Projection

Also called: Back-to-Front Algorithm, Back-to-Front Object-Order Projection, Object space rendering, Object-order voxel projection with value-sorted array, Voxel space projection

## Overview
Object-order Binary Volume Projection is an early forward-mapping technique for rendering binary volumes, where voxels with a value of one are projected onto the image plane in back-to-front order to ensure correct occlusion without a Z-buffer [S1, S2, unofficial]. It differs from its sibling [Per-voxel Projection (Object-order)](1816-per-voxel-projection-object-order.md) by strictly restricting the input to binary data and relying on traversal order rather than a depth buffer to resolve visibility [S2, unofficial]. Unlike later object-order methods like splatting, it does not reconstruct continuous density functions or handle gray-scale values [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D binary volume grid $V$ of dimensions $D_x \times D_y \times D_z$, where $V(x,y,z) \in \{0, 1\}$ [S2, unofficial].
*   **Output:** A single image plane buffer storing depth values [S1, unofficial].

**Data Structures:**
*   **Volume Grid:** A 3D array indexed by $(x, y, z)$ storing binary values [S2, unofficial].
*   **Image Buffer:** A 2D array indexed by pixel coordinates $(u, v)$ storing the distance of the projected voxel from the image plane [S1, unofficial].

**Parameters:**
*   **Traversal Order:** Determined by the relative orientation of the data axes to the image plane; each axis is traversed in increasing or decreasing order to satisfy the back-to-front requirement [S1, S2, unofficial].
*   **Clipping Planes:** Optional axis-parallel clipping planes that restrict traversal to a smaller rectangular region within the full data set [S1, S2, unofficial].

**Steps:**
1.  **Initialize Buffers:** Clear the image buffer with background depth values [G].
2.  **Determine Traversal Order:** Analyze the camera orientation to determine if each axis ($x, y, z$) should be traversed in increasing or decreasing order [S2, unofficial].
3.  **Traverse and Project:** Iterate through the volume using three nested loops. For each voxel $(x, y, z)$:
    *   Project only voxels with a value of one [S1, S2, unofficial].
    *   If clipping planes are active, check if the voxel is within the valid range; if not, skip [S1, S2, unofficial].
    *   Project the voxel to the image plane to obtain pixel coordinates $(u, v)$ and distance $d$ [G].
    *   If $(u, v)$ is within the image bounds, overwrite the buffer at $(u, v)$ with $d$ [S1, unofficial].
4.  **Post-processing (Optional):** The generated depth image can be passed to a simple 2D discrete shader for further processing [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def object_order_binary_projection(volume, image, width, height, clip_bounds, dir_x, dir_y, dir_z):
    """
    volume: 3D array [Dx, Dy, Dz] with values 0 or 1
    image: 2D array [width, height] storing depth values
    clip_bounds: tuple (min_x, max_x, min_y, max_y, min_z, max_z) or None
    dir_x, dir_y, dir_z: +1 or -1 indicating traversal direction per axis
    """
    Dx, Dy, Dz = len(volume), len(volume[0]), len(volume[0][0])
    
    # Initialize image buffer with background depth [G]
    for u in range(width):
        for v in range(height):
            image[u][v] = float('inf')
            
    # Compute loop bounds for each axis based on direction
    x_start = 0 if dir_x > 0 else Dx - 1
    x_stop = Dx if dir_x > 0 else -1
    y_start = 0 if dir_y > 0 else Dy - 1
    y_stop = Dy if dir_y > 0 else -1
    z_start = 0 if dir_z > 0 else Dz - 1
    z_stop = Dz if dir_z > 0 else -1
    
    # Nested loops traverse in back-to-front order [S1, S2, unofficial]
    for z in range(z_start, z_stop, dir_z):
        for y in range(y_start, y_stop, dir_y):
            for x in range(x_start, x_stop, dir_x):
                if volume[x][y][z] != 1:
                    continue
                if clip_bounds is not None:
                    cx_min, cx_max, cy_min, cy_max, cz_min, cz_max = clip_bounds
                    if not (cx_min <= x < cx_max and cy_min <= y < cy_max and cz_min <= z < cz_max):
                        continue
                # Project voxel (x,y,z) to pixel coordinates (u,v) and distance d from image plane [G]
                u, v, d = x, y, z  # Replace with actual projection transform
                if 0 <= u < width and 0 <= v < height:
                    image[u][v] = d
```

**Edge Cases and Pitfalls:**
*   **Arbitrary Order:** If voxels are projected in arbitrary order, the last projected voxel overwrites earlier ones, causing incorrect occlusion where closer voxels might be hidden by farther ones [S2, unofficial].
*   **Precision:** Floating-point precision in projection calculations may cause gaps or overlaps in the image, especially at high resolutions or oblique angles [G].
*   **Clipping:** Clipping planes parallel to the image plane are implemented by modifying loop bounds; incorrect bounds can lead to artifacts or missing data [S1, S2, unofficial].
*   **Degenerate Orientations:** A zero direction component (volume axis parallel to the image plane) results in an empty traversal range and must be handled explicitly [G].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of voxels in the volume, as each voxel is processed once [S1, S2, unofficial].
*   **Memory Requirements:** Requires storage for the volume grid and a single $W \times H$ image plane buffer [S1, unofficial].
*   **Performance:** Efficient for binary volumes due to simple traversal and projection; performance degrades if the volume is sparse and the traversal overhead is high relative to the number of projected voxels [G].
*   **Strengths:** Simple implementation; no Z-buffer required; easy to generate depth images; supports axis-parallel clipping via loop bounds [S1, S2, unofficial].
*   **Limitations:** Restricted to binary volumes [S1, S2, unofficial].
*   **When to Use:** When rendering binary volumes (e.g., segmented medical data) and simplicity is prioritized over visual fidelity or flexibility [S1, S2, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
Object-order Binary Volume Projection was one of the first object-order methods for volume rendering, developed in the early days of the field [S1, unofficial]. It was designed to render binary volumes, such as those derived from medical imaging, by projecting voxels in back-to-front order [S1, S2, unofficial]. The method is described in foundational texts on volume visualization, including Kaufman's "Volume Visualization: Principles and Advances" [S2, unofficial] and various dissertations on interactive volume rendering [S1, unofficial]. It serves as a precursor to more sophisticated object-order techniques like splatting [S1, unofficial].

## Sources
[S1] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
[S2] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)

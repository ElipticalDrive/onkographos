# Oblique Slice Pixelization

Also called: Cutting-plane pixelization, Oblique slice rendering

## Overview
Oblique slice pixelization generates 2D images from 3D simulation data by projecting data points onto an arbitrarily oriented image plane [S1]. It ensures correct cell placement by checking for intersection with the image plane rather than assuming axis-aligned alignment [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of data points with world coordinates $(x, y, z)$ and dimensions $(dx, dy, dz)$, and an image plane defined by its orientation (rotation matrix) and bounds [S1].
*   **Output:** A 2D image buffer where each pixel contains the data value of an intersecting cell [S1].

**Data Structures:**
*   **Image Buffer:** A 2D array of pixels with coordinates $(x_i, y_i)$ [S1].
*   **Rotation Matrix:** A $3 \times 3$ matrix $R$ that transforms world coordinates to image plane coordinates, with inverse $R^{-1}$ transforming image coordinates back to world space [S1].
*   **Cell Data:** Each cell is defined by its center $(x, y, z)$ and dimensions $(dx, dy, dz)$ [S1].

**Steps:**
1.  **Calculate Diagonal Distance:** For each data point, compute the maximum distance $d$ from its center to any corner of its bounding box:
    $$ d = \sqrt{dx^2 + dy^2 + dz^2} $$
2.  **Candidate Selection:** Project the data point to the image plane to obtain coordinates $(x_p, y_p)$ [S1]. Identify pixels where the bounding box $(x_p \pm d, y_p \pm d)$ overlaps with the image bounds [S1].
3.  **Inverse Rotation:** For each candidate pixel at image coordinates $(x_i, y_i)$, construct the 3D point $(x_i, y_i, 0)$ on the image plane and rotate it back to world coordinates $(x', y', z')$ using $R^{-1}$ [S1].
4.  **Intersection Check:** Compare $(x', y', z')$ against the data point's center $(x, y, z)$ and dimensions $(dx, dy, dz)$ [S1]. Deposit the data value into the image buffer pixel if all three conditions are satisfied:
    $$ |x - x'| < dx $$
    $$ |y - y'| < dy $$
    $$ |z - z'| < dz $$
    The source uses strict inequality for the intersection check [S1].

**Parameters:**
*   **Efficiency Factor:** Used in octree patch coalescing (e.g., RAMSES support), typically set to $0.2$ [S1]. It defines the threshold where the ratio of finest cells in a region to the total number of cells in that region stops recursive cutting [S1].

**Pitfalls:**
*   **Antialiasing:** The strict intersection-based inclusion and complicated pixelization procedure make antialiasing non-trivial and computationally expensive [S1]. Standard implementations (e.g., in the `yt` toolkit) do not perform antialiasing of cutting-plane images [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def oblique_slice_pixelization(data_points, R, R_inv, width, height):
    """
    data_points: list of dicts with keys 'x', 'y', 'z', 'dx', 'dy', 'dz', 'value'
    R: 3x3 list of lists representing the rotation matrix (world -> image plane)
    R_inv: 3x3 list of lists representing the inverse rotation matrix (image plane -> world)
    width, height: integer dimensions of the image buffer
    Returns: 2D list (height x width) initialized to None
    """
    buffer = [[None for _ in range(width)] for _ in range(height)]

    for pt in data_points:
        # Step 1: Calculate diagonal distance
        d = math.sqrt(pt['dx']**2 + pt['dy']**2 + pt['dz']**2)

        # Project point to image plane to get (xp, yp)
        # R transforms world coordinates to image plane coordinates
        xp = R[0][0]*pt['x'] + R[0][1]*pt['y'] + R[0][2]*pt['z']
        yp = R[1][0]*pt['x'] + R[1][1]*pt['y'] + R[1][2]*pt['z']

        # Step 2: Candidate Selection
        min_x = max(0, math.floor(xp - d))
        max_x = min(width - 1, math.ceil(xp + d))
        min_y = max(0, math.floor(yp - d))
        max_y = min(height - 1, math.ceil(yp + d))

        for yi in range(min_y, max_y + 1):
            for xi in range(min_x, max_x + 1):
                # Step 3: Inverse Rotation
                # Rotate image buffer coordinates (xi, yi, 0) back to world
                x_prime = R_inv[0][0]*xi + R_inv[0][1]*yi + R_inv[0][2]*0
                y_prime = R_inv[1][0]*xi + R_inv[1][1]*yi + R_inv[1][2]*0
                z_prime = R_inv[2][0]*xi + R_inv[2][1]*yi + R_inv[2][2]*0

                # Step 4: Intersection Check
                if (abs(pt['x'] - x_prime) < pt['dx'] and
                    abs(pt['y'] - y_prime) < pt['dy'] and
                    abs(pt['z'] - z_prime) < pt['dz']):
                    buffer[yi][xi] = pt['value']
    return buffer
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The method iterates over data points and potentially intersecting pixels, performing bounding box checks and per-pixel inverse rotations [S1].
*   **Memory Complexity:** Not given in the sources. Requires storage for the image buffer and the input data points [S1].
*   **Strengths:** Correctly handles arbitrary plane orientations; allows trivial overlay of in-plane velocity vectors using the same transformation and pixelization process [S1].
*   **Limitations:** Antialiasing is non-trivial and computationally expensive due to the complicated pixelization procedure and strict intersection-based inclusion [S1].
*   **When to use:** Visualizing oblique slices through structured grid simulation data where exact cell inclusion is required and antialiasing is not critical [S1].

## Background
The method was described in the context of the `yt` toolkit, a multi-code analysis toolkit for astrophysical simulation data [S1]. It was developed to handle visualization of data from codes like RAMSES, which use adaptive mesh refinement [S1]. The technique allows creation of cutting-plane images where the plane normal can be aligned with physical vectors, such as the angular momentum vector of a star-forming region [S1]. The specific pixelization routine was necessary because standard methods assumed axis-aligned planes [S1].

## Sources
[S1] YT: A Multi-Code Analysis Toolkit for Astrophysical Simulation Data, https://digital.library.unt.edu/ark:/67531/metadc834104/?q=fluid simulation volume rendering, fetched 2026-10-28

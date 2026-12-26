# Curvature-Constrained 2D Gradient Estimation

Also called: Curvature-Constrained Normal Estimation

## Overview
Curvature-Constrained 2D Gradient Estimation refines standard 2D gradient estimation by restricting normal computation to pixels within the same continuous curvature region, preventing the blurring of sharp features across disjoint object boundaries [S1, book]. Unlike standard 2D gradient estimation, which computes normals from depth values that may represent disjoint regions in the volume, this method ensures that edges remain sharp by avoiding the blending of gradients across discontinuities [S1, book][S2, unofficial]. It builds on [2D Gradient Estimation for Shading](10739-2d-gradient-estimation-for-shading.md) by adding a context-aware filtering step before gradient calculation [G].

## How it works
**Inputs and Outputs:**
- Input: A depth image $Z$ (distance from view plane to surface), target pixel $p=(x_p, y_p)$, finite difference step sizes $\Delta x, \Delta y$, and a user-defined neighborhood radius [S1, book][S2, unofficial].
- Output: A surface normal vector $\vec{n}$ for pixel $p$ [G].

**Data Structures:**
- Depth image $Z$: A 2D array of floating-point values representing depth at each pixel coordinate [S1, book].
- Valid neighbor set: A list of pixel coordinates within the neighborhood radius that satisfy the context condition [S2, unofficial].

**Steps:**
1. Locate regions of continuous curvature in the depth image by evaluating local depth and derivative similarity [S1, book].
2. For a target pixel $p$, identify all pixels within the user-defined neighborhood that belong to the same context as $p$ [S2, unofficial].
3. Estimate the gradient components using only the valid neighbors. If standard central differences would cross a discontinuity, switch to off-centered differences (forward or backward) to stay within the continuous curvature region [S1, book].
4. Normalize the resulting gradient vector to obtain the surface normal [G].

**Formulas:**
- Forward difference for x-component: $\frac{\partial Z}{\partial x} \simeq \frac{Z(x_p + \Delta x, y_p) - Z(x_p, y_p)}{\Delta x}$ [S1, book]
- Backward difference for x-component: $\frac{\partial Z}{\partial x} \simeq \frac{Z(x_p, y_p) - Z(x_p - \Delta x, y_p)}{\Delta x}$ [S1, book]
- Symbols: $Z(x, y)$ is the depth value at pixel $(x, y)$; $\Delta x, \Delta y$ are the finite difference step sizes; $x_p, y_p$ are the coordinates of the target pixel [S1, book].

**Parameters:**
- $\Delta x, \Delta y$: Step sizes for finite differences. These may be reduced to prevent blurring across sharp features [S1, book].
- Neighborhood radius: User-defined spatial extent for context checking [S2, unofficial].

**Edge Cases and Pitfalls:**
- Disjoint boundaries: Standard central differences may blend across object edges if not constrained by curvature context [S1, book].
- Derivative discontinuities: The first derivative of depth varies significantly across edges, requiring careful context thresholding [S2, unofficial].
- Image borders: Pixels near boundaries lack full neighborhoods; off-centered differences or reduced $\Delta x/\Delta y$ handle these cases [S1, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def curvature_constrained_gradient(depth, p, dx, dy, radius):
    px, py = p
    z0 = depth[px, py]
    # Local derivatives for context check
    dz0_dx = (depth[px + 1, py] - depth[px - 1, py]) / (2 * dx)
    dz0_dy = (depth[px, py + 1] - depth[px, py - 1]) / (2 * dy)

    valid = []
    for ox in range(-radius, radius + 1):
        for oy in range(-radius, radius + 1):
            if ox == 0 and oy == 0: continue
            qx, qy = px + ox, py + oy
            if not (0 <= qx < depth.shape[0] and 0 <= qy < depth.shape[1]): continue
            zq = depth[qx, qy]
            dzq_dx = (depth[qx + 1, qy] - depth[qx - 1, qy]) / (2 * dx)
            dzq_dy = (depth[qx, qy + 1] - depth[qx, qy - 1]) / (2 * dy)
            # Context check: depth and first derivatives do not greatly differ
            if abs(z0 - zq) < 0.1 and abs(dz0_dx - dzq_dx) < 0.1 and abs(dz0_dy - dzq_dy) < 0.1:
                valid.append((qx, qy))

    gx, gy = 0.0, 0.0
    for qx, qy in valid:
        if qx > px:
            gx += (depth[qx, qy] - z0) / (qx - px)
        elif qx < px:
            gx += (z0 - depth[qx, qy]) / (px - qx)
        if qy > py:
            gy += (depth[qx, qy] - z0) / (qy - py)
        elif qy < py:
            gy += (z0 - depth[qx, qy]) / (py - qy)

    return normalize((-gx, -gy, 1.0))
```

## Subtopics

### Context Sensitive Normal Estimation
A method to provide more accurate normal estimations by detecting image discontinuities and restricting gradient estimation to pixels within the same 'context' as the target pixel [S2, unofficial]. Two pixels are considered to be in the same context if their depth values and the first derivative of the depth at these locations do not greatly differ [S2, unofficial]. The gradient vector at pixel $p$ is estimated by considering only those pixels within a user-defined neighborhood that belong to the same context as $p$ [S2, unofficial]. This ensures that sharp object edges and slope changes are not smoothed out, unlike standard gradient shading which might blend across discontinuities [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time complexity: Not given in the sources. Generally faster than 3D gradient estimation [S1, book].
- Memory complexity: Requires storage for the depth image and potentially intermediate derivative values for context checking [S2, unofficial].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Not given in the sources.

**Strengths and Limitations:**
- Strengths: Prevents blurring of sharp features, maintains edge sharpness, allows quick lighting and surface property changes without requiring recomputation of the depth image [S1, book][S2, unofficial].
- Limitations: Less accurate than 3D gradient estimation [S1, book].

**When to Use:**
- Use when sharp object edges must be preserved and quick lighting/surface property changes are needed without recomputing the depth image [S1, book].

**When Not to Use:**
- Do not use when shading effects are required at many locations within the volume for each pixel (e.g., compositing), as 3D gradient estimation is more suitable [S1, book].

## Background
Curvature-Constrained 2D Gradient Estimation was developed to address the issue of normal blurring across disjoint regions in volume rendering [S1, book]. It builds on earlier work in 2D gradient estimation and context-sensitive normal estimation [S2, unofficial]. The method is particularly useful in applications where sharp features must be preserved without the computational cost of 3D gradient estimation [S1, book].

## Sources
[S1] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S2] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)

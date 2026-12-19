# Coordinate System Conversion

Also called: View Volume to Omniview Mapping, World-to-Display Coordinate Mapping

## Overview
This method maps world coordinates (used for a view volume) to display coordinates (used for an Omniview or swept-volume display) based on user-controlled center, radius, and z-range parameters [S1, unofficial][S2]. It solves the translation of geometric data from a standard Cartesian space into a display-specific coordinate system that may involve cylindrical transformations or non-uniform scaling [S1, unofficial][S2]. It differs from its siblings by explicitly handling the mapping of view volume bounds to display volume bounds, often involving a transition from Cartesian to cylindrical coordinates for swept-volume displays [S2], whereas [Adaptive Coordinate Conversion](6876-adaptive-coordinate-conversion.md) focuses on resolution adaptation, [Sliced Volume Coordinate Mapping](8287-sliced-volume-coordinate-mapping.md) on slice-based indexing, [Metric Coordinate Conversion](12960-metric-coordinate-conversion.md) on physical units, and [Coordinate Alignment](14251-coordinate-alignment.md) on axis orientation [S1, unofficial].

## How it works
**Inputs:**
*   World coordinates $(x, y, z)$ and associated attributes (e.g., color $r, g, b$) [S1, unofficial][S2].
*   User-defined view volume parameters:
    *   Center $(x_{center}, y_{center})$ [S1, unofficial][S2].
    *   Radius $R_{view}$ [S1, unofficial].
    *   Minimum $z$ value $z_{min}$ and maximum $z$ value $z_{max}$ [S1, unofficial].
*   Display volume parameters:
    *   Display radius $R_{disp} = 1.0$ (in display coordinates) [S1, unofficial].
    *   Display height range $[0.0, 1.0]$ [S1, unofficial].

**Outputs:**
*   Display coordinates $(h, w, \theta)$ or $(x', y', z')$ and attributes [S1, unofficial][S2].
*   For swept-volume displays: System coordinates $(h, w, \theta, r, g, b)$ [S2].

**Data Structures:**
*   Input: Struct or tuple $(x, y, z, r, g, b)$ [S2].
*   Intermediate: Cylindrical coordinates $(\theta, \rho, z, r, g, b)$ [S2].
*   Output: Display coordinates $(h, w, \theta, r, g, b)$ or $(x', y', z', r, g, b)$ [S1, unofficial][S2].

**Steps:**
1.  **Centering:** Translate the input world coordinates so that the view volume center maps to the display volume center [S1, unofficial][S2].
    $$
    x' = x - x_{center}
    $$
    $$
    y' = y - y_{center}
    $$
    $$
    z' = z - z_{center} \quad \text{[S2]}
    $$
2.  **Radial Mapping (Cartesian to Cylindrical):** Convert the centered Cartesian coordinates to cylindrical coordinates [S2].
    $$
    \rho = \sqrt{x'^2 + y'^2}
    $$
    $$
    \theta = \operatorname{atan2}(y', x')
    $$
    $$
    z_{cyl} = z' \quad \text{[S2]}
    $$
3.  **Radius Scaling:** Map the view volume radius to the display volume radius [S1, unofficial].
    $$
    \rho_{disp} = \rho \cdot \frac{R_{disp}}{R_{view}}
    $$
4.  **Z-Range Mapping:** Map the view volume z-range to the display volume z-range [S1, unofficial].
    $$
    h = \frac{z - z_{min}}{z_{max} - z_{min}}
    $$
5.  **Final Display Coordinates:**
    *   For Omniview/Display: $(x_{disp}, y_{disp}, z_{disp})$ derived from $\rho_{disp}$ and $\theta$, and $h$ [S1, unofficial].
    *   For Swept-Volume: $(h, w, \theta, r, g, b)$ where $w$ corresponds to the mapped radial distance [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def coordinate_system_conversion(x, y, z, r, g, b, x_center, y_center, z_center, r_view, z_min, z_max):
    # Step 1: Centering
    x_prime = x - x_center
    y_prime = y - y_center
    z_prime = z - z_center

    # Step 2: Cartesian to Cylindrical
    rho = math.sqrt(x_prime**2 + y_prime**2)
    theta = math.atan2(y_prime, x_prime)

    # Step 3: Radius Scaling
    # Display radius is 1.0 [S1, unofficial]
    r_disp = rho * (1.0 / r_view)

    # Step 4: Z-Range Mapping
    # Map z_min to 0.0 and z_max to 1.0 [S1, unofficial]
    h = (z - z_min) / (z_max - z_min)

    # Step 5: Final Display Coordinates
    w = r_disp
    return h, w, theta, r, g, b
```

**Edge Cases and Pitfalls:**
*   **Non-Equal Spacing:** World coordinates have equal linear spacing in $x, y, z$, but display coordinates have different spacing in $z$ compared to $x$ and $y$ (height $\neq$ radius) [S1, unofficial]. This causes perceptual difficulties when pitch or roll are non-zero [S1, unofficial].
*   **Perceived Size Change:** An object line segment $(0,0,0)$ to $(0,1,0)$ transformed by a rotation matrix (e.g., SIMNET) and mapped will appear to change size depending on the rotation matrix and the height-to-radius ratio [S1, unofficial].
*   **Perceived Pitch:** The user perceives the object to be larger as the pitch increases, even if the mapping is constant, because the height-to-radius ratio is not equal [S1, unofficial]. The perceived pitch of an object changes as the height-to-radius ratio changes (e.g., 1:2, 1:1, 5:1) [S1, unofficial].

## Subtopics

### [Coordinate System and Axis Swapping](15059-coordinate-system-and-axis-swapping.md)
Converts mesh data from a right-handed Cartesian system to a voxel grid layout by swapping axes ($x \leftrightarrow y$). It differs by performing a specific axis swap during voxelization rather than a post-hoc metadata adjustment.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per voxel/point for the transformation [S1, unofficial][S2].
*   **Memory Complexity:** $O(1)$ auxiliary space per point [S1, unofficial][S2].
*   **Strengths:** Provides user control over the view volume mapping [S1, unofficial]. Suitable for swept-volume displays requiring cylindrical coordinate systems [S2].
*   **Limitations:** Non-uniform scaling in $z$ compared to $x, y$ causes perceptual distortions, particularly during rotation (pitch/roll) [S1, unofficial]. The perceived size and pitch of objects are dependent on the height-to-radius ratio [S1, unofficial].
*   **When to use:** When mapping world coordinates to a display system with a specific radius and height constraint, especially for swept-volume or Omniview displays [S1, unofficial][S2].
*   **When not to use:** When uniform scaling is required to preserve geometric perception during rotation [S1, unofficial].

## Background
The method originated in the context of 3-D display devices, specifically the Omniview display, where a user interface was needed to map world coordinates to display coordinates [S1, unofficial]. It was developed to allow users to control the center, height, and radius of the view volume [S1, unofficial]. The swept-volume variant was developed for improved 3D swept-volume volumetric displays, requiring conversion from Cartesian to cylindrical and then to system coordinates [S2].

## Sources
[S1] DTIC ADA258995: A User Interface to a True 3-D Display Device, https://archive.org/details/DTIC_ADA258995, fetched 2026-10-26 (unofficial)
[S2] PDF An Improved Design of 3D Swept-Volume Volumetric Display, https://jcomputers.us/vol9/jcp0901-34.pdf, fetched 2026-10-28

# EdgeEnhancementVolumeStyle
## Overview
EdgeEnhancementVolumeStyle is a non-composable render style that enhances structural edges in volume data by darkening voxels based on their geometric orientation relative to the view direction [S1, unofficial]. It differs from standard opacity mapping by using surface normals rather than just intensity to drive visual properties, specifically targeting voxels perpendicular to the camera to apply a highlight color while leaving parallel voxels unchanged [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** Base volume data (scalar field), surface normals (3D texture), view direction vector ($\vec{v}$) [S1, unofficial].
*   **Output:** Modified voxel color [S1, unofficial].
**Data Structures:**
*   **surfaceNormals:** An `X3DTexture3DNode` containing at least 3 components per voxel. Dimensions must match the source data. If missing or mismatched, the implementation interpolates or averages adjacent voxels to determine the normal [S1, unofficial]. If `surfaceNormals` is `NULL`, the implementation must generate them [S1, unofficial].
**Parameters:**
*   `contribution` (`SFFloat`): Default `0.2`, range `[0, 1]`. The source defines this parameter but does not specify how it modifies the color application [S1, unofficial].
*   `edgeColor` (`SFColorRGBA`): Default `0 0 0 1`. The color applied to enhanced edges [S1, unofficial].
*   `gradientThreshold` (`SFFloat`): Default `0.4`, range `[0, \pi/2]`. The minimum angle (in radians) between the surface normal and the view direction required for enhancement to apply [S1, unofficial].
*   `surfaceNormals` (`SFNode`): Default `NULL` [S1, unofficial].
**Algorithm:**
For each voxel $i$ with normal $\vec{n}_i$ and base color $C_i$:
1.  Compute the angle $\theta_i$ between the surface normal $\vec{n}_i$ and the view direction $\vec{v}$:
    $$ \theta_i = \arccos(\vec{n}_i \cdot \vec{v}) $$ [G]
    where $\vec{n}_i$ is the normalized surface normal for voxel $i$, and $\vec{v}$ is the normalized view direction vector.
2.  Check if $\theta_i > \text{gradientThreshold}$ [S1, unofficial].
3.  If $\theta_i > \text{gradientThreshold}$, colour the voxel by `edgeColor` [S1, unofficial].
4.  If $\theta_i \le \text{gradientThreshold}$, do not change the colour [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def apply_edge_enhancement(base_color, voxel_normal, view_direction, edge_color, gradient_threshold, contribution):
    # contribution is defined in the source but its exact effect on color blending is not specified.
    # [G] Normals and view direction must be normalized before use.
    dot = voxel_normal.x * view_direction.x + voxel_normal.y * view_direction.y + voxel_normal.z * view_direction.z
    # [G] Clamp dot product to [-1, 1] to avoid acos domain errors from floating-point inaccuracies.
    dot = max(-1.0, min(1.0, dot))
    angle = math.acos(dot)

    if angle > gradient_threshold:
        return edge_color
    else:
        return base_color
```
**Edge Cases and Pitfalls:**
*   **Missing Normals:** If `surfaceNormals` is `NULL`, the implementation must generate them. The generation method is not specified. [S1, unofficial]
*   **Precision:** The `acos` function requires clamping the dot product to $[-1, 1]$ to avoid domain errors from floating-point inaccuracies. [G]
*   **Degenerate Input:** If the view direction or normal is a zero vector, the angle is undefined. Normals must be normalized before use. [G]
## Subtopics

### [Enhancement Styles](22712-enhancement-styles.md)
A family of styles that modify volume appearance by computing surface normals and applying lighting or color mapping to emphasize structural features. They differ from standard opacity mapping by using geometric orientation (normals) rather than just intensity to drive visual properties, allowing for edge highlighting, stylized cartoon rendering, or physically-based shading.

## Operating characteristics
Time and memory complexity, measured performance, scaling, strengths, limitations, and usage guidelines are not given in the sources [S1, unofficial].
## Background
EdgeEnhancementVolumeStyle is part of the X3D standard for volume rendering, specifically defined in the amendment to X3D for medical image volume rendering [S1, unofficial].
## Sources
[S1] DTIC ADA469447: Development of an Amendment to X3D to Create a Standard Specification of Medical Image Volume Rendering, Segmentation, and Registration, https://archive.org/details/DTIC_ADA469447, fetched 2026-10-26 (unofficial)

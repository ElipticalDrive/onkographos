# Scene Stitching
## Overview
Scene Stitching concatenates multiple large-scale scenes by locally updating boundary blocks [S1]. It enables the creation of diverse driving environments by allowing object movement and dynamic object removal [S1]. Unlike sibling methods that adjust geometry or use transition cells, this approach aligns boundary point clouds and stitches learned feature descriptors to preserve texture and high-frequency details [S1].

## How it works
**Inputs:** Two scene segments, Scene 1 and Scene 2, represented by their point clouds $P_1, P_2$ and feature descriptors $D_1, D_2$ [S1]. $P_1$ contains coordinates $(x_1, y_1, z_1)$ at the boundary of Scene 1, and $P_2$ contains $(x_2, y_2, z_2)$ at the boundary of Scene 2 [S1].
**Outputs:** A concatenated scene with combined feature descriptors [S1].

**Data Structures:**
*   $P$: Point cloud, a list of 3D coordinates [S1].
*   $D$: Feature descriptor, a tensor representing the texture/appearance of the scene, learned by a rendering network [S1].

**Steps:**
1.  **Boundary Alignment:** Rotate point clouds $P_1$ and $P_2$ so that their boundary coordinate systems are aligned [S1].
2.  **Feature Stitching:** Stitch the feature descriptors $D_1$ and $D_2$ at the boundary to update the scene [S1]. The fusion module handles same-scale feature fusion and cross-scale fusion to learn missing points [S1].
3.  **Concatenation:** Form the new scene by concatenating the descriptors: $D_{\text{new}} = \text{concat}(D_1, D_2)$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scene_stitching(P1, D1, P2, D2):
    # Step 1: Rotate point clouds P1 and P2 so they are aligned on a coordinate system at the boundary.
    # [G] Compute and apply a rigid transformation to align the boundary coordinates.

    # Step 2: Stitch feature descriptors D1 and D2 at the boundary to update the scene.
    # The source describes a feature fusion module with two parts:
    # Part 1 fuses features at the same scale.
    # Part 2 learns missing points by fusing features at different scales.
    # The exact fusion algorithm is not given in the sources.

    # Step 3: Concatenate D1 and D2 to form the new scene.
    # The source explicitly states: "The new scene is concat(D1, D2)"
    D_new = D1 + D2  # Concatenate along the feature dimension
    return D_new
```

**Parameters:**
*   Perceptual Loss (VGG Loss): Used during the training of the rendering network to prevent smoothing of high-frequency details and encourage color preservation [S1].

**Edge Cases:**
*   Boundary Mismatch: If the coordinate systems are not properly aligned, the stitched features may exhibit discontinuities [G].
*   Missing Points: The method addresses missing points in neural descriptors via cross-scale feature fusion [S1].

## Subtopics

### [Append-only Merge](24127-append-only-merge.md)
Append-only Merge concatenates multiple scenes by appending transformed patch vertices to a base vertex list without modifying existing data. It integrates new geometric or photometric patches into an existing scene representation while preserving the integrity and immutability of the base scene's vertex data. Unlike methods requiring global optimization or re-meshing, this approach relies on strict byte-for-byte verification of the base data prefix to ensure consistency.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Enables local updates of large-scale scenes; preserves high-frequency details and color via perceptual loss; allows for dynamic object removal and scene diversity [S1].
*   **Limitations:** Relies on the quality of the learned feature descriptors; requires alignment of boundary coordinates [S1].
*   **When to use:** Not given in the sources [S1].
*   **When not to use:** Not given in the sources [S1].

## Background
The method was proposed to handle the scale of driving scenes by allowing local block updates and concatenation of multiple scenes, facilitating the creation of diverse training environments [S1].

## Sources
[S1] READ: Large-Scale Neural Scene Rendering for Autonomous Driving, https://doi.org/10.1609/aaai.v37i2.25238, fetched 2026-10-29

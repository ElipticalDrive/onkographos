# Scene Stitching


## Overview
Scene stitching concatenates multiple large-scale scenes by aligning them at boundaries and fusing feature descriptors [S1]. It creates diverse, large-scale environments from discrete blocks without full retraining [S1]. It operates in feature space rather than geometry, differing from [Multi-resolution MC with Vertex Adjustment](18444-multi-resolution-mc-with-vertex-adjustment.md) and [Transition Cell Stitching](23916-transition-cell-stitching.md) [S1].

## How it works
**Inputs:** Two scene blocks with point clouds $P_1, P_2$ and feature descriptors $D_1, D_2$ [S1].
**Outputs:** Concatenated scene with updated descriptors $D_{new}$ [S1].

**Data Structures:**
*   $P_i$ contains 3D coordinates $(x,y,z)$ [S1].
*   $D_i$ are vectors representing texture/appearance extracted by a neural rendering network [S1].

**Steps:**
1.  Identify boundary coordinates $(x_1, y_1, z_1)$ for Scene 1 and $(x_2, y_2, z_2)$ for Scene 2 [S1].
2.  Rotate $P_1$ and $P_2$ to align their boundary coordinate systems [S1].
3.  Fuse $D_1$ and $D_2$ at the boundary using a feature fusion module that combines features at the same scale for complementary information and at different scales to learn missing points [S1].
4.  Concatenate the descriptors: $D_{new} = \text{concat}(D_1, D_2)$ [S1].

**Loss Function:**
Perceptual loss prevents high-frequency smoothing and encourages color preservation [S1]. It is computed between the synthetic novel view $I_{\text{syn}}$ and ground truth image $I_{\text{GT}}$ [S1].

**Pitfalls:**
*   Incorrect rotation causes feature misalignment and boundary artifacts [S1].

## Subtopics

### [Append-only Merge](24127-append-only-merge.md)
Concatenates multiple scenes by appending transformed patch vertices to a base vertex list without modifying existing data. It preserves base vertex integrity and relies on byte-for-byte verification of the base data prefix to ensure consistency.

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Enables diverse driving scenes by moving or removing dynamic objects [S1].
*   **Strengths:** Allows local updates without full retraining; perceptual loss preserves high-frequency details [S1].
*   **Limitations:** Requires training a rendering network for descriptors; depends on accurate boundary alignment [S1].
*   **When to use:** Large-scale scene generation requiring seamless combination of discrete scenes [S1].
*   **When not to use:** Not given in the sources.

## Background
Proposed for large-scale neural scene rendering in autonomous driving to scale up environments by concatenating smaller scenes while maintaining visual quality [S1]. It adapts perceptual loss (Johnson, Alahi, and FeiFei 2016) to retain high-frequency details during stitching [S1].

## Sources
[S1] READ: Large-Scale Neural Scene Rendering for Autonomous Driving, https://doi.org/10.1609/aaai.v37i2.25238, fetched 2026-10-29

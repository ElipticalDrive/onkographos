# MLP Architecture for Local Deformation


## Overview
A neural network that takes local body pose and latent codes to predict residual transformations (translation, rotation) and shading for Gaussians [S1]. It refines the coarse motion provided by Linear Blend Skinning (LBS) to capture fine details like wrinkles [S1]. It sets itself apart from siblings by using per-Gaussian learnable latent features instead of spatial position as input, which leads to better performance [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Concatenation of the local body pose vector $\theta_t$ and per-Gaussian learnable latent features $l$ [S1]. The latent code $l$ identifies each primitive and encodes their local motion depending on the body pose [S1].
*   **Outputs:** Residual translation vector $t_{mlp}$, residual rotation quaternion $q_{mlp}$, and scaling factor $s$ [S1].

**Data Structures:**
*   **Hidden Layers:** 2 hidden layers, 64 neurons each, ReLU activations [S1].
*   **Output Heads:** 3 separate heads, each with 2 layers [S1].

**Steps:**
1.  Concatenate the local body pose vector $\theta_t$ with the per-Gaussian latent feature $l$ [S1].
2.  Pass the concatenated vector through 2 hidden layers with 64 neurons and ReLU activations [S1].
3.  Decode the hidden representation using 3 separate heads, each with 2 layers, to output:
    *   Translation vector $t_{mlp}$ [S1].
    *   Rotation quaternion $q_{mlp}$ [S1].
    *   Scaling factor $s$ [S1].
4.  Apply the residual transformation to the LBS output to obtain the final observed position $p_{obs}$ and orientation $q_{obs}$ [S1]:
    $$
    \mathbf {p}_{\text {obs}} = \mathbf {p}_{\text {lbs}} + (\mathbf {R}_{t}\mathbf {t}_{\text {mlp}})
    $$
    $$
    \mathbf {q}_{\text {obs}} = \mathbf {q}_{\text {mlp}} \circ \mathbf {q}_{\text {lbs}}
    $$
    where $\mathbf {R}_{t}$ is the rotation matrix derived from the LBS orientation $\mathbf {q}_{\text {lbs}}$ [S1]. The residual translation vector is defined in canonical space and rotated by the LBS orientation to enable generalization [S1].
5.  Multiply the RGB color of each Gaussian by the scaling factor $s \in [0, 2]$ to approximate ambient occlusion, then clip the result to $[0, 1]$ [S1].

**Parameters:**
*   Hidden layer size: 64 [S1].
*   Number of hidden layers: 2 [S1].
*   Output head layers: 2 per head [S1].
*   Scaling factor range: $[0, 2]$ [S1].

**Edge Cases and Pitfalls:**
*   The scaling factor $s$ must be clipped to $[0, 1]$ after multiplication with RGB color [S1].
*   Using position instead of latent codes leads to worse performance [S1].

## Subtopics

### D-MiSo
Uses Triangle Soup to control CoreGaussians (act like control points for general transformation) and Sub-Gaussians (contribute more to rendering and modification) [S2, unofficial]. Uses two MLPs to separately predict the general deformation of CoreGaussians and local deformation of the Sub-Gaussians attached to that CoreGaussian [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Originated in "Human Gaussian Splatting: Real-Time Rendering of Animatable Avatars" [S1]. It is used for real-time rendering of animatable avatars, specifically to capture fine details like wrinkles that LBS cannot represent [S1].

## Sources
[S1] Human Gaussian Splatting: Real-Time Rendering of Animatable Avatars, https://doi.org/10.1109/cvpr52733.2024.00081, fetched 2026-10-26
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)

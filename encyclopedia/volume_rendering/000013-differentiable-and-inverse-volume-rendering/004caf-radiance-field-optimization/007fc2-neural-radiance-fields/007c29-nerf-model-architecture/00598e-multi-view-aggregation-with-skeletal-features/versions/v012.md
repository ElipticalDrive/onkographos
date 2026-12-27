# Multi-view Aggregation with Skeletal Features

Also called: Multi-view aggregation of skeletal and query features

## Overview
This method integrates discrete skeletal geometry with continuous radiance field optimization by aggregating time-augmented skeletal features and pixel-aligned image features across multiple camera views [S1, unofficial]. It solves the problem of representing dynamic human performance in a NeRF by leveraging the structural priors of a parametric body model (SMPL) to guide feature retrieval, while using cross-attention to resolve view inconsistencies [S1, unofficial]. It differs from standard NeRF by explicitly modeling temporal skeletal dynamics and using a Transformer-based aggregation mechanism to fuse geometric (skeletal) and photometric (image) cues, whereas siblings like [SUDS](14964-suds.md) rely on dense voxelization and [Rip-NeRF](15532-rip-nerf.md) focuses on static geometry reconstruction [S1, unofficial].

## How it works
The method operates on a query 3D point $\mathbf{x} \in \mathbb{R}^3$ and a viewing direction $\mathbf{d} \in \mathbb{R}^3$ at a specific time $t$, given $C$ camera views.

**Inputs:**
*   Query point $\mathbf{x}$ in world space.
*   Viewing direction $\mathbf{d}$.
*   Time index $t$.
*   Camera parameters for $C$ views.
*   SMPL model parameters for time $t$ (to define skeletal vertex positions).
*   Image features $I_{c,t}$ for each view $c \in [1, C]$.

**Outputs:**
*   Density $\tilde{\sigma}_t(\mathbf{x})$.
*   Color $\tilde{\mathbf{r}}^g_{bt}(\mathbf{x})$.

**Data Structures:**
*   Skeletal features $s^0_{c,t}$: Retrieved via trilinear interpolation in SMPL space using a SparseConvNet [S1, unofficial].
*   Pixel-aligned features $p^x_{c,t}$: Retrieved by projecting $\mathbf{x}$ to 2D image coordinates in view $c$ and sampling from $I_{c,t}$ [S1, unofficial].
*   Keys $k(\cdot)$ and Values $v(\cdot)$: Learnable linear projection layers specific to the attention mechanism [S1, unofficial].

**Steps:**

1.  **Retrieve Skeletal Features:** For each view $c$, retrieve the time-augmented skeletal feature $s^0_{c,t}$ at location $\mathbf{x}$ via trilinear interpolation in the SMPL space using SparseConvNet [S1, unofficial].
2.  **Sample Pixel-Aligned Features:** For each view $c$, sample the pixel-aligned image feature $p^x_{c,t}$ by directly projecting $\mathbf{x}$ from $\mathbb{R}^3$ to $\mathbb{R}^2$ onto image $I_{c,t}$ [S1, unofficial].
3.  **Construct Attention Weights:** Compute the multi-view cross-attention weights $mv\_att^x \in \mathbb{R}^{C \times C}$ using the dot product between skeletal keys and pixel-aligned keys, scaled by dimension, followed by softmax along the second axis:
    $$ mv\_att^x = \psi \left( \frac{k(s^0_{1:C,t}) \cdot k(p^x_{1:C,t})^T}{\sqrt{d}} \right) $$
    where $\psi$ is the softmax operator, $d$ is the feature dimension, and $k(\cdot)$ denotes the key projection layer [S1, unofficial].
4.  **Compute View-wise Representation:** Calculate the view-wise representation $z^x_{1:C,t} \in \mathbb{R}^{C \times d}$ by combining the weighted pixel-aligned values and skeletal values:
    $$ z^x_{1:C,t} = mv\_att^x \cdot v(p^x_{1:C,t}) + v(s^0_{1:C,t}) $$
    where $v(\cdot)$ denotes the value projection layer [S1, unofficial].
5.  **Compute Meta Representation:** Compute the meta-time and meta-view representation $z^x_t \in \mathbb{R}^d$ by taking the mean of $z^x_{c,t}$ across all views $C$:
    $$ z^x_t = \frac{1}{C} \sum_{c=1}^{C} z^x_{c,t} $$
    [S1, unofficial].
6.  **Predict Density:** Compute the final density $\tilde{\sigma}_t(\mathbf{x})$ using a Multi-Layer Perceptron $MLP_\sigma$ with four linear layers applied to $z^x_t$:
    $$ \tilde{\sigma}_t(\mathbf{x}) = MLP_\sigma(z^x_t) $$
    [S1, unofficial].
7.  **Predict Color:** Compute the final color $\tilde{\mathbf{r}}^g_{bt}(\mathbf{x})$ using a Multi-Layer Perceptron $MLP_{rgb}$ with two linear layers. The input is the concatenation of the mean of pixel-aligned values and the positional encoding of the viewing direction:
    $$ \tilde{\mathbf{r}}^g_{bt}(\mathbf{x}) = MLP_{rgb} \left( \left[ \frac{1}{C} \sum_{c=1}^{C} v(p^x_{c,t}) \right] ; \gamma_d(\mathbf{d}) \right) $$
    where $\gamma_d: \mathbb{R}^3 \to \mathbb{R}^{6 \times l}$ is the positional encoding of direction $\mathbf{d}$ with $2 \times l$ basis functions [S1, unofficial].

**Parameters:**
*   $C$: Number of views.
*   $d$: Feature dimension (Not given in the sources).
*   $l$: Number of frequency bands for direction encoding (Not given in the sources).
*   $MLP_\sigma$: 4 linear layers [S1, unofficial].
*   $MLP_{rgb}$: 2 linear layers [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Trilinear interpolation in SMPL space requires accurate SMPL vertex positions for time $t$ [S1, unofficial].
*   The projection of $\mathbf{x}$ to 2D must handle points outside the image bounds (Not given in the sources).

## Subtopics

### [SparseConvNet-based Skeletal Feature Sampling](16444-sparseconvnet-based-skeletal-feature-sampling.md)
This method samples time-augmented skeletal features at arbitrary 3D query points by diffusing discrete skeletal features into a continuous 3D volume using sparse convolutions, enabling spatially aware feature retrieval for NeRF input. It differs from dense voxelization by using sparse convolutions to process only occupied voxels, improving efficiency for large 3D spaces.

### Multi-view Pose Refinement
A technique to improve pose refinement by incorporating multi-view constraints when motion is captured from multiple cameras, averaging joint rotation estimates without requiring camera calibration [S2, unofficial]. Rotations are relative to the parent and root, allowing averaging without calibrating cameras. Only global position and orientation remain view-specific [S2, unofficial]. It initializes $\theta_k$ by averaging individual joint rotation estimates from all $V$ views $v \in [1, \dots, V]$ [S2, unofficial]. The multi-view loss function is:
$$ L_{MV}(\theta, \phi) = \sum_v \sum_k \left( d(C_\phi(\theta_k, \omega_{k,0}^{(v)}, \omega_{k,1}^{(v)}), I_k) + \lambda_\theta \|\theta_k - \hat{\theta}_k\|^2 + \lambda_t \left\| \frac{\partial^2 \theta_k}{\partial t^2} \right\|^2 \right) $$
where $\theta_k$ is shared across all views $v$, except for $\omega_{k,0}$ and $\omega_{k,1}$ which are estimated independently per camera view $v$ since the relative camera position and orientation is unknown [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of views $C$, the number of skeletal vertices $L$, and the cost of SparseConvNet operations [S1, unofficial].
*   **Memory Complexity:** Requires storing skeletal features for all vertices and views, plus image features [S1, unofficial].
*   **Strengths:** Leverages strong geometric priors from SMPL; handles view inconsistencies via attention; efficient via sparse convolutions [S1, unofficial].
*   **Limitations:** Requires accurate SMPL fitting; complex attention mechanism increases training overhead [S1, unofficial].
*   **When to use:** Dynamic human performance rendering with multi-view video input [S1, unofficial].
*   **When not to use:** Static scenes or scenes without articulated human subjects [S1, unofficial].

## Background
Originated in "Neural Human Performer: Learning Generalizable Radiance Fields for Human Performance Rendering" [S1, unofficial] and "A-NeRF: Articulated Neural Radiance Fields for Learning Human Shape, Appearance, and Pose" [S2, unofficial]. It is used for high-fidelity rendering of human motion from multi-view video captures [S1, unofficial][S2, unofficial].

## Sources
[S1] Neural Human Performer: Learning Generalizable Radiance Fields for Human Performance Rendering, https://doi.org/10.48550/arxiv.2109.07448, fetched 2026-10-30 (unofficial)
[S2] A-NeRF: Articulated Neural Radiance Fields for Learning Human Shape, Appearance, and Pose, https://doi.org/10.48550/arxiv.2102.06199, fetched 2026-10-30 (unofficial)

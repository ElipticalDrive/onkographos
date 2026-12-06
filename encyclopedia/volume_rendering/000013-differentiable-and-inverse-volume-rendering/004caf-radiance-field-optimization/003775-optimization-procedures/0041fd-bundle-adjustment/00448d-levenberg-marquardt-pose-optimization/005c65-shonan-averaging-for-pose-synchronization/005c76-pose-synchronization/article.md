# Pose Synchronization

Also called: Bundle Adjustment for Poses, Global Pose Optimization

## Overview
Pose synchronization registers local mini-scene poses into a common global reference frame using noisy relative pose measurements from overlapping mini-scenes [S1]. It solves the problem of inconsistent local coordinate systems by computing a globally optimal positioning of all cameras from these relative constraints [S1]. This method builds on [Shonan Averaging for Pose Synchronization](17128-shonan-averaging-for-pose-synchronization.md) and operates in the general SE(3) setting, unlike local optimization methods that assume small perturbations or restricted pose spaces (e.g., SO(3)) [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of local mini-scenes, each with its own estimated pose and geometry. For each pair of overlapping mini-scenes, a set of relative pose measurements between their constituent images [S1].
*   **Output:** A globally consistent set of camera poses and, optionally, a unified scene representation [S1].

**Data Structures:**
*   **Local Poses:** Each mini-scene $k$ has a local pose $P_k^{\text{local}}$ and scale $s_k$ [S1].
*   **Relative Poses:** For every pair of images $(i, j)$ in overlapping mini-scenes, a relative pose measurement $R_{ij}, t_{ij}$ is available [S1]. Due to estimation errors and independent local optimizations, these measurements are noisy and may not form a consistent cycle [S1].

**Steps:**
1.  **Construct Constraint Graph:** Identify all pairs of images $(i, j)$ that appear in overlapping mini-scenes and collect the relative pose measurements between them [S1].
2.  **Formulate Optimization Problem:** Define an objective function that minimizes the discrepancy between the global poses of images $i$ and $j$ and the measured relative pose [G]. Let $P_i$ and $P_j$ be the global SE(3) poses of images $i$ and $j$ [G]. The error for a pair $(i, j)$ is typically defined as the distance between the measured relative pose and the relative pose derived from global poses:
    $$ E_{ij} = \| \log(P_i^{-1} P_j) - \log(R_{ij}, t_{ij}) \| $$
    where $\log$ denotes the Lie algebra map to $\mathbb{R}^6$ [G].
3.  **Global Optimization:** Solve for the set of global poses $\{P_i\}$ that minimizes the sum of errors over all constraints:
    $$ \{P_i^*\} = \arg \min_{\{P_i\}} \sum_{(i,j) \in \mathcal{E}} w_{ij} E_{ij} $$
    where $\mathcal{E}$ is the set of overlapping image pairs and $w_{ij}$ are weights (e.g., based on confidence) [G].
4.  **Refinement (Optional):** Jointly refine the synchronized camera poses and learn a global scene representation (e.g., a neural radiance field) using the aligned poses [S1].

**Parameters:**
*   **Optimization Solver:** Not given in the sources. [G]
*   **Weights:** Confidence scores for relative pose measurements [G].

**Edge Cases and Pitfalls:**
*   **Scale Ambiguity:** The reference frame and scene scale learned by each local optimizer (e.g., LU-NeRF) are unique to each mini-scene [S1]. The synchronization step must resolve scale ambiguities if the relative poses are not metrically consistent [S1].
*   **Inconsistent Measurements:** Estimation errors mean relative poses between images in overlapping mini-scenes will not perfectly agree [S1]. Robust cost functions (e.g., Huber loss) are recommended to handle outliers [G].
*   **Disconnected Components:** If the overlap graph is not connected, the global solution is undefined up to a rigid transformation per component [G].

## Subtopics

### Global Bundle Adjustment for Poses and Geometry
A global optimization step performed after obtaining pairwise pointmaps and confidence maps from DUSt3R to obtain the global point cloud and camera poses [S2]. It jointly optimizes global points, camera poses, and scales [S2].
*   **Definition:** Minimizes the reprojection error of pairwise pointmaps into the global frame [S2].
*   **Formula:**
    $$ \hat{J}^* = \arg \min_{\hat{J}, P, \sigma} \sum_{e \in E} \sum_{v \in e} \sum_{i=1}^{HW} C_i^{v,e} \|\hat{J}_i^v - \sigma_e P_e X_i^{v,e}\| $$
    where $E$ is the set of image pairs, $v$ is a view in pair $e$, $i$ is a pixel index ($1$ to $HW$), $C_i^{v,e}$ is confidence, $\hat{J}_i^v$ is the global point, $\sigma_e$ is scale, $P_e$ is pose, and $X_i^{v,e}$ is the pairwise pointmap [S2].
*   **Parameters:** The DUSt3R model is trained at a resolution of 512, using a ViT Large encoder and a ViT Base decoder [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Linear in the number of images and constraints [G].
*   **Strengths:** Handles general SE(3) poses; robust to noisy relative measurements; works with unposed images [S1].
*   **Limitations:** Requires sufficient overlap between mini-scenes to form a connected constraint graph; sensitive to scale ambiguities if not handled [S1].
*   **When to Use:** When local pose estimates are inconsistent due to independent optimization or noise, and a global consistent frame is needed [S1].

## Background
Originated in the context of neural radiance field (NeRF) optimization with unposed images, specifically in LU-NeRF [S1]. It addresses the challenge of aligning local scene representations that are optimized independently in different coordinate frames [S1]. The method builds on the concept of pose synchronization from computer vision, adapted for the specific needs of neural scene representations [S1].

## Sources
[S1] LU-NeRF: Scene and Pose Estimation by Synchronizing Local Unposed NeRFs, https://doi.org/10.1109/iccv51070.2023.01679, fetched 2026-10-26
[S2] EasySplat: View-Adaptive Learning makes 3D Gaussian Splatting Easy, https://doi.org/10.1109/icme59968.2025.11209122, fetched 2026-10-29

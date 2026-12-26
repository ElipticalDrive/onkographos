# Mesh Reconstruction Evaluation

## Overview
Mesh Reconstruction Evaluation quantifies the geometric fidelity of a reconstructed triangular mesh against a ground-truth reference mesh [G]. It primarily addresses the problem of assessing how well a surface approximation captures the shape, topology, and detail of the original object [G]. Unlike [Standard Rendering Metrics](3473-standard-rendering-metrics.md) which evaluate visual appearance via pixel-space errors, this method operates in 3D space using point-to-surface distances [G]. It sets itself apart from [Normal Consistency](3050-normal-consistency.md) by focusing on positional accuracy rather than orientation alignment, though both are often reported together for comprehensive geometric assessment [G].

## How it works
**Inputs and Outputs:**
- Inputs: $M_{rec}$ (reconstructed mesh), $M_{gt}$ (ground-truth mesh), $N$ (sample count) [G].
- Outputs: Scalar metric values (Chamfer Distance, F-Score) [G].

**Data Structures:**
- Point clouds $P_{rec}$ and $P_{gt}$: Uniformly sampled points on the surface of $M_{rec}$ and $M_{gt}$ respectively [G].
- Spatial index (e.g., KD-tree or hash map): Built from $P_{gt}$ for efficient nearest-neighbor search [G].

**Steps:**
1. **Sampling:** Uniformly sample $N$ points on the surface of $M_{rec}$ to form $P_{rec}$, and $N$ points on $M_{gt}$ to form $P_{gt}$ [G].
2. **Distance Calculation:** For each point $p \in P_{rec}$, find the Euclidean distance $d(p, P_{gt})$ to its nearest neighbor in $P_{gt}$ [G]. Similarly, for each $q \in P_{gt}$, find $d(q, P_{rec})$ [G].
3. **Chamfer Distance:** Compute the mean squared distance in both directions:
   $$ CD(M_{rec}, M_{gt}) = \frac{1}{N} \sum_{p \in P_{rec}} \min_{q \in P_{gt}} \|p - q\|^2 + \frac{1}{N} \sum_{q \in P_{gt}} \min_{p \in P_{rec}} \|q - p\|^2 $$ [G].
4. **F-Score:** Define a threshold $\tau$ and calculate precision (fraction of $P_{rec}$ within $\tau$ of $M_{gt}$) and recall (fraction of $P_{gt}$ within $\tau$ of $M_{rec}$) [G]. The F-Score is the harmonic mean:
   $$ F\text{-Score} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} $$ [G].

**Parameters:**
- $N$: Sample count. Typical values: $10^5$ for fast evaluation, $10^6$ for high precision [G].
- $\tau$: Threshold for F-Score. Typical value: 1% of the scene's bounding box diagonal length [G].

**Edge Cases and Pitfalls:**
- Reconstruction methods focusing heavily on geometric details can cause over-explanation of texture on flat surfaces with complex geometry, leading to visible artifacts [S1].
- Quantitative mesh metrics (F-score, Chamfer distance) may appear good, but visualizations show apparent artifacts compared to ground truth [S1]. This indicates that low Chamfer distance does not always guarantee visual correctness [S1].

## Subtopics

### [Developability Regularizer](3292-developability-regularizer.md)
The Developability Regularizer is a mesh-based geometric loss term that penalizes the smallest eigenvalue of the covariance matrix of face normals around each vertex, encouraging surfaces that can be flattened onto a plane without stretching. It is primarily used in differentiable mesh optimization (e.g., FlexiCubes) to enforce manufacturability from sheet materials like metal or plywood, where bending is allowed but stretching is not. Unlike Marching Cubes, which lacks the topological freedom to satisfy this regularizer effectively, flexible extraction methods can adapt their geometry to minimize this energy while preserving shape features.

## Operating characteristics
- **Time Complexity:** $O(N \log N)$ due to nearest-neighbor search using KD-trees or spatial hashing [G].
- **Memory Complexity:** $O(N)$ to store point clouds and spatial indices [G].
- **Strengths:** Provides a direct measure of geometric error; robust to minor topological differences if sampling is dense [G].
- **Limitations:** Sensitive to sampling density; does not account for normal consistency or texture mapping errors [G].
- **When to use:** When geometric accuracy is the primary goal, such as in CAD reconstruction or 3D printing preparation [G].
- **When not to use:** When visual fidelity is more important than geometric precision, or when the mesh has significant topological errors that sampling cannot capture [G].

## Background
Mesh reconstruction evaluation metrics like Chamfer Distance and F-Score are standard in computer vision and graphics for assessing 3D reconstruction quality [G]. They are widely used in benchmarks for NeRF, 3D Gaussian Splatting, and implicit surface reconstruction methods [G]. The specific pitfalls noted regarding over-explanation of texture and metric-visual discrepancies are highlighted in recent works on sparse voxel rasterization and real-time radiance field rendering [S1].

## Sources
[S1] Sparse Voxels Rasterization: Real-time High-fidelity Radiance Field Rendering, https://doi.org/10.1109/cvpr52734.2025.01509, fetched 2026-10-26

# Attribute Pruning

Also called: SH Degree Adjustment, Spherical Harmonics Pruning

## Overview
Attribute pruning selectively reduces the storage and computational overhead of per-Gaussian attributes, primarily spherical harmonics (SH) coefficients, to optimize memory usage and rendering efficiency [S1]. Unlike sibling methods such as [Vertex-level Pruning in Mixed-Primitive Gaussian Splatting](13983-vertex-level-pruning-in-mixed-primitive-gaussian-splatting.md) and [SplatQ](14415-splatq.md) that focus on primitive count reduction or quantization, attribute pruning specifically targets the dimensionality of the view-dependent color representation [S1]. It allows for variable SH degrees across the scene based on local complexity, enabling dynamic trade-offs between visual fidelity and resource consumption [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$, where each Gaussian $G_i$ includes mean $\boldsymbol{\mu}_i$, covariance $\boldsymbol{\Sigma}_i$, opacity $\alpha_i$, and a set of SH coefficients $\mathbf{c}_i$ [S1].
*   **Output:** A pruned set of Gaussians with reduced attribute storage, maintaining visual fidelity in complex regions while minimizing storage in simple regions [S1].

**Data Structures:**
Each Gaussian $G_i$ stores SH coefficients [S1]. In standard 3DGS, SH up to degree 3 for RGB data requires 48 coefficients (16 per channel) [S1]. This constitutes 81% (48 out of 59) of the storage size for a single Gaussian [S1]. Pruning modifies the number of coefficients stored per Gaussian by dynamically selecting a lower SH degree where appropriate [S1].

**Steps:**
1.  **Evaluate Scene Complexity:** Analyze the local scene complexity or view-dependent color variation for each Gaussian $G_i$ [S1].
2.  **Determine SH Degree:** Assign a single degree of SH (basic RGB color) to Gaussians in less complex regions with minimal view-dependent effects [S1]. Assign higher SH degrees to Gaussians in complex regions requiring detailed representation [S1].
3.  **Adjust Coefficients:** Store only the necessary SH coefficients for each Gaussian based on the determined degree [S1].
4.  **Alternative Representation (Optional):** Completely forgo spherical harmonics for specific Gaussians or the entire scene, replacing them with NeRF-like MLPs or classical computer graphics shading models [S1]. Note that these alternatives may use fewer attributes but require custom, potentially slower rendering pipelines [S1].

**Formulas:**
*   Not given in the sources. The sources describe the pruning decision qualitatively based on scene complexity and color consistency, but do not provide a mathematical formula for the reduction threshold or coefficient selection [S1].

**Parameters:**
*   **SH Degree:** Typically ranges from 0 (basic RGB) to 3 (48 coefficients) [S1].
*   **Thresholds:** Not given in the sources. The decision to reduce SH degree is based on "scene complexity" or "color consistency across views" [S1], but specific numerical thresholds for these metrics are not provided [S1].

**Edge Cases and Pitfalls:**
*   **Precision Loss:** Reducing SH degree may introduce visible artifacts in regions with high-frequency view-dependent lighting if the reduction is too aggressive [S1].
*   **Rendering Complexity:** Switching between different SH degrees or alternative shading models (e.g., MLPs) within the same scene may complicate the rendering pipeline and reduce performance due to branching or custom shader requirements [S1].

## Subtopics

### Reduced3DGS
Reduced3DGS is a comprehensive compression approach that includes attribute pruning as one of its components [S1]. It addresses large storage sizes by reducing primitive count, adjusting SH bands, and quantizing attributes [S1]. Specifically for attribute pruning, it proposes adaptive adjustment of spherical harmonic (SH) bands by evaluating color consistency across views and reducing higher-order SH bands when view-dependent effects are minimal [S1]. This method extends standard opacity-based pruning by incorporating a redundancy score and applies 16-bit half-float quantization to remaining uncompressed floating-point values using a K-means clustering codebook [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** Significantly reduces memory footprint [S1]. Reducing SH from degree 3 to degree 0 reduces the attribute storage from 48 coefficients to 3 per Gaussian, a reduction of 93.75% in attribute storage [S1]. Overall, SH coefficients consume 81% of a single Gaussian's storage in the standard configuration [S1].
*   **Time:** Reduces computational cost during rendering by lowering the number of coefficients to evaluate and multiply [S1]. However, if alternative representations like MLPs are used, rendering time may increase due to the computational cost of the neural network evaluation [S1].

**Measured Performance:**
*   Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Highly effective at reducing memory usage, which is critical for deployment on memory-constrained devices like VR headsets [S1]. Allows for flexible trade-offs between visual quality and storage size [S1]. Compute-constrained devices may also benefit from reduced runtime computation even when memory is sufficient [S1].
*   **Limitations:** May require custom rendering implementations if non-SH representations are used [S1]. The effectiveness depends on how accurately scene complexity or color consistency across views is evaluated [S1].

**When to Use:**
*   Use when memory is a bottleneck, such as on mobile devices or VR headsets [S1].
*   Use when the scene has regions with minimal view-dependent effects that can be represented with lower-degree SH [S1].
*   Use when compute resources are limited, as reducing coefficients lowers runtime evaluation cost [S1].

**When Not to Use:**
*   Avoid if the rendering pipeline cannot efficiently support variable SH degrees or alternative shading models, as these require custom and potentially slower rendering [S1].
*   Avoid if high-fidelity view-dependent effects are required uniformly across the entire scene and the overhead of dynamic degree selection outweighs the benefits [S1].

## Background
Attribute pruning was introduced as a technique to address the high storage costs associated with spherical harmonics in 3D Gaussian Splatting [S1]. The method leverages the observation that not all parts of a scene require high-degree SH coefficients to represent view-dependent color accurately [S1]. It is part of a broader family of compression and optimization techniques for 3DGS, including compaction and quantization [S1].

## Sources
[S1] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26

# Silhouette-based Mesh Optimization

Also called: Shape Optimization Experiment

## Overview
Silhouette-based mesh optimization (also called the Shape Optimization Experiment) iteratively deforms an initial triangle mesh to match the 2D silhouette of a target object rendered from multiple viewpoints [S1]. It solves shape approximation when explicit 3D geometry is unavailable by relying on 2D image-space constraints [S1]. The method sets itself apart from volume-based approaches by operating directly on mesh vertices using differentiable rendering gradients, and from geometric simplification by prioritizing visual fidelity to a target silhouette over topological reduction [S1].

## How it works
**Inputs and Outputs:**
- Input: Initial mesh geometry (vertices $V$), target silhouette images, camera parameters (azimuths, elevations) [S1].
- Output: Optimized mesh vertices $V'$ [S1].

**Data Structures:**
- Mesh: Vertices $V$ and triangles $T$ [S1].
- Camera: View matrices for each evaluation angle [S1].
- Loss: Scalar value representing silhouette difference [S1].

**Steps:**
1. Initialize the mesh as a sphere [S1].
2. Render the target object (e.g., airplane) from 24 azimuths using a hard renderer to obtain target silhouette masks [S1].
3. Optimize the mesh vertices to fit the target silhouette within 100 optimization steps [S1].
4. For each step, render the current mesh from the same viewpoints using a differentiable renderer, compute the silhouette difference, and update vertex positions via gradient descent [S1].
5. Perform a grid search over learning rates and temperatures for each renderer instance to ensure fair comparison [S1].
6. Evaluate the final mesh from five independent elevation angles $\{-60^\circ, -30^\circ, 0^\circ, 30^\circ, 60^\circ\}$ and average the results [S1].

**Formulas:**
- Loss: The source does not provide an explicit mathematical formula for the silhouette loss [S1].
- Optimizer: Adam with $\beta_1 = 0.5, \beta_2 = 0.95$ [S1].

**Parameters:**
- Learning rates: $\lambda \in \{10^{-1.25}, 10^{-1.5}, 10^{-1.75}\}$ [S1].
- Temperatures: $\tau \in \{10^{-0.1 \cdot n} \mid n \in \mathbb{N}, 0 \le n \le 80\}$ [S1].
- Optimization steps: 100 [S1].
- Viewpoints: 24 azimuths for target generation [S1].
- Evaluation angles: 5 elevations $\{-60^\circ, -30^\circ, 0^\circ, 30^\circ, 60^\circ\}$ [S1].

**Edge Cases and Pitfalls:**
- Limiting optimization to 100 steps is critical to test gradient quality and efficiency, as longer runs may solve the task perfectly regardless of renderer quality [S1].
- The scale hyperparameter for the distribution in the differentiable renderer must be searched finely, as extreme values are never optimal [S1].
- Total evaluation is computationally expensive, involving 1,242 renderer instances [S1].

## Subtopics

### [Shape Deformation for Bandsaw Cutting](23066-shape-deformation-for-bandsaw-cutting.md)
A method to deform a triangle mesh to make it more 'cutable' by orthogonal cuts while preserving its overall shape. It uses rasterized filled silhouettes generated via the mellowmax operator to define a differentiable cut energy, which is minimized against an ARAP regularization term. It sets itself apart from naive orthogonal cutting by allowing small mesh deformations to remove material that would otherwise obstruct the cut path, thereby reducing the volume difference between the desired cut and the actual result.

### Edge Splitting
An adaptive mechanism to dynamically adjust the triangle set to avoid overly large primitives that compromise high-frequency detail [S2, unofficial]. It identifies edges where the view-space length exceeds a prescribed fraction of the image height and subdivides them to encourage approximately uniform view-space edge lengths [S2, unofficial]. It is performed every 100 iterations, with view-space edge lengths computed on a randomly sampled subset of 20 training views to reduce overhead [S2, unofficial]. The edge splitting threshold is 1/5 of the image height [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Computationally expensive due to evaluating 1,242 renderer instances and performing grid searches over parameters [S1]. Edge splitting adds overhead but is mitigated by sampling only 20 views per update [S2, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Performance:** Designed for evaluation within a tight budget of 100 optimization steps to assess gradient quality and renderer efficiency [S1].
- **Strengths:** Enables shape optimization without explicit 3D target geometry by leveraging differentiable rendering gradients [S1].
- **Limitations:** Highly sensitive to hyperparameter choices (learning rate, temperature, scale) and limited to silhouette-based fidelity [S1].
- **When to use:** When reconstructing or approximating shapes from 2D silhouettes is required and differentiable rendering is available [S1].
- **When not to use:** When high-frequency geometric detail is critical and silhouette matching is insufficient, or when computational resources are limited [S1].

## Background
The method originates from the GenDR paper, which presents a generalized differentiable renderer and evaluates its performance on shape optimization tasks [S1]. The "Shape Optimization Experiment" is one of the primary benchmarks used to compare differentiable renderers [S1]. The edge splitting variant is described in the DiffSoup paper, which focuses on direct differentiable rasterization for radiance field simplification [S2, unofficial].

## Sources
[S1] GenDR: A Generalized Differentiable Renderer, https://doi.org/10.1109/cvpr52688.2022.00397, fetched 2026-10-26
[S2] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30 (unofficial)

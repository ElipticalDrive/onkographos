# Neural Signed Distance Function (Neural SDF)
Also called: Neural SDF, SDF field

## Overview
A Neural Signed Distance Function (Neural SDF) is an implicit scene representation where a neural network maps a 3D point to its signed distance from the nearest surface [S1]. It differs from pure volumetric NeRF representations by yielding higher-quality, watertight geometry without the "floaters" common in density-based methods [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D coordinate $\mathbf{x} \in \mathbb{R}^3$ [S1].
*   **Output:** A scalar signed distance $s = f(\mathbf{x})$, where $f$ is the neural network [S1].

**Data Structures:**
The network $f$ typically consists of a Multi-Layer Perceptron (MLP) [G]. The input is the 3D position $\mathbf{x}$ [S1]. The output is a single scalar value representing the distance [S1]. No explicit voxel grid or hash table is required for the core definition, though implementations may use spatial acceleration structures for rendering [S1].

**Algorithm Steps:**
1.  **Network Forward Pass:** Given a query point $\mathbf{x}$, compute the signed distance $s = f(\mathbf{x})$ [S1].
2.  **Surface Definition:** The surface is defined as the zero-level set of the function:
    $$ \{ \mathbf{x} \mid f(\mathbf{x}) = 0 \} $$
    This set defines a crisp, watertight surface [S1].
3.  **Differentiable Rendering:** To train the network using 2D image supervision, gradients must flow from the image loss to the network weights [S1]. This is achieved via differentiable rendering techniques, such as differentiable sphere tracing or volumetric SDF rendering (e.g., as implemented in NeuS) [S1].
    *   In sphere tracing, rays are marched along the view direction [G].
    *   At each step $\mathbf{x}_i$, the network predicts $s_i = f(\mathbf{x}_i)$ [S1].
    *   The rendering equation integrates opacity and color along the ray, using the predicted distances to determine sampling intervals and surface proximity [G].
4.  **Optimization:** The network parameters are updated by backpropagating the gradient of the image reconstruction loss through the differentiable rendering pipeline [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode not provided in the sources.
```

**Parameters:**
*   Network architecture (depth, width): Not given in the sources.
*   Learning rate: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** The zero-level set requires precise distance estimation [G]. Inaccurate predictions may lead to surface artifacts or non-watertight geometry [G].
*   **Boundaries:** The domain of the network must cover the scene extent [G]. Extrapolation outside the training volume is undefined [G].

## Subtopics

### [Neural Signed Distance Field (NDF) Supervision via LiDAR](21636-neural-signed-distance-field-ndf-supervision-via-lidar.md)
Trains a geometry neural network using hash encoding and tiny MLPs, supervised by direct 3D LiDAR points rather than pure images. It converts continuous signed distance ground truth into an occupancy supervision signal via a spatially varying sigmoid function.

## Operating characteristics
*   **Time Complexity:** Rendering time depends on the number of steps in sphere tracing or volumetric integration, which scales with scene complexity and desired precision [G]. Training time is significant due to the iterative nature of differentiable rendering [G].
*   **Memory Complexity:** Memory usage is dominated by the neural network weights [G]. Unlike voxel-based methods, it does not require storing a dense 3D grid, offering better scalability for large scenes [G].
*   **Strengths:** Produces crisp, watertight surfaces; avoids "floaters" common in volumetric NeRF; enables high-fidelity 3D reconstruction from images [S1].
*   **Limitations:** Requires differentiable rendering for training, which can be computationally intensive [G]; sensitive to initialization and optimization dynamics [G].
*   **When to use:** When high-quality, watertight geometry is required, and 2D image supervision is available [S1].

## Background
The Neural Signed Distance Function was popularized by DreamFusion and is central to modern generative 3D pipelines [S1]. It builds on the concept of implicit representations where the zero-level set defines the surface [S1]. Differentiable rendering of SDFs, often via sphere tracing, enables high-fidelity 3D reconstruction from images [S1].

## Sources
[S1] Previous Differentiable Rendering Differentiable rendering is a framework that formulates the image synthesis process as a differentiable function of scene parameters, enabling gradient-based optimiza, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/neural-scene-representations/differentiable-rendering, fetched 2026-10-29

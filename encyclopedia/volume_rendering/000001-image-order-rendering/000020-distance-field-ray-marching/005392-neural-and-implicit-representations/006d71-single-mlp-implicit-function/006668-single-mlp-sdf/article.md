# Single MLP SDF

Also called: MLP SDF, SDF decoder, Single MLP

## Overview
Single MLP SDF is a method for representing a 3D surface as a continuous Signed Distance Function (SDF) parameterized by a single Multi-Layer Perceptron (MLP) [S2]. It maps 3D coordinates directly to predicted SDF values using a fixed positional encoding [S2]. Unlike [Single MLP Implicit Function](21357-single-mlp-implicit-function.md), which defines a general implicit field, this method specifically parameterizes the SDF function [S2]. It differs from [Ray Marching with Neural SDF](2409-ray-marching-with-neural-sdf.md) by focusing on the function parameterization and training rather than the rendering pipeline, and from [Implicit Neural Representation (INR)](19545-implicit-neural-representation-inr.md) by specifying the single-MLP architecture for distance fields [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D point $\mathbf{x} \in \mathbb{R}^3$, typically normalized to a domain such as $[-1, 1]^3$ [G].
*   **Output:** A scalar value $\hat{s} \in \mathbb{R}$ representing the predicted SDF value [S2].

**Data Structures:**
*   **MLP Parameters $\theta$:** A set of weights and biases defining the network. The architecture is a single-layer MLP with a hidden dimension of 64 [S1, unofficial].
*   **Positional Encoding $\gamma(\mathbf{x})$:** A deterministic mapping that transforms the input coordinate $\mathbf{x}$ into a higher-dimensional space to enable the MLP to fit high-frequency details [S2]. The specific implementation uses a fixed positional encoding [S2].

**Numbered Steps:**
1.  **Coordinate Transformation:** Apply the fixed positional encoding function $\gamma$ to the input 3D point $\mathbf{x}$ to produce the encoded vector $\gamma(\mathbf{x})$ [S2].
2.  **Network Evaluation:** Pass the encoded vector $\gamma(\mathbf{x})$ through the single-layer MLP $f_\theta$ [S2].
3.  **Output Retrieval:** The output of the MLP is the predicted SDF value $\hat{s}$ [S2].

**Formulas:**
The computation is defined as:
$$ \hat{s} = f_\theta(\gamma(\mathbf{x})) $$
Where:
*   $\hat{s}$ is the predicted SDF value [S2].
*   $f_\theta$ is the single MLP parameterized by $\theta$ [S2].
*   $\gamma(\mathbf{x})$ is the fixed positional encoding mapping $\mathbf{x}$ to a higher dimensional space [S2].

**Parameters:**
*   **Hidden Dimension:** 64 [S1, unofficial].
*   **Learning Rate:** $10^{-3}$ [S1, unofficial].
*   **Optimizer:** Adam [S1, unofficial].
*   **Training Epochs:** 1200 [S1, unofficial].
*   **Coarse-to-Fine Threshold:** Fine level features activated after 200 epochs [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The output $\hat{s}$ must be interpreted as a distance; negative values indicate points inside the surface, positive values outside [G].
*   **Boundary:** The input domain normalization affects the scale of the distance values. If $\mathbf{x}$ is not normalized to $[-1, 1]^3$, the SDF values will be scaled incorrectly relative to the scene bounds [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def fixed_positional_encoding(x, num_frequencies=10):
    """Computes fixed positional encoding for input coordinates x."""
    scales = 2.0 ** np.arange(num_frequencies)
    scaled_x = np.einsum('ij,k->ikj', x, scales)
    return np.sin(np.concatenate([scaled_x, scaled_x + np.pi / 2], axis=-1).reshape(x.shape[:-1] + (-1,)))

def single_mlp_sdf(x, weights, biases):
    """Evaluates the Single MLP SDF.
    x: numpy array of shape (..., 3)
    weights: list of numpy arrays for MLP layers
    biases: list of numpy arrays for MLP layers
    Returns: numpy array of predicted SDF values
    """
    x_encoded = fixed_positional_encoding(x)
    h = np.dot(x_encoded, weights[0]) + biases[0]
    # Activation not specified in sources; using ReLU as a standard default [G]
    h = np.maximum(0, h)
    output = np.dot(h, weights[1]) + biases[1]
    return output.squeeze()
```

## Subtopics

### [Analytic Normal Calculation for MLPs](24486-analytic-normal-calculation-for-mlps.md)
Computes the gradient $\nabla f_\theta(p)$ analytically for smooth surface normals, avoiding finite-difference errors and GPU overhead. It sets itself apart by leveraging the chain rule and GEMM kernels for real-time parallel execution. Choose it when accurate shading normals are required without numerical approximation overhead.

### [MLP Capacity-based Nesting](24488-mlp-capacity-based-nesting.md)
Creates a hierarchy of nested SDFs using MLPs of increasing capacity, exploiting spectral bias to sort outputs by inference time and geometric detail. It differs from [BACON-based Nesting](24502-bacon-based-nesting.md) by using distinct MLPs of varying sizes rather than a single multiresolution architecture. Choose it when a multi-resolution hierarchy sorted by computational cost is needed.

## Operating characteristics
*   **Time Complexity:** $O(D \cdot H)$ per query, where $D$ is the encoded input dimension and $H$ is the hidden dimension (64) [S1, unofficial].
*   **Memory Complexity:** $O(H)$ for storing the MLP weights, significantly less than grid-based methods [S2].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Compact representation; continuous surface definition; no discretization artifacts [S2].
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The method originates from the use of MLPs for implicit surface reconstruction, where positional encoding was introduced to novel view synthesis and later applied to neural implicit surface reconstruction [S2]. The specific configuration of a single-layer MLP with hidden dimension 64 for SDF decoding was detailed in the context of Hierarchical Implicit Grids (HIGS) [S1, unofficial]. The use of fixed positional encoding for SDF parameterization is cited from earlier works on neural implicit representations [S2].

## Sources
[S1] HIGS: Hierarchical Implicit Grids for Joint Geometric and Semantic Scene Understanding, https://doi.org/10.48550/arxiv.2609.38620, fetched 2026-10-26 (unofficial)
[S2] MonoSDF: Exploring Monocular Geometric Cues for Neural Implicit Surface Reconstruction, https://doi.org/10.52202/068431-1814, fetched 2026-10-26

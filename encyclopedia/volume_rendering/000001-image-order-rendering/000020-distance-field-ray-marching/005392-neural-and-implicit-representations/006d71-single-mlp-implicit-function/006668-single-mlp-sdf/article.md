# Single MLP SDF

Also called: MLP SDF, SDF decoder, Single MLP

## Overview
Single MLP SDF parameterizes a Signed Distance Function (SDF) using a single Multi-Layer Perceptron (MLP) $f_\theta$ that maps 3D spatial coordinates $\mathbf{x}$ to a scalar distance value $\hat{s}$ [S2]. It builds on [Single MLP Implicit Function](21357-single-mlp-implicit-function.md) by mapping coordinates to a scalar via a parameterized function [G]. Unlike [Ray Marching with Neural SDF](2409-ray-marching-with-neural-sdf.md), which may incorporate hierarchical structures or hybrid grids, this method defines the geometry solely through a standalone MLP [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D query point $\mathbf{x} \in \mathbb{R}^3$.
*   **Output:** A scalar predicted SDF value $\hat{s} \in \mathbb{R}$.

**Data Structures:**
*   **Network Parameters $\theta$:** Weights and biases for the MLP.
    *   **Architecture:** A single-layer MLP (one hidden layer) [S1, unofficial].
    *   **Hidden Dimension:** 64 [S1, unofficial].
    *   **Activation:** ReLU is used as a standard choice for coordinate-based networks [G].
*   **Coordinate Encoding $\gamma(\mathbf{x})$:** A fixed positional encoding function that maps $\mathbf{x}$ to a higher-dimensional space [S2].

**Numbered Steps:**
1.  **Encode Coordinates:** Transform the input 3D point $\mathbf{x}$ into a higher-dimensional vector $\gamma(\mathbf{x})$ using fixed positional encoding [S2].
2.  **Forward Pass:** Pass the encoded vector $\gamma(\mathbf{x})$ through the single-layer MLP $f_\theta$ [S2].
3.  **Output:** The final layer produces the scalar SDF value $\hat{s}$ [S2].

**Formula:**
The SDF value is computed as:
$$ \hat{s} = f_\theta(\gamma(\mathbf{x})) $$
where:
*   $\hat{s}$ is the predicted SDF value [S2].
*   $f_\theta$ is the MLP parameterized by $\theta$ [S2].
*   $\gamma(\mathbf{x})$ is the fixed positional encoding of point $\mathbf{x}$ [S2].

**Parameters:**
*   **Hidden Dimension:** 64 [S1, unofficial].
*   **Layers:** 1 hidden layer (single-layer MLP) [S1, unofficial].
*   **Training Optimizer:** Adam [S1, unofficial].
*   **Learning Rate:** $10^{-3}$ [S1, unofficial].
*   **Training Epochs:** 1200 [S1, unofficial].
*   **Coarse-to-Fine Threshold:** Fine level features activated after 200 epochs (specific to the HIGS implementation context where this decoder is used) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The output is a continuous scalar; the zero-level set defines the surface. Numerical precision in the final layer activation affects surface tightness [G].
*   Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def single_mlp_sdf(x, model):
    """
    Computes the SDF value using a single-layer MLP.
    x: numpy array of shape (3,)
    model: object containing attributes W1, b1, W2, b2
    Returns: scalar float
    """
    # Step 1: Fixed positional encoding (standard implementation)
    # Number of frequencies not specified in sources; using 10 as a standard default [G].
    scales = 2.0 ** np.arange(10)
    encoded = []
    for scale in scales:
        encoded.append(np.sin(x * scale))
        encoded.append(np.cos(x * scale))
    x_encoded = np.concatenate([x] + encoded)
    
    # Step 2: Forward pass through single-layer MLP
    hidden = np.dot(model.W1, x_encoded) + model.b1
    hidden = np.maximum(0, hidden)  # ReLU activation [G]
    
    # Output layer
    s_hat = np.dot(model.W2, hidden) + model.b2
    return s_hat[0]
```

## Subtopics

### [Analytic Normal Calculation for MLPs](24486-analytic-normal-calculation-for-mlps.md)
Computes surface normals analytically via gradients of the MLP, avoiding finite-difference errors.

### [MLP Capacity-based Nesting](24488-mlp-capacity-based-nesting.md)
Creates nested SDFs using MLPs of increasing capacity to exploit spectral bias.

## Operating characteristics
*   **Memory Complexity:** Not given in the sources.
*   **Time Complexity:** Not given in the sources.
*   **Strengths:** Compact storage; no need to store large grids; easy to integrate with differentiable rendering pipelines [S2].
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
The Single MLP SDF approach was introduced as a coordinate-based implicit surface reconstruction method [S2]. It builds on the use of positional encoding for neural implicit representations [S2]. The specific implementation with a single-layer MLP of hidden dimension 64 was detailed in the HIGS paper for joint geometric and semantic scene understanding [S1, unofficial]. The use of fixed positional encoding for SDF prediction was also explored in MonoSDF [S2].

## Sources
[S1] HIGS: Hierarchical Implicit Grids for Joint Geometric and Semantic Scene Understanding, https://doi.org/10.48550/arxiv.2609.38620, fetched 2026-10-26 (unofficial)
[S2] MonoSDF: Exploring Monocular Geometric Cues for Neural Implicit Surface Reconstruction, https://doi.org/10.52202/068431-1814, fetched 2026-10-26

# Density Mapping Layer

Also called: fea2denseAct

## Overview
The Density Mapping Layer derives the volumetric density $\sigma$ of a sample point from its queried feature vector [S1]. It translates implicit geometric features into physical rendering properties within explicit neural feature volume architectures [G].

## How it works
**Inputs and Outputs:**
* Input: Feature vector $\mathbf{F}(\mathbf{x}_i)$ for sample point $\mathbf{x}_i$ [S1].
* Output: Scalar density value $\sigma$ [S1].

**Data Structures:**
* Feature vector $\mathbf{F}$: Dimensionality matches the bottleneck size, specified as 256 [S1].
* Linear weights: Matrix mapping the feature dimension to 1 (density) [S1].
* MLP weights: Weights for a single hidden layer with 64 neurons [S1].

**Steps:**
1. Query the feature vector $\mathbf{F}(\mathbf{x}_i)$ from the volume at position $\mathbf{x}_i$ [S1].
2. Apply the density mapping transformation based on the dataset type:
    * Real-world 360 dataset: Apply a linear transform from $\mathbf{F}(\mathbf{x}_i)$ to $\sigma$ [S1].
    * NeRF synthetic dataset: Apply a tiny network with one hidden layer and 64 neurons to $\mathbf{F}(\mathbf{x}_i)$ to produce $\sigma$ [S1].

**Formulas:**
For the linear variant (Real-world 360):
$$ \sigma = \mathbf{w}^T \mathbf{F}(\mathbf{x}_i) + b $$
Where $\mathbf{w}$ is the weight vector and $b$ is the bias [G].

For the MLP variant (NeRF synthetic):
$$ \mathbf{h} = \text{GELU}(\mathbf{W}_1 \mathbf{F}(\mathbf{x}_i) + \mathbf{b}_1) $$
$$ \sigma = \mathbf{w}_2^T \mathbf{h} + b_2 $$
Where $\mathbf{W}_1$ is a weight matrix of shape $(64, \text{dim}(\mathbf{F}))$, $\mathbf{b}_1$ is a bias vector of size 64, $\mathbf{w}_2$ is a weight vector of size 64, and $b_2$ is a scalar bias [G]. The hidden layer uses the GELU activation function [S1].

**Parameters:**
* Bottleneck feature size: 256 [S1].
* Hidden layer neurons (synthetic): 64 [S1].

**Edge cases and pitfalls:**
* The choice of mapping impacts rendering quality; the tiny network yields slightly better quality for synthetic data, while the linear transform suffices for real-world data [S1].
* The layer has negligible impact on overall training time for both datasets [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def gelu(x):
    return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))

def density_mapping_layer(feature_vector, dataset_type, weights_linear, bias_linear, weights_mlp_1, bias_mlp_1, weights_mlp_2, bias_mlp_2):
    """
    Derives density from feature vector.
    Args:
        feature_vector: Array of shape (256,) representing F(x_i).
        dataset_type: String, either 'real_world_360' or 'nerf_synthetic'.
        weights_linear: Array of shape (256,).
        bias_linear: Scalar.
        weights_mlp_1: List of 256-element arrays, shape (64, 256).
        bias_mlp_1: Array of shape (64,).
        weights_mlp_2: Array of shape (64,).
        bias_mlp_2: Scalar.
    Returns:
        Scalar density sigma.
    """
    if dataset_type == 'real_world_360':
        sigma = dot(feature_vector, weights_linear) + bias_linear
    elif dataset_type == 'nerf_synthetic':
        hidden = [gelu(dot(feature_vector, w) + b) for w, b in zip(weights_mlp_1, bias_mlp_1)]
        sigma = dot(hidden, weights_mlp_2) + bias_mlp_2
    else:
        raise ValueError("Unknown dataset type")
    return sigma
```

## Subtopics

### [Neural Network Density and Color Definition](10291-neural-network-density-and-color-definition.md)
Defines volumetric density $\sigma$ and view-dependent color $\mathbf{c}$ using linear projections of feature vectors. It serves as the final output layer in explicit neural feature volume architectures, translating queried features into physical rendering properties [G]. It differs from the Density Mapping Layer by explicitly separating density prediction (position-only) from color prediction (position plus view direction) using distinct linear heads [G].

## Operating characteristics
* **Time Complexity:** Negligible impact on overall training time [S1].
* **Memory Complexity:** Not given in the sources.
* **Strengths:** Adapts to dataset characteristics; linear transform for real-world data, MLP for synthetic data [S1].
* **Limitations:** Not given in the sources.
* **When to use:** Use linear for real-world 360 datasets; use MLP with 64 hidden neurons for NeRF synthetic datasets to achieve slightly better quality [S1].

## Background
The method originates from the paper "Volume Feature Rendering for Fast Neural Radiance Field Reconstruction" [S1]. It derives density from queried feature vectors in explicit neural feature volume architectures [S1]. The authors found that a linear transform suffices for real-world data, while a small non-linear network improves quality for synthetic NeRF data [S1].

## Sources
[S1] Volume Feature Rendering for Fast Neural Radiance Field Reconstruction, https://papers.neurips.cc/paper_files/paper/2023/file/ce182e31662883d4decc84a0255335b6-Paper-Conference.pdf, fetched 2026-10-27

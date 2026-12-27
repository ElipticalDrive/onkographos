# Decoder Network


## Overview
The Decoder Network is a neural network component that transforms a multi-element feature vector into a single scalar density value, serving as a regularizer to improve reconstruction quality in difficult conditions [S1]. It operates on explicitly stored neural feature volumes rather than hybrid explicit-implicit models [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An 8-element feature vector $\mathbf{f} \in \mathbb{R}^8$ stored explicitly in a neural feature volume tensor [S1].
*   **Output:** A single scalar density value $\sigma \in \mathbb{R}$ [S1].

**Data Structures:**
The method relies on an explicit neural feature volume stored as a large tensor [S1]. The source compares a grid resolution of $8 \times 173$ for the decoder variant against $1 \times 333$ for the no-decoder variant, noting both configurations contain the same total number of variables [S1].

**Steps:**
1. Retrieve the 8-element feature vector $\mathbf{f}$ from the explicit neural feature volume at the current spatial location [S1].
2. Pass $\mathbf{f}$ through the decoder network [S1].
3. Output the resulting single density value $\sigma$ [S1].

**Parameters:**
*   Feature vector size: 8 elements [S1].
*   Grid resolution (with decoder): $8 \times 173$ [S1].
*   Grid resolution (without decoder, for comparison): $1 \times 333$ [S1].

**Pitfalls:**
*   **Blurry Artifacts:** Omitting the decoder network results in blurry artifacts similar to those seen in iterative reconstruction methods, particularly in limited-angle problems [S1].
*   **Variable Count Equivalence:** The decoder variant ($8 \times 173$) and the no-decoder variant ($1 \times 333$) use the same total number of variables, so performance gains are due to regularization rather than increased capacity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decode_density(feature_vector):
    # The source does not specify the exact architecture. [G]
    # Implemented as a minimal linear projection for valid Python.
    weights = [0.125] * 8
    bias = 0.0
    return sum(w * f for w, f in zip(weights, feature_vector)) + bias

def reconstruct_voxel(volume_tensor, pos):
    feature_vector = volume_tensor[pos]
    return decode_density(feature_vector)
```

## Subtopics

### [Octree Node Decoder](8396-octree-node-decoder.md)
The Octree Node Decoder is a recursive decoder applied to octree nodes to transform 4D feature vectors into explicit binary occupancy voxel grids or intermediate features. It distinguishes between interior nodes, which propagate features to children, and leaf nodes, which resolve features into spatial voxels. It is used within the RocNet architecture to efficiently reconstruct 3D shapes from hierarchical latent representations.

### [Shallow MLP Decoder](14283-shallow-mlp-decoder.md)
The Shallow MLP Decoder is a neural network component that maps integrated feature vectors to volume density and color values for volume rendering. It is distinguished from deeper implicit MLPs by its minimal depth (typically 1–2 hidden layers), which prioritizes inference speed and memory efficiency over complex non-linear modeling capabilities.

## Operating characteristics
*   **Regularization:** The primary benefit is improved reconstruction quality in difficult conditions (e.g., limited-angle tomography) by reducing blurry artifacts [S1].
*   **Memory/Compute:** The decoder variant ($8 \times 173$) and the no-decoder variant ($1 \times 333$) have the same total number of variables, indicating no memory overhead for the decoder itself, but potentially different computational costs during the decoding step [S1].
*   **Limitations:** Without the decoder, reconstruction quality degrades significantly in limited-angle scenarios [S1].

## Background
The Decoder Network is part of the NeAT (Neural Adaptive Tomography) pipeline, which uses explicit neural feature volumes for 3D reconstruction [S1]. It was introduced to address the limitations of iterative reconstruction methods, specifically blurry artifacts, by introducing a regularizing neural network component that transforms feature vectors into density values [S1].

## Sources
[S1] NeAT: Neural Adaptive Tomography, https://doi.org/10.48550/arxiv.2202.02171, fetched 2026-10-26

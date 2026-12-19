# Implicit Neural Networks (Neural Fields)

Also called: Implicit Neural Networks (Neural Fields) for Measurement Representation, Implicit Neural Representations, Neural Fields

## Overview
Builds on [Implicit methods (SDF-based)](12421-implicit-methods-sdf-based.md) [G]. Implicit Neural Networks (Neural Fields) represent continuous measurements or scene properties as the output of a multi-layer perceptron (MLP) parameterized by input coordinates [G]. They solve the problem of representing data at arbitrary resolutions without discretization artifacts, enabling gradient-based optimization of both the representation and uncertain input coordinates [S1, unofficial]. Unlike discrete splines, they offer high flexibility but require more optimization time and are less interpretable [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A coordinate vector $\mathbf{x}$ (e.g., 2D or 3D spatial coordinates, or combined spatial-angular coordinates for tomography) [G].
- **Output:** A scalar or vector value representing the measured quantity (e.g., density, color, SDF value, or projection intensity) at $\mathbf{x}$ [G].

**Data Structures:**
- **MLP Network:** A feedforward neural network with weights $W$ and biases $b$ [G].
- **Architecture:** Typically consists of an input layer, several hidden layers with non-linear activation functions, and an output layer [G].
- **Parameters:** The weights $W$ and biases $b$ are the learnable parameters, collectively denoted $\theta$ [G].

**Steps:**
1. **Coordinate Encoding (Optional):** Input coordinates $\mathbf{x}$ may be passed through a positional encoding function $\gamma(\mathbf{x})$ to map them into a higher-dimensional space, aiding high-frequency learning [G].
2. **Forward Pass:** The encoded coordinates are passed through the MLP layers [G]. For a network with $L$ layers, the output $f(\mathbf{x}; \theta)$ is computed as:
   $$ \mathbf{h}_0 = \gamma(\mathbf{x}) $$
   $$ \mathbf{h}_l = \sigma(W_l \mathbf{h}_{l-1} + b_l), \quad l = 1, \dots, L-1 $$
   $$ \mathbf{y} = W_L \mathbf{h}_{L-1} + b_L $$
   where $\sigma$ is the activation function, $W_l, b_l$ are the weights and biases of layer $l$, and $\theta$ represents all parameters [G].
3. **Differentiation:** The network is naturally differentiable with respect to $\mathbf{x}$ via automatic differentiation, allowing computation of gradients $\nabla_{\mathbf{x}} f(\mathbf{x}; \theta)$ [S1, unofficial].
4. **Optimization:** The parameters $\theta$ are optimized by minimizing a loss function $\mathcal{L}$ between the network output and ground truth measurements $y_i$ at observed coordinates $\mathbf{x}_i$:
   $$ \theta^* = \arg\min_{\theta} \sum_i \| f(\mathbf{x}_i; \theta) - y_i \|^2 $$
   Uncertain measurement coordinates (e.g., sensor locations, projection angles) can be jointly optimized with $\theta$ [S1, unofficial].

**Parameters:**
- Network depth, width, and activation functions are not given in the sources [G].

**Edge Cases and Pitfalls:**
- Optimization requires more time compared to splines [S1, unofficial].
- Interpretability is lower than splines [S1, unofficial].
- Automatic differentiation must be applied with respect to input coordinates to enable gradient-based optimization [S1, unofficial].

## Subtopics

### [Mixture of Neural Implicit Functions](18011-mixture-of-neural-implicit-functions.md)
Represents data as a weighted sum of basis networks, separating shared structure from instance-specific details. Chosen when flexible modulation is needed without HyperNet instability or FiLM restrictions.

### [NMC Network and Objective Functions](23293-nmc-network-and-objective-functions.md)
Predicts discrete occupancy and continuous vertex offsets for mesh generation via Marching Cubes. Chosen when explicit topology and geometry decoupling is required for high-quality mesh extraction.

## Operating characteristics
- **Time Complexity:** Optimization is slower than spline-based methods [S1, unofficial].
- **Memory Complexity:** Scales with the number of MLP parameters [G].
- **Strengths:** Naturally differentiable, resolution-independent, handles uncertainty in input coordinates [S1, unofficial].
- **Limitations:** Slower optimization, less interpretable than splines [S1, unofficial].
- **When to Use:** When optimizing uncertain measurement coordinates is required, or when a continuous representation is preferred over splines despite higher optimization cost [S1, unofficial].
- **When Not to Use:** When fast optimization or interpretability is prioritized over flexibility [S1, unofficial].

## Background
Implicit neural networks, also known as neural fields, have been used to address uncertainty in measurement coordinates such as sensor locations and projection angles [S1, unofficial]. They are applied in 2D and 3D computed tomography to produce improved reconstructions compared to baselines that do not account for calibration uncertainty [S1, unofficial]. The approach leverages the natural differentiability of neural networks with respect to input coordinates for joint optimization of measurement representation and coordinates [S1, unofficial].

## Sources
[S1] Differentiable Uncalibrated Imaging, https://doi.org/10.48550/arXiv.2211.10525, fetched 2026-10-26 (unofficial)

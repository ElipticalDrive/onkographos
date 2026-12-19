# MLP Neural Field

Also called: Baseline MLP, Coordinate MLP, Plain MLP, Plain MLP Neural Field, ReLU-MLP

## Overview
A plain MLP neural field maps continuous spatial coordinates to signal values (such as density and color) using a standard Multi-Layer Perceptron with piecewise-linear activations like ReLU [S1, unofficial]. It serves as the primary baseline for evaluating neural implicit representations, particularly against frequency-capable architectures like [SIREN Neural Field](1250-siren-neural-field.md) [S1, unofficial]. Unlike [SIREN Neural Field](1250-siren-neural-field.md), which can reconstruct high-frequency details rapidly, the ReLU-MLP suffers from spectral bias, requiring significantly more training steps and often failing to capture sharp boundaries within standard iteration limits [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A tensor of continuous coordinates $\mathbf{x} \in \mathbb{R}^d$ (typically $d=3$ for spatial position, potentially augmented with viewing direction or time) [G]. The coordinates must follow the $[-1, 1]$ normalization convention [S1, unofficial].
*   **Output:** A tensor of signal values $\mathbf{y} \in \mathbb{R}^k$ (e.g., density $\sigma$ and RGB color $\mathbf{c}$) [G].

**Data Structures:**
The network is a sequential stack of linear layers and activations [S1, unofficial].
*   **Layer 1:** Linear transformation from $in\_features$ to $hidden\_features$ [S1, unofficial].
*   **Hidden Layers:** $hidden\_layers - 1$ repetitions of: Linear transformation ($hidden\_features \rightarrow hidden\_features$) followed by an Activation function [S1, unofficial].
*   **Output Layer:** Linear transformation from $hidden\_features$ to $out\_features$ [S1, unofficial].
*   **Parameters:** Weights and biases for each linear layer [G].

**Parameters:**
*   `in_features`: Dimensionality of input coordinates [S1, unofficial].
*   `out_features`: Dimensionality of output values [S1, unofficial].
*   `hidden_features`: Width of hidden layers [S1, unofficial].
*   `hidden_layers`: Number of hidden layers [S1, unofficial].
*   `bias`: Boolean, default `True`; whether linear layers include a bias term [S1, unofficial].
*   `activation`: String, default `"ReLU"`; name of the activation function (e.g., "ReLU", "Tanh", "GELU") [S1, unofficial].
*   `steps`: Integer, default `2000`; typical number of training steps for fitting an image with ReLU-MLP [S1, unofficial].

**Algorithm:**
1.  Clone the input coordinate tensor $\mathbf{x}$ to create $\mathbf{x}_{grad}$ [S1, unofficial].
2.  Enable gradient computation on $\mathbf{x}_{grad}$ to allow differentiation with respect to coordinates [S1, unofficial].
3.  Pass $\mathbf{x}_{grad}$ through the MLP architecture defined above [S1, unofficial].
4.  Return the output signal and the gradient-enabled coordinates [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class MLPNeuralField(nn.Module):
    def __init__(self, in_features, out_features, hidden_features, hidden_layers, bias=True, activation="ReLU"):
        super().__init__()
        layers = []
        # First layer: input to hidden
        layers.append(nn.Linear(in_features, hidden_features, bias=bias))
        layers.append(_get_activation(activation))
        
        # Hidden layers: hidden to hidden
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_features, hidden_features, bias=bias))
            layers.append(_get_activation(activation))
            
        # Output layer: hidden to output
        layers.append(nn.Linear(hidden_features, out_features, bias=bias))
        
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # Clone input and enable gradients as per standard practice for coordinate-based fields
        x_grad = x.clone().requires_grad_(True)
        output = self.network(x_grad)
        return output, x_grad

def _get_activation(name):
    if name == "ReLU":
        return nn.ReLU()
    elif name == "Tanh":
        return nn.Tanh()
    elif name == "GELU":
        return nn.GELU()
    else:
        raise ValueError(f"Unsupported activation: {name}")
```

**Edge Cases and Pitfalls:**
*   **Coordinate Normalization:** Inputs must be normalized to the $[-1, 1]$ range; unnormalized coordinates can lead to training instability or incorrect spatial mapping [S1, unofficial].
*   **Spectral Bias:** The ReLU activation causes the network to learn low-frequency functions first, resulting in slow convergence for high-frequency details compared to sine-activated networks [S1, unofficial].
*   **Gradient Computation:** The input coordinates must be cloned with gradients enabled if the field is used in a differentiable rendering pipeline where the loss depends on the spatial position [S1, unofficial].

## Subtopics

### [MLP with Input Skips](1643-mlp-with-input-skips.md)
An MLP architecture that concatenates the original input $\mathbf{x}$ to intermediate layers specified in `input_skips`. This allows the network to access low-level features at deeper layers, mitigating some spectral bias issues. It uses skip connections similar to those in the original NeRF implementation.

### [Deformation MLP Configuration](9661-deformation-mlp-configuration.md)
Defines the architecture, initialization, and hyperparameter settings for a neural network that predicts spatial deformations for dynamic volume rendering. It configures an MLP to map input coordinates and time to a 3D delta position vector. It distinguishes itself by focusing on initialization stability for small deformation vectors and specific layer depth/width configurations for temporal-spatial mapping.

### [Residual Block with Shortcut (ReLU MLP Extension)](10016-residual-block-with-shortcut-relu-mlp-extension.md)
Extends the analytic marching algorithm for implicit surface reconstruction to MLPs constructed with residual blocks containing shortcut connections. This enables theoretical analysis and exact linear region partitioning, allowing for efficient meshing via analytic marching.

### [Neural Field Vectorization (nf2vec)](24086-neural-field-vectorization-nf2vec.md)
A framework for embedding individual Neural Fields into compact, fixed-size latent codes by processing their MLP weights directly, without querying the field function. It solves the problem of applying standard deep learning pipelines (classification, retrieval, generation) to continuous 3D representations by converting variable-sized weight matrices into a uniform vector. It differs from the baseline MLP Neural Field by providing a mechanism to compress and process field parameters for downstream tasks, rather than just defining the field itself [G].

### MLP Decomposition Baseline
An alternative decomposition method where an MLP with a softmax activation outputs weights $w_{\phi n}(\mathbf{x})$ [S2]. It is used as a baseline to demonstrate the efficiency of Voronoi decomposition [S2]. While it has similar theoretical operation counts to Voronoi-based methods, it suffers from random memory access during integration, leading to significantly faster runtime growth as the number of heads increases [S2].

## Operating characteristics
*   **Time Complexity:** Training requires significantly more steps than frequency-capable baselines due to spectral bias [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Fitting a simple analytic scene takes ~2000 steps for ReLU-MLP versus ~100 steps for SIREN [S1, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Poor at representing high-frequency details due to spectral bias; slow convergence for sharp boundaries; requires many training steps for high-quality reconstruction [S1, unofficial].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The MLP Neural Field, specifically using ReLU activations, was established as a baseline method in the development of neural implicit representations [S1, unofficial]. It was introduced in the context of differentiable rendering and neural field comparisons, notably in the work by Yonghao Lee, where it was contrasted with SIREN (Sinusoidal Representation Networks) to highlight the spectral bias of ReLU networks [S1, unofficial]. The method maps continuous coordinates to signal values using a standard feedforward network, forming the foundation for more complex neural field architectures like [NeRF MLP Architecture](910-nerf-mlp-architecture.md) [S1, unofficial].

## Sources
[S1] Yonghao-Lee/differentiable-rendering, https://github.com/Yonghao-Lee/differentiable-rendering, fetched 2026-10-26 (unofficial)
[S2] DeRF: Decomposed Radiance Fields, https://doi.org/10.1109/cvpr46437.2021.01393, fetched 2026-10-26

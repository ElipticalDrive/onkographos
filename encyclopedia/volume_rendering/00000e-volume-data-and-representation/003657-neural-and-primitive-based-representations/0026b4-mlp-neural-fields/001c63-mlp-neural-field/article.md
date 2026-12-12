# MLP Neural Field

Also called: Baseline MLP, Coordinate MLP, Plain MLP, Plain MLP Neural Field, ReLU-MLP

## Overview
A plain MLP neural field maps continuous input coordinates to signal values using a standard Multi-Layer Perceptron with piecewise-linear activations like ReLU [S1, unofficial]. It serves as the primary baseline for evaluating neural implicit representations, particularly in contrast to frequency-aware architectures like SIREN [S1, unofficial]. Unlike SIREN, which uses sine activations to capture high-frequency detail, the ReLU-MLP suffers from spectral bias, requiring significantly more training steps to approximate complex scenes and often failing to reach sharp reconstructions within standard training budgets [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A tensor of continuous coordinates $z \in \mathbb{R}^{N \times \text{in\_features}}$, where $N$ is the batch size and $\text{in\_features}$ is the input dimensionality [S1, unofficial]. The coordinates follow the $[-1, 1]$ normalization convention [S1, unofficial].
*   **Output:** A tensor of signal values $y \in \mathbb{R}^{N \times \text{out\_features}}$, where $\text{out\_features}$ is the output dimensionality [S1, unofficial].

**Data Structures:**
The network is implemented as a sequential stack of linear transformations and activation functions [S1, unofficial].
*   **Layer 1:** Linear transformation from $\text{in\_features}$ to $\text{hidden\_features}$ [S1, unofficial].
*   **Layers 2 to $\text{hidden\_layers}$:** Linear transformations from $\text{hidden\_features}$ to $\text{hidden\_features}$, each followed by an activation function [S1, unofficial]. There are $\text{hidden\_layers} - 1$ such hidden blocks [S1, unofficial].
*   **Output Layer:** Linear transformation from $\text{hidden\_features}$ to $\text{out\_features}$ [S1, unofficial].
*   **Parameters:**
    *   $\text{in\_features}$: int; dimensionality of input coordinates [S1, unofficial].
    *   $\text{out\_features}$: int; dimensionality of output values [S1, unofficial].
    *   $\text{hidden\_features}$: int; width of hidden layers [S1, unofficial].
    *   $\text{hidden\_layers}$: int; number of hidden layers [S1, unofficial].
    *   $\text{bias}$: bool = True; whether linear layers carry a bias [S1, unofficial].
    *   $\text{activation}$: str = "ReLU"; name of the activation function (e.g. ReLU/Tanh/GELU) [S1, unofficial].

**Algorithm:**
1.  **Preprocessing:** Clone the input coordinate tensor $z$ to create $z'$ [S1, unofficial]. Enable gradient tracking on $z'$ so the output can be differentiated with respect to the coordinates [S1, unofficial].
2.  **Forward Pass:** Pass $z'$ through the sequential network:
    $$ h_1 = \text{Activation}(W_1 z' + b_1) $$
    $$ h_i = \text{Activation}(W_i h_{i-1} + b_i), \quad \text{for } i = 2, \dots, \text{hidden\_layers} $$
    $$ y = W_{\text{out}} h_{\text{hidden\_layers}} + b_{\text{out}} $$
    Where $W_i, b_i$ are the weights and biases of the $i$-th linear layer [S1, unofficial].
3.  **Return:** Return the output $y$ and the gradient-enabled coordinate tensor $z'$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

class MLPNeuralField:
    def __init__(self, in_features, out_features, hidden_features, hidden_layers, bias=True, activation="ReLU"):
        self.in_features = in_features
        self.out_features = out_features
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        self.bias = bias
        self.activation = activation
        # Initialize weight matrices and bias vectors according to the sequential layout [S1, unofficial]
        self.W = [torch.randn(hidden_features, in_features)]
        self.b = [torch.zeros(hidden_features) if bias else None]
        for _ in range(hidden_layers - 1):
            self.W.append(torch.randn(hidden_features, hidden_features))
            self.b.append(torch.zeros(hidden_features) if bias else None)
        self.W.append(torch.randn(out_features, hidden_features))
        self.b.append(torch.zeros(out_features) if bias else None)

    def forward(self, coords):
        # Clone input coordinates and enable gradients for coordinate differentiation [S1, unofficial]
        z = coords.clone().requires_grad_(True)
        # Pass through sequential layers
        for i in range(self.hidden_layers + 1):
            z = torch.matmul(self.W[i], z)
            if self.b[i] is not None:
                z = z + self.b[i]
            if i < self.hidden_layers:
                z = self._activate(z)
        return z, coords

    def _activate(self, x):
        if self.activation == "ReLU":
            return torch.maximum(x, torch.zeros_like(x))
        elif self.activation == "Tanh":
            return torch.tanh(x)
        elif self.activation == "GELU":
            return torch.nn.functional.gelu(x)
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")
```

**Parameters and Training:**
*   **Training Steps:** Fitting an image with a ReLU-MLP requires 2000 steps, whereas SIREN reaches a sharp reconstruction in ~100 steps [S1, unofficial].
*   **Typical Values:** Not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   **Coordinate Convention:** Inputs must be normalized to $[-1, 1]$ [S1, unofficial].
*   **Gradient Requirement:** The input coordinates must be cloned with `requires_grad=True` to compute spatial derivatives (gradients/Laplacians) during the training loop [S1, unofficial].
*   **Spectral Bias:** The ReLU activation causes the network to prioritize low-frequency functions, making it difficult to reconstruct high-frequency details compared to sine-activated networks [S1, unofficial].

## Subtopics

### [MLP with Input Skips](1643-mlp-with-input-skips.md)
An MLP architecture that concatenates the original input $z$ to intermediate layers specified in `input_skips`, allowing the network to access low-level features at deeper layers. It uses skip connections similar to those in the original NeRF implementation.

### [Deformation MLP Configuration](9661-deformation-mlp-configuration.md)
The Deformation MLP Configuration defines the architecture, initialization, and hyperparameter settings for a neural network that predicts spatial deformations for dynamic volume rendering. It configures a Multi-Layer Perceptron (MLP) to map input coordinates and time to a 3D delta position vector. It sets itself apart from sibling methods by explicitly focusing on the initialization stability required for small deformation vectors and the specific layer depth/width configuration for temporal-spatial coordinate mapping.

### [Residual Block with Shortcut (ReLU MLP Extension)](10016-residual-block-with-shortcut-relu-mlp-extension.md)
This method extends the analytic marching algorithm for implicit surface reconstruction to Multi-Layer Perceptrons (MLPs) constructed with residual blocks containing shortcut connections. It enables the theoretical analysis and exact linear region partitioning of such architectures, allowing for efficient meshing via analytic marching.

### [Neural Field Vectorization (nf2vec)](24086-neural-field-vectorization-nf2vec.md)
Neural Field Vectorization (nf2vec) is a framework for embedding individual Neural Fields (NFs) into compact, fixed-size latent codes by processing their MLP weights directly, without querying the underlying field function. It solves the problem of applying standard deep learning pipelines (classification, retrieval, generation) to continuous 3D representations by converting variable-sized, high-dimensional weight matrices into a uniform vector representation. Unlike methods that require rendering images or point clouds from the NF before processing, nf2vec operates entirely in weight space, enabling constant-time inference regardless of the NF's resolution or complexity. It differs from [MLP Neural Field](1256-mlp-neural-field.md) by providing a mechanism to compress and process the field's parameters for downstream tasks, rather than just defining the field itself [G].

### MLP Decomposition Baseline
An alternative decomposition method where a neural network (MLP) with a softmax activation outputs the weights $w_{\phi n}(x)$ [S2]. It is used as a baseline to demonstrate the efficiency of Voronoi decomposition [S2]. While it has similar theoretical operation counts to Voronoi decomposition, it suffers from random memory access during integration, leading to much faster runtime growth as the number of heads increases [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** In image fitting tasks, SIREN reaches a sharp reconstruction in ~100 steps, while the ReLU-MLP does not reach the same quality in 2000 steps [S1, unofficial].
*   **Scaling:** Not given in the sources. [G]
*   **Strengths:** Simple architecture; serves as a robust baseline for comparing frequency-aware models; compatible with standard deep learning frameworks [S1, unofficial].
*   **Limitations:** Suffers from spectral bias, making it slow to converge on high-frequency details; requires significantly more training steps than SIREN for complex scenes [S1, unofficial].
*   **When to use:** When a baseline is needed for comparison; when computational resources for extensive training are available; when high-frequency detail is not the primary focus. [G]
*   **When not to use:** When fast convergence is required; when high-frequency details are critical and training time is limited. [G]

## Background
The MLP Neural Field, specifically using ReLU activations, is widely used as a baseline in neural implicit representation research to demonstrate the advantages of alternative activation functions like Sine (SIREN) [S1, unofficial]. It was employed in early differentiable rendering demonstrations to map continuous coordinates to density and color fields [S1, unofficial]. The method highlights the "spectral bias" of ReLU networks, where they struggle to represent high-frequency signals compared to periodic activations [S1, unofficial].

## Sources
[S1] Yonghao-Lee/differentiable-rendering, https://github.com/Yonghao-Lee/differentiable-rendering, fetched 2026-10-26 (unofficial)
[S2] DeRF: Decomposed Radiance Fields, https://doi.org/10.1109/cvpr46437.2021.01393, fetched 2026-10-26

# Radiance Field Prediction Network


## Overview
The Radiance Field Prediction Network (RFPN) is a neural network component that predicts volumetric density $\sigma(\mathbf{x})$ and RGB color $\mathbf{c}(\mathbf{x})$ for a 3D point $\mathbf{x}$ within a canonicalized space [S1]. It builds on [General Radiance Field Rendering via MLP](8683-general-radiance-field-rendering-via-mlp.md) by explicitly incorporating per-point latent attributes, a learned masking mechanism, and per-image appearance codes to handle view-dependent effects and lighting variations [S1]. It sets itself apart from siblings like [Visibility and Outgoing Radiance MLP](16668-visibility-and-outgoing-mlp.md) by decoupling the prediction of geometric attributes from the final radiance output via a dedicated masking network and explicit appearance conditioning [S1].

## How it works
**Inputs:**
*   Canonicalized 3D point $\mathbf{x} \in \mathbb{R}^3$ [S1].
*   Per-point predicted attributes $\alpha(\mathbf{x})$ [S1].
*   Lifted latent code $\beta(\mathbf{x})$ [S1].
*   Per-image learnable appearance code $\psi$ [S1].
*   View direction $(\theta, \phi)$, positionally encoded [S1].

**Outputs:**
*   Density value $\sigma(\mathbf{x}) \in \mathbb{R}$ [S1].
*   RGB color $\mathbf{c}(\mathbf{x}) \in \mathbb{R}^3$ [S1].

**Data Structures:**
*   The network consists entirely of fully connected (linear) layers with ReLU activation, except for the final color output [S1].
*   Hidden layer dimension is $d=64$ [S1].
*   Positional encoding for $\mathbf{x}$ uses 8 sine components [S1].
*   Positional encoding for $\alpha(\mathbf{x})$ and $\beta(\mathbf{x})$ uses a single sine component, with its frequency linearly increasing from $1k$ to $11k$ over training steps [S1].

**Steps:**
1.  **Positional Encoding:** Encode the canonicalized point $\mathbf{x}$ using 8 sine components:
    $$ \text{PE}(\mathbf{x}) = [\sin(2^0 \pi \mathbf{x}), \dots, \sin(2^7 \pi \mathbf{x})] $$
    [S1]
2.  **Attribute Encoding:** Encode the per-point attributes $\alpha(\mathbf{x})$ and $\beta(\mathbf{x})$ using a single sine component with frequency $f$, where $f$ linearly interpolates from $1000$ to $11000$ over the training steps $t$:
    $$ f(t) = 1000 + \frac{t}{T}(11000 - 1000) $$
    $$ \text{PE}_{\alpha}(\mathbf{x}) = \sin(f(t) \cdot \alpha(\mathbf{x})) $$
    $$ \text{PE}_{\beta}(\mathbf{x}) = \sin(f(t) \cdot \beta(\mathbf{x})) $$
    [S1]
3.  **Masking:** Predict a mask $m(\mathbf{x})$ from a separate masking network [S1]. Apply the mask to the encoded attributes:
    $$ \alpha'(\mathbf{x}) = m(\mathbf{x}) \odot \text{PE}_{\alpha}(\mathbf{x}) $$
    $$ \beta'(\mathbf{x}) = m(\mathbf{x}) \odot \text{PE}_{\beta}(\mathbf{x}) $$
    [S1]
4.  **Feature Combination:** Combine the encoded point $\text{PE}(\mathbf{x})$, masked attributes $\alpha'(\mathbf{x})$, and $\beta'(\mathbf{x})$ into a single feature vector [S1].
5.  **Hidden Layers:** Pass the combined vector through fully connected layers with ReLU activation [S1].
6.  **Final Prediction:** The final linear layer takes the output of the hidden layers, the per-image appearance code $\psi$, and the positionally encoded view directions $(\theta, \phi)$ as inputs [S1].
    *   Encode view direction $(\theta, \phi)$ using standard positional encoding [G].
    *   The final linear layer produces the raw density $\hat{\sigma}(\mathbf{x})$ and raw color $\hat{\mathbf{c}}(\mathbf{x})$ [S1].
7.  **Activation:** Apply a sigmoid function to the color output to constrain it to $[0, 1]$:
    $$ \mathbf{c}(\mathbf{x}) = \sigma_{\text{sig}}(\hat{\mathbf{c}}(\mathbf{x})) $$
    [S1]
    The density $\sigma(\mathbf{x})$ is output directly from the final linear layer [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class RadianceFieldPredictionNetwork(nn.Module):
    def __init__(self, d=64, num_sine_components=8, freq_start=1000, freq_end=11000):
        super().__init__()
        self.d = d
        self.num_sine_components = num_sine_components
        self.freq_start = freq_start
        self.freq_end = freq_end
        
        # Input size: 3 * num_sine_components (for x) + d (for alpha) + d (for beta)
        input_size = 3 * num_sine_components + 2 * d
        # Hidden layers: fully connected with ReLU. Exact count not specified in sources [S1].
        self.hidden_layers = nn.ModuleList([
            nn.Linear(input_size if i == 0 else d, d) for i in range(6)
        ])
        
        # Final layer input: d (hidden) + d (appearance code) + 2 * num_sine_components (view direction)
        view_dir_enc_size = 2 * num_sine_components
        final_input_size = d + d + view_dir_enc_size
        self.final_linear = nn.Linear(final_input_size, 4)  # 1 for sigma, 3 for color

    def positional_encoding(self, x, num_components):
        """Standard positional encoding using sine functions."""
        frequencies = torch.pow(2.0, torch.arange(0, num_components, device=x.device).float())
        scaled_x = x.unsqueeze(-1) * frequencies * torch.pi
        return torch.sin(scaled_x).view(x.shape[0], -1)

    def single_sine_encoding(self, x, freq):
        """Single sine component encoding with frequency freq."""
        return torch.sin(freq * x)

    def forward(self, x, alpha, beta, appearance_code, view_direction, mask, step, total_steps):
        """
        x: (N, 3) canonicalized points
        alpha: (N, d) per-point attributes
        beta: (N, d) lifted latent code
        appearance_code: (1, d) or (N, d) per-image appearance code
        view_direction: (N, 2) (theta, phi)
        mask: (N, 1) or (N, d) mask from masking network
        step: current training step
        total_steps: total training steps for frequency scheduling
        """
        # 1. Positional Encoding for x
        pe_x = self.positional_encoding(x, self.num_sine_components)
        
        # 2. Frequency scheduling for alpha and beta
        freq = self.freq_start + (self.freq_end - self.freq_start) * (step / total_steps)
        pe_alpha = self.single_sine_encoding(alpha, freq)
        pe_beta = self.single_sine_encoding(beta, freq)
        
        # 3. Masking
        masked_alpha = mask * pe_alpha
        masked_beta = mask * pe_beta
        
        # 4. Feature Combination
        features = torch.cat([pe_x, masked_alpha, masked_beta], dim=1)
        
        # 5. Hidden Layers
        h = features
        for layer in self.hidden_layers:
            h = F.relu(layer(h))
        
        # 6. Final Prediction
        pe_view = self.positional_encoding(view_direction, self.num_sine_components)
        
        # Broadcast appearance_code if needed
        if appearance_code.shape[0] == 1:
            appearance_code = appearance_code.expand(h.shape[0], -1)
            
        final_input = torch.cat([h, appearance_code, pe_view], dim=1)
        output = self.final_linear(final_input)
        
        # 7. Activation
        sigma = output[:, 0]
        color = torch.sigmoid(output[:, 1:])
        
        return sigma, color
```

**Parameters:**
*   Hidden dimension $d=64$ [S1].
*   Number of sine components for $\mathbf{x}$: 8 [S1].
*   Frequency range for $\alpha(\mathbf{x})$ and $\beta(\mathbf{x})$: $1k$ to $11k$ [S1].

**Edge Cases and Pitfalls:**
*   The appearance code $\psi$ can be discarded during evaluation [S1].
*   The model may learn spurious interpolations for controlled elements that occupy little space in the image or have insufficient annotations (e.g., fast motion, specularity) [S1].

## Subtopics

### [Inverse Rendering with Shadow Rays](23356-inverse-rendering-with-shadow-rays.md)
Augments the radiance field with explicit direct illumination terms computed via shadow rays, decoupling direct lighting from global illumination residuals.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Explicitly handles view-dependent effects and lighting variations through appearance codes and view direction conditioning [S1]. The masking network allows for selective attribute prediction [S1].
*   **Limitations:** May fail to capture fast-moving or specular elements if annotations are insufficient, leading to spurious interpolations or ignoring of such elements [S1].

## Background
The Radiance Field Prediction Network is part of the CoNeRF (Controllable Neural Radiance Fields) architecture, introduced in the paper "CoNeRF: Controllable Neural Radiance Fields" [S1]. It is designed to enable controllable novel view synthesis by separating geometric and appearance attributes [S1].

## Sources
[S1] CoNeRF: Controllable Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.01807, fetched 2026-10-26

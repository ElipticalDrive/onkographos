# Radiance Field Prediction Network


## Overview
The Radiance Field Prediction Network is a neural network component within the CoNeRF framework that predicts volumetric density $\sigma(\mathbf{x})$ and RGB color $\mathbf{c}(\mathbf{x})$ for a 3D point $\mathbf{x}$ [S1]. It builds on [General Radiance Field Rendering via MLP](8683-general-radiance-field-rendering-via-mlp.md) by explicitly incorporating per-point predicted attributes, a lifted latent code, and a per-image appearance code to handle view-dependent effects and lighting variations [S1]. It differs from its sibling [Visibility and Outgoing Radiance MLP](16668-visibility-and-outgoing-mlp.md) by relying on a masking mechanism to filter attributes and a specific positional encoding strategy for the input coordinates [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Canonicalized 3D point $\mathbf{x}$, per-point predicted attributes $\alpha(\mathbf{x})$, lifted latent code $\beta(\mathbf{x})$, per-image appearance code $\psi$, and positionally encoded view directions $(\theta, \phi)$ [S1].
*   **Outputs:** Volumetric density $\sigma(\mathbf{x})$ and RGB color $\mathbf{c}(\mathbf{x})$ [S1].

**Data Structures and Layout:**
The network consists of fully connected layers with ReLU activation [S1].
1.  **Positional Encoding:** The input point $\mathbf{x}$ is encoded using 8 sine components [S1].
2.  **Attribute Masking:** The per-point attributes $\alpha(\mathbf{x})$ and the lifted latent code $\beta(\mathbf{x})$ are masked by a mask predicted from a separate masking network [S1].
3.  **Hidden Layers:** The masked attributes and encoded point are passed through fully connected layers with ReLU activation [S1].
4.  **Final Layer:** The final linear layer takes the processed features, the appearance code $\psi$, and the positionally encoded view directions [S1].
5.  **Output Activation:** The color output is activated with a sigmoid function [S1].

**Parameters:**
*   **Positional Encoding for $\mathbf{x}$:** 8 sine components [S1].
*   **Positional Encoding for $\alpha(\mathbf{x})$ and $\beta(\mathbf{x})$:** A single sine component whose frequency contribution is linearly increased from 1k to 11k steps [S1].
*   **Hidden Layer Size:** 64 units (inferred from Figure 15 description in [S1], though exact layer count is not explicitly stated in text, the diagram shows multiple 64-unit layers) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def radiance_field_prediction_network(x, alpha_x, beta_x, psi, view_directions):
    """
    Predicts density and color from canonicalized points and attributes.
    
    Args:
        x: Canonicalized 3D point coordinates.
        alpha_x: Per-point predicted attributes.
        beta_x: Lifted latent code.
        psi: Per-image appearance code.
        view_directions: Positionally encoded view directions (theta, phi).
        
    Returns:
        sigma: Volumetric density.
        c: RGB color.
    """
    # 1. Encode point x with 8 sine components [S1]
    x_encoded = positional_encoding_sine(x, num_components=8)
    
    # 2. Encode alpha(x) and beta(x) with single component, linearly increasing frequency [S1]
    # Note: The exact implementation of "linearly increase contribution... from 1k to 11k step"
    # implies a frequency modulation during training or a specific encoding scheme.
    # Here we assume a single component encoding for the attributes.
    alpha_x_encoded = positional_encoding_sine(alpha_x, num_components=1)
    beta_x_encoded = positional_encoding_sine(beta_x, num_components=1)
    
    # 3. Mask attributes by mask predicted from masking network [S1]
    # The mask is assumed to be computed externally or passed as a pre-computed tensor.
    # In a full implementation, this would involve a call to the masking network.
    mask = compute_mask_from_network(alpha_x, beta_x) # [G] Placeholder for masking network logic
    alpha_x_masked = alpha_x_encoded * mask
    beta_x_masked = beta_x_encoded * mask
    
    # 4. Pass through fully connected layers with ReLU activation [S1]
    # Combining encoded point and masked attributes
    combined_input = concatenate(x_encoded, alpha_x_masked, beta_x_masked)
    
    # Hidden layers (size 64 as per Fig 15 [S1])
    h = relu(linear(combined_input, 64))
    h = relu(linear(h, 64))
    h = relu(linear(h, 64))
    h = relu(linear(h, 64))
    h = relu(linear(h, 64))
    h = relu(linear(h, 64))
    
    # 5. Final linear layer takes appearance code psi and view directions [S1]
    final_input = concatenate(h, psi, view_directions)
    output = linear(final_input, 4) # 3 for color, 1 for density
    
    # 6. Activate color output with sigmoid function [S1]
    c = sigmoid(output[0:3])
    sigma = output[3] # Density is typically unbounded or uses softplus, but source only specifies sigmoid for color
    
    return sigma, c
```

**Edge Cases and Pitfalls:**
*   The appearance code $\psi$ can be discarded during evaluation [S1].
*   The model may learn spurious interpolations for controlled elements that occupy little space in the image or have insufficient annotations [S1].

## Subtopics

### [Inverse Rendering with Shadow Rays](23356-inverse-rendering-with-shadow-rays.md)
Augments the radiance field with explicit direct illumination terms computed via shadow rays to improve mesh reconstruction and novel view synthesis accuracy. It decouples direct lighting from the learned global illumination residual.

### [IBL-NeRF BRDF Model](24552-ibl-nerf-brdf-model.md)
Approximates surface reflectance using a decomposed microfacet model adapted from Unreal Engine. It explicitly separates radiance into diffuse and specular components governed by physical BRDF equations.

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths and Limitations:** The model can account for visual variations that cannot be explained by the rest of the framework, such as changes in lighting, via the appearance code $\psi$ [S1]. However, it may fail to correctly render fast-moving or specular elements if annotations are insufficient, leading to learned motion blur or ignored objects [S1].
*   **When to use:** When controllable neural radiance fields are required with explicit handling of appearance variations and view-dependent effects [S1].
*   **When not to use:** When high-fidelity rendering of fast-moving specular objects is critical without careful annotation [S1].

## Background
The Radiance Field Prediction Network is part of the CoNeRF (Controllable Neural Radiance Fields) architecture [S1]. It was introduced in the paper "CoNeRF: Controllable Neural Radiance Fields" [S1].

## Sources
[S1] CoNeRF: Controllable Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.01807, fetched 2026-10-26

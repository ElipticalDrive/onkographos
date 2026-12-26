# Conditional Radiance Field with Shared Branch

Also called: CRF with Shared Branch, Modular Conditional Radiance Field

## Overview
The Conditional Radiance Field with Shared Branch is a neural radiance field architecture designed for shape and color disentanglement, enabling efficient instance-specific editing by allowing specific submodules to be fine-tuned independently [S1]. It maps a 3D location $x$, viewing direction $d$, and instance-specific latent codes to radiance $c$ and scalar density $\sigma$ [S1]. Unlike standard conditional radiance fields that concatenate all inputs into a single decoder, this method separates the geometric representation into a shared branch and an instance-specific branch, which are fused before output prediction [S1]. This modular design improves view synthesis quality (PSNR 35.79 vs 33.91 on PhotoShapes) and accelerates editing operations by reducing the number of parameters updated during optimization [S1].

## How it works
The method builds on [Latent Code Conditioning](16345-latent-code-conditioning.md) by using two distinct latent codes per instance: a shape code $z^{(s)}$ and a color code $z^{(c)}$ [S1].

**Inputs and Outputs:**
*   **Inputs:** 3D spatial coordinate $x \in \mathbb{R}^3$, viewing direction $d \in \mathbb{R}^3$, instance-specific shape code $z^{(s)} \in \mathbb{R}^{32}$, instance-specific color code $z^{(c)} \in \mathbb{R}^{32}$ [S1].
*   **Outputs:** Scalar density $\sigma \in \mathbb{R}$, radiance (color) $c \in \mathbb{R}^3$ [S1].

**Data Structures:**
The network consists of five Multi-Layer Perceptrons (MLPs), all configured identically unless specified:
*   **$F_{share}$**: Shared shape network.
*   **$F_{inst}$**: Instance-specific shape network.
*   **$F_{fuse}$**: Fusion shape network.
*   **$F_{dens}$**: Output density network (Linear layer).
*   **$F_{rad}$**: Output radiance network.
*   **Configuration**: All MLPs ($F_{share}, F_{inst}, F_{fuse}$) are 4 layers deep with 256 channels per layer, using ReLU activations, and output 256-dimensional feature vectors [S1]. $F_{dens}$ is a linear layer mapping 256 dimensions to 1. $F_{rad}$ is a 2-layer MLP mapping 256 + 32 + 3 = 291 dimensions to 3 [S1].
*   **Positional Encoding**: $\gamma(\cdot)$ denotes the standard NeRF positional encoding function [S1].

**Numbered Steps:**
1.  **Compute Shared Shape Representation:** Apply positional encoding to the spatial coordinate, $\gamma(x)$, and pass it through the shared shape network:
    $$ h_{share} = F_{share}(\gamma(x)) $$
2.  **Compute Instance-Specific Shape Representation:** Concatenate the shape code $z^{(s)}$ with the positional encoding $\gamma(x)$, and pass through the instance-specific network:
    $$ h_{inst} = F_{inst}(\text{concat}(z^{(s)}, \gamma(x))) $$
3.  **Fuse Representations:** Add the outputs of the shared and instance-specific networks, then pass the sum through the fusion network:
    $$ h_{fuse} = F_{fuse}(h_{share} + h_{inst}) $$
4.  **Predict Density:** Pass the fused feature vector through the linear density network:
    $$ \sigma = F_{dens}(h_{fuse}) $$
5.  **Predict Radiance:** Concatenate the fused feature vector $h_{fuse}$, the color code $z^{(c)}$, and the encoded viewing direction $\gamma(d)$ [S1]. Pass this concatenation through the radiance network:
    $$ c = F_{rad}(\text{concat}(h_{fuse}, z^{(c)}, \gamma(d))) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def MLP(input_dim, hidden_dim, output_dim, num_layers):
    layers = []
    for i in range(num_layers):
        in_dim = input_dim if i == 0 else hidden_dim
        out_dim = output_dim if i == num_layers - 1 else hidden_dim
        layers.append(Linear(in_dim, out_dim))
        if i < num_layers - 1:
            layers.append(ReLU())
    return Sequential(layers)

class ConditionalRadianceFieldSharedBranch:
    def __init__(self, pos_enc_dim, latent_dim=32, hidden_dim=256, depth=4):
        self.F_share = MLP(pos_enc_dim, hidden_dim, hidden_dim, depth)
        self.F_inst = MLP(latent_dim + pos_enc_dim, hidden_dim, hidden_dim, depth)
        self.F_fuse = MLP(hidden_dim, hidden_dim, hidden_dim, depth)
        self.F_dens = Linear(hidden_dim, 1)
        self.F_rad = MLP(hidden_dim + latent_dim + 3, hidden_dim, 3, 2)

    def forward(self, x, d, z_s, z_c, pos_enc_fn):
        gamma_x = pos_enc_fn(x)
        h_share = self.F_share(gamma_x)
        x_with_code = concat(z_s, gamma_x)
        h_inst = self.F_inst(x_with_code)
        h_fuse = self.F_fuse(h_share + h_inst)
        sigma = self.F_dens(h_fuse)
        gamma_d = pos_enc_fn(d)
        rad_input = concat(h_fuse, z_c, gamma_d)
        radiance = self.F_rad(rad_input)
        return sigma, radiance
```

**Parameters:**
*   Shape and color code dimension: 32 [S1].
*   MLP depth: 4 layers for $F_{share}, F_{inst}, F_{fuse}$ [S1].
*   MLP width: 256 channels [S1].
*   Optimizer: Adam [S1].
*   Training learning rate: $10^{-4}$ [S1].
*   Editing learning rate: $10^{-2}$ [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The method relies on the stability of adding $h_{share}$ and $h_{inst}$ [G]. If the magnitudes of these vectors differ significantly, the fusion may be dominated by one branch [G]. Ensure weight initialization (e.g., He or Xavier) is used to maintain similar variance across branches [G].
*   **Boundaries:** The positional encoding $\gamma(\cdot)$ must be consistent between the shared branch and the radiance branch [G]. Use the same frequency bands and scaling factors for $\gamma(x)$ and $\gamma(d)$ as used in the base NeRF implementation [S1].
*   **Degenerate Input:** If $z^{(s)}$ or $z^{(c)}$ are not provided (e.g., during inference for a new instance without optimization), the model cannot generate a specific instance [G]. The latent codes must be either pre-optimized or generated by an encoder before inference [G].

## Subtopics

### Conditional Radiance Field Training
Describes the optimization procedure for jointly learning network parameters and latent codes [G]. It sets apart the training dynamics from the architecture itself. Choose it when configuring the optimization loop for this method. [Link](15963-conditional-radiance-field-training.md)

### Conditional Radiance Field
Describes the general architecture without the specific shared branch modularization [G]. It sets apart the baseline conditional formulation from the modular variant. Choose it as the foundational reference before applying the shared branch. [Link](15965-conditional-radiance-field.md)

### Autoencoder/Autodecoder Conditioning
Describes an alternative method for acquiring latent codes via encoder/decoder pairs or direct optimization [G]. It sets apart the code acquisition strategy from the HyperNetwork approach. Choose it when latent codes are derived from input data or optimized directly per instance. [Link](12588-autoencoder-autodecoder-conditioning.md)

## Operating characteristics
*   **Time Complexity**: The shared branch allows caching of $h_{share}$ for all instances sharing the same geometry, but in the standard conditional setting, each instance has a unique $z^{(s)}$, so caching is limited [G]. However, during editing, only a subset of parameters (e.g., $z^{(s)}, z^{(c)}$ or specific MLP weights) are updated, accelerating edits by 3.2× for color and 1.9× for shape compared to full re-optimization [S1].
*   **Memory Complexity**: Requires storing two 32-dimensional latent codes per instance in addition to the network weights [S1]. The network weights are larger than a single-instance NeRF due to the modular structure, but smaller than training separate models per instance [G].
*   **Performance**: Achieves a PSNR of 35.79 on the PhotoShapes dataset, outperforming a model without the shared shape branch (33.91 PSNR) and even single-instance NeRF models trained on individual objects [S1].
*   **Strengths**: Enables efficient shape and color editing by isolating the relevant network components; improves generalization across instances [S1].
*   **Limitations**: Requires careful tuning of the modular architecture; editing requires optimization of latent codes or network weights, which can be slower than direct manipulation if not optimized [G].

## Background
The Conditional Radiance Field with Shared Branch was introduced in "Editing Conditional Radiance Fields" (2021) [S1]. It builds upon the inductive biases of positional encodings and stage-wise network design found in NeRF [S1]. The method was developed to address the need for efficient editing of 3D objects represented by neural radiance fields, allowing users to modify shape or color independently [S1]. It is particularly useful in scenarios involving collections of 3D objects where shared geometric priors can be leveraged [S1].

## Sources
[S1] Editing Conditional Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00572, fetched 2026-10-26

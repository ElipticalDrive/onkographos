# Color Prediction

Also called: Color Prediction Pipeline, MLP Render, MLP Render with Feature Encoding, MLP Render with Feature and View Positional Encoding, MLP Render with Features, MLP for volume rendering, NeRF (Neural Radiance Field), Neural Radiance Fields network, NeuralRadianceField

## Overview
Predicts the RGB color $\hat{c}$ for a 3D point $\mathbf{x}$ and viewing direction $\mathbf{v}$ [S1]. It extends its parent [MLPRender_Fea](2414-mlprender-fea.md) by explicitly incorporating geometric cues (normals and features) and applying harmonic embedding to the viewing direction [S1][S2, unofficial].

## How it works
**Inputs:** 3D point $\mathbf{x}$, viewing direction $\mathbf{v}$, unit normal $\hat{\mathbf{n}}$, feature vector $\hat{\mathbf{z}}$ [S1].
**Outputs:** RGB color $\hat{c}$ [S1].

**Data Structures:**
*   `MLPWithInputSkips`: A list of layers. For layer $i$, if $i \in \text{input\_skips}$, the input dimension is `hidden_dim + skip_dim` (concatenating current output $y$ with input $z$). Otherwise, the input dimension is `hidden_dim`. All layers output `hidden_dim` [S2, unofficial].
*   `RayBundle`: A container holding ray origins, directions, sample points, and sample lengths [S2, unofficial].

**Steps:**
1.  **Encode Position:** Apply Harmonic Embedding to $\mathbf{x}$ [S2, unofficial].
2.  **Process Position:** Pass the embedded coordinates through a position MLP with input skips [S2, unofficial].
3.  **Compute Density:** Apply a linear layer followed by ReLU to the MLP features [S2, unofficial].
4.  **Encode Direction:** Normalize $\mathbf{v}$, then apply Harmonic Embedding [S2, unofficial].
5.  **Project Features:** Apply a linear projection to the feature vector $\hat{\mathbf{z}}$ [S2, unofficial].
6.  **Concatenate:** Concatenate the encoded direction with the projected features [S2, unofficial].
7.  **Predict Color:** Pass the concatenated vector through a two-layer MLP ending in a Sigmoid activation [S1][S2, unofficial].

**Formulas:**
*   Harmonic Embedding: $\text{embed}(\mathbf{x}) = [\sin(\omega_0 2^k \mathbf{x}), \cos(\omega_0 2^k \mathbf{x})]_{k=0}^{N-1}$ optionally concatenated with $\mathbf{x}$ if `include_input` is true [S2, unofficial].
*   Color prediction function: $\hat{c} = c_\theta(\mathbf{x}, \mathbf{v}, \hat{\mathbf{n}}, \hat{\mathbf{z}})$ [S1].

**Parameters:**
*   `n_harmonic_functions_xyz`: Number of harmonic functions for position encoding [S2, unofficial].
*   `n_harmonic_functions_dir`: Number of harmonic functions for direction encoding [S2, unofficial].
*   `n_layers_xyz`: Number of layers in the position MLP [S2, unofficial].
*   `n_hidden_neurons_xyz`: Number of hidden neurons in the position MLP [S2, unofficial].
*   `append_xyz`: Tuple of layer indices where input skips are applied in the position MLP [S2, unofficial].
*   `omega0`: Scaling factor for frequencies in Harmonic Embedding, default 1.0 [S2, unofficial].
*   `logspace`: Boolean flag determining if frequencies are spaced logarithmically ($2^k$) or linearly [S2, unofficial].

**Edge Cases and Pitfalls:**
*   Precision: Harmonic embedding frequencies scale with $2^k$; large $k$ or $\omega_0$ can cause numerical overflow in trigonometric functions [S2, unofficial].
*   Boundaries: Ray directions must be normalized before encoding to avoid frequency distortion [S2, unofficial].
*   Degenerate input: If $\mathbf{v}$ is zero, normalization fails; a guard should clamp or default to a canonical direction [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def harmonic_embedding(x, n_harmonic_functions, omega0=1.0, logspace=True, include_input=True):
    freq_bands = [omega0 * (2 ** k) for k in range(n_harmonic_functions)] if logspace else [omega0 * k for k in range(1, n_harmonic_functions + 1)]
    embeds = []
    for freq in freq_bands:
        embeds.append(sin(freq * x))
        embeds.append(cos(freq * x))
    if include_input:
        embeds.append(x)
    return concatenate(embeds, axis=-1)

def linear_layer(x, weight, bias=None):
    out = matmul(x, transpose(weight))
    if bias is not None:
        out = out + bias
    return out

def mlp_with_skips(x_original, layers, input_skips, hidden_dim):
    h = x_original
    for i, (weight, bias) in enumerate(layers):
        if i in input_skips:
            h = concatenate([h, x_original], axis=-1)
        h = linear_layer(h, weight, bias)
    return h

def color_prediction(x, v, n_hat, z_hat, config):
    x_embed = harmonic_embedding(x, config['n_harmonic_functions_xyz'], config['omega0'], config['logspace'])
    h = mlp_with_skips(x_embed, config['position_mlp_layers'], config['append_xyz'], config['n_hidden_neurons_xyz'])
    density = relu(linear_layer(h, config['density_weight'], config['density_bias']))
    v_norm = normalize(v, axis=-1)
    v_embed = harmonic_embedding(v_norm, config['n_harmonic_functions_dir'], config['omega0'], config['logspace'])
    z_proj = linear_layer(z_hat, config['feature_proj_weight'], config['feature_proj_bias'])
    concat_input = concatenate([v_embed, z_proj], axis=-1)
    color = mlp_with_skips(concat_input, config['color_mlp_layers'], [], config['n_hidden_neurons_color'])
    color = sigmoid(color)
    return color, density
```

## Operating characteristics
Not given in the sources.

## Background
Originated in NeRF [S2, unofficial]. Used in MonoSDF for monocular geometric cues [S1].

## Sources
[S1] MonoSDF: Exploring Monocular Geometric Cues for Neural Implicit Surface Reconstruction, https://doi.org/10.52202/068431-1814, fetched 2026-10-26
[S2] VKSingh03/Volume-Rendering-and-NeRF, https://github.com/VKSingh03/Volume-Rendering-and-NeRF, fetched 2026-11-02 (unofficial)

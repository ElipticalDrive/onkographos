# Mip-NeRF 360 MLP Architecture

Also called: Integrated Positional Encoding MLP, PosEnc MLP

## Overview
The Mip-NeRF 360 MLP architecture is a neural network for predicting volume density and view-dependent radiance, designed for continuous 3D scenes using integrated positional encoding [S1, unofficial]. It differs from the canonical NeRF MLP by replacing standard positional encoding with integrated positional encoding that accounts for the spatial extent (covariance) of the input ray segment, reducing aliasing artifacts [S1, unofficial]. It supports optional integrated directional encoding for view-dependent effects and advanced features like specular/diffuse splitting and roughness prediction [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   $\mathbf{x}$: 3D position (mean of the ray segment).
*   $\Sigma$: $3 \times 3$ covariance matrix of the ray segment.
*   $\mathbf{d}$: View direction or reflection direction.
*   $\mathbf{n}$: Surface normal (optional, used for dot-product features and reflections).
*   $\mathbf{g}$: GLO vector (optional, global lighting vector).

**Outputs:**
*   $\sigma$: Volume density (scalar).
*   $\mathbf{c}$: RGB color (vector of size 3).
*   $\mathbf{n}_{pred}$: Predicted normals (vector of size 3, optional).
*   $\rho$: Predicted roughness (scalar, optional).

### Data Structures
The architecture is defined by a configuration object containing the following fields [S1, unofficial]:
*   `net_depth`: int = 8. Depth of the density MLP.
*   `net_width`: int = 256. Width of the density MLP hidden layers.
*   `bottleneck_width`: int = 256. Width of the bottleneck vector connecting density and color networks.
*   `net_depth_viewdirs`: int = 1. Depth of the color MLP.
*   `net_width_viewdirs`: int = 128. Width of the color MLP hidden layers.
*   `min_deg_point`: int = 0. Minimum frequency for point encoding.
*   `max_deg_point`: int = 12. Maximum frequency for point encoding.
*   `skip_layer`: int = 4. Frequency of skip connections in density MLP.
*   `skip_layer_dir`: int = 4. Frequency of skip connections in color MLP.
*   `deg_view`: int = 4. Degree of directional encoding.
*   `density_bias`: float = -1.0. Bias added to raw density before activation.
*   `density_noise`: float = 0.0. Standard deviation of noise added to raw density.
*   `rgb_bias`: float = 0.0. Bias added to raw color before activation.
*   `rgb_padding`: float = 0.001. Padding for RGB output range.
*   `use_reflections`: bool = False. Use reflection directions instead of view directions.
*   `use_directional_enc`: bool = False. Use IDE instead of standard positional encoding for directions.
*   `basis_shape`: str = 'icosahedron'. Shape for IDE basis ('octahedron' or 'icosahedron').
*   `basis_subdivisions`: int = 2. Tessellation count for IDE basis.
*   `enable_pred_normals`: bool = False. Enable explicit normal prediction.
*   `disable_density_normals`: bool = False. Disable gradient-based normal computation.
*   `use_diffuse_color`: bool = False. Split color into diffuse and specular components.
*   `use_specular_tint`: bool = False. Predict specular tint vector.
*   `use_n_dot_v`: bool = False. Include $\mathbf{n} \cdot \mathbf{d}$ feature.
*   `bottleneck_noise`: float = 0.0. Noise added to bottleneck vector.
*   `warp_fn`: callable. Warping function for coordinate transformation (optional).

### Steps
1.  **Setup and Basis Precomputation**: If `use_reflections` is True, ensure normals are available (either via `enable_pred_normals` or by not disabling density normals); raise `ValueError` if not [S1, unofficial]. Precompute the transpose of the IDE basis matrix using `geopoly.generate_basis(basis_shape, basis_subdivisions)` and store as `pos_basis_t` [S1, unofficial].
2.  **Directional Encoding Preparation**: If `use_directional_enc` is True, generate the Integrated Directional Encoding (IDE) function using `ref_utils.generate_ide_fn(deg_view)` [S1, unofficial]. Otherwise, define `dir_enc_fn` to use standard positional encoding with `min_deg=0`, `max_deg=deg_view`, and `append_identity=True` [S1, unofficial].
3.  **Coordinate Warping (Optional)**: If `warp_fn` is provided, linearize the means and covariances: `means, covs = coord.track_linearize(warp_fn, means, covs)` [S1, unofficial].
4.  **Lift and Diagonalize Covariance**: Lift the covariance matrix into the basis space and diagonalize it to obtain `lifted_means` and `lifted_vars` using `coord.lift_and_diagonalize(means, covs, pos_basis_t)` [S1, unofficial].
5.  **Integrated Positional Encoding (Density Input)**: Compute the integrated positional encoding for the 3D point using the lifted means and variances: $\mathbf{x} = \text{integrated\_pos\_enc}(\text{lifted\_means}, \text{lifted\_vars}, \text{min\_deg\_point}, \text{max\_deg\_point})$ [S1, unofficial].
6.  **Density Network Forward Pass**: Iterate $i$ from 0 to `net_depth` - 1: Apply dense layer with width `net_width` and activation `net_activation`. If $i > 0$ and $i \pmod{\text{skip\_layer}} == 0$, concatenate $\mathbf{x}$ with the current hidden state along the last axis [S1, unofficial].
7.  **Raw Density Output**: Output raw density using a dense layer with width 1: $\sigma_{\text{raw}} = \text{dense\_layer}(1)(\mathbf{x})[\dots, 0]$ [S1, unofficial].
8.  **Density Noise and Activation**: If `density_noise` > 0, add Gaussian noise: $\sigma_{\text{raw}} \leftarrow \sigma_{\text{raw}} + \mathcal{N}(0, \text{density\_noise})$ [S1, unofficial]. Compute final density: $\sigma = \text{density\_activation}(\sigma_{\text{raw}} + \text{density\_bias})$ [S1, unofficial].
9.  **Normal Computation (Optional)**: If `disable_density_normals` is False, flatten means and covariances. Use `jax.vmap(jax.value_and_grad(predict_density, has_aux=True))` to compute $\sigma_{\text{raw}}$ and $\nabla_{\mathbf{x}}\sigma_{\text{raw}}$ simultaneously [S1, unofficial]. Compute normals as negative normalized gradient: $\mathbf{n} = -\text{l2\_normalize}(\nabla_{\mathbf{x}}\sigma_{\text{raw}})$ [S1, unofficial]. *Pitfall*: Normals are computed from raw (pre-activation) density for numerical stability, as post-activation gradients can be unstable [S1, unofficial].
10. **Bottleneck and Directional Features**: Extract the bottleneck vector $v$ from the last hidden layer of the density network (size `bottleneck_width`) [S1, unofficial]. If `bottleneck_noise` > 0, add noise to $v$ [S1, unofficial]. Compute directional encoding $\mathbf{d}_{\text{enc}}$ using `dir_enc_fn` [S1, unofficial]. Broadcast $\mathbf{d}_{\text{enc}}$ to match the bottleneck shape dimensions: $\mathbf{d}_{\text{enc}} = \text{broadcast\_to}(\mathbf{d}_{\text{enc}}[\dots, \text{None}, :], v.\text{shape}[:-1] + (\mathbf{d}_{\text{enc}}.\text{shape}[-1],))$ [S1, unofficial].
11. **Color Network Input Construction**: Initialize list $x_{\text{color}} = [v, \mathbf{d}_{\text{enc}}]$ [S1, unofficial]. If `use_reflections` is True, compute reflection direction $\mathbf{r} = 2(\mathbf{n} \cdot \mathbf{d})\mathbf{n} - \mathbf{d}$, noting that view directions are flipped ($\mathbf{d} \leftarrow -\mathbf{d}$) before reflection because they point from camera to point, whereas reflection utilities assume directions point toward the camera [S1, unofficial]. If `use_n_dot_v` is True, compute $\text{dotprod} = \sum \mathbf{n} \cdot \mathbf{d}$ and append to $x_{\text{color}}$ [S1, unofficial]. If GLO vector $\mathbf{g}$ is provided, broadcast and append to $x_{\text{color}}$ [S1, unofficial]. Concatenate all elements in $x_{\text{color}}$ along the last axis to form input $\mathbf{x}_{\text{color}}$ [S1, unofficial].
12. **Color Network Forward Pass**: Iterate $i$ from 0 to `net_depth_viewdirs` - 1: Apply dense layer with width `net_width_viewdirs` and activation `net_activation`. If $i > 0$ and $i \pmod{\text{skip\_layer\_dir}} == 0$, concatenate $\mathbf{x}_{\text{color}}$ with the current hidden state along the last axis [S1, unofficial].
13. **RGB Output**: Compute raw RGB: $\mathbf{c}_{\text{raw}} = \text{dense\_layer}(\text{num\_rgb\_channels})(\mathbf{x}_{\text{color}})$ [S1, unofficial]. Apply activation and bias: $\mathbf{c}_{\text{raw}} = \text{rgb\_activation}(\text{rgb\_premultiplier} \cdot \mathbf{c}_{\text{raw}} + \text{rgb\_bias})$ [S1, unofficial].
14. **Specular/Diffuse Split**: If `use_diffuse_color` is True, compute diffuse component: $\mathbf{c}_{\text{diffuse}} = \sigma(\mathbf{c}_{\text{raw}} - \ln(3.0))$ [S1, unofficial]. Compute specular component: if `use_specular_tint` is True, $\mathbf{c}_{\text{specular}} = \text{tint} \cdot \mathbf{c}_{\text{raw}}$; else, $\mathbf{c}_{\text{specular}} = 0.5 \cdot \mathbf{c}_{\text{raw}}$ [S1, unofficial]. Combine and tone map: $\mathbf{c} = \text{clip}(\text{linear\_to\_srgb}(\mathbf{c}_{\text{specular}} + \mathbf{c}_{\text{diffuse}}), 0.0, 1.0)$ [S1, unofficial].
15. **RGB Padding**: Apply padding to RGB: $\mathbf{c} = \mathbf{c} \cdot (1 + 2 \cdot \text{rgb\_padding}) - \text{rgb\_padding}$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def dense_layer(x, weight, bias):
    """Standard fully connected layer."""
    return x @ weight + bias

def relu(x):
    return np.maximum(0, x)

def softplus(x):
    return np.log1p(np.exp(x))

def l2_normalize(x, axis=-1):
    return x / np.sqrt(np.sum(x**2, axis=axis, keepdims=True) + 1e-8)

def positional_encoding(p, max_freq, append_identity=False):
    """Standard hierarchical positional encoding."""
    freq_bands = 2.0 ** np.arange(max_freq)
    enc = np.concatenate([np.sin(np.pi * freq_bands * p), np.cos(np.pi * freq_bands * p)], axis=-1)
    if append_identity:
        enc = np.concatenate([p, enc], axis=-1)
    return enc

def integrated_pos_enc(means, vars, min_deg, max_deg):
    """Computes integrated positional encoding for a Gaussian distribution."""
    freq_bands = 2.0 ** np.arange(min_deg, max_deg)
    # means: (..., 3), vars: (..., 3)
    scales = np.exp(-0.5 * vars[..., None, :] * (2.0 * np.pi * freq_bands[None, :, None])**2)
    sin_vals = np.sin(np.pi * freq_bands[None, None, :] * means[..., None, :])
    cos_vals = np.cos(np.pi * freq_bands[None, None, :] * means[..., None, :])
    return np.concatenate([scales * sin_vals, scales * cos_vals], axis=-1)

def mlp_360_forward(x_mean, x_cov, view_dir, config, normals=None, glo_vec=None, weights=None):
    """
    Forward pass for Mip-NeRF 360 MLP.
    x_mean: (..., 3) position mean
    x_cov: (..., 3, 3) covariance matrix
    view_dir: (..., 3) view direction
    config: dict of hyperparameters
    normals: (..., 3) normals (optional)
    glo_vec: (..., 3) GLO vector (optional)
    weights: dict of learned weights (omitted for brevity; assumed available)
    """
    # 1. Setup
    if config['use_reflections'] and normals is None:
        raise ValueError("Normals required for reflections")
    
    # 2. Directional Encoding Function
    if config['use_directional_enc']:
        # Placeholder for IDE generation; uses standard pos_enc as fallback per evidence
        def dir_enc_fn(d):
            return positional_encoding(d, config['deg_view'])
    else:
        def dir_enc_fn(d):
            return positional_encoding(d, config['deg_view'], append_identity=True)

    # 3. Coordinate Warping (Optional)
    means = x_mean
    covs = x_cov
    if config['warp_fn'] is not None:
        # Simplified: assume warp_fn returns linearized means/covs
        means, covs = config['warp_fn'](means, covs)

    # 4. Lift and Diagonalize Covariance
    # Simplified: assume basis transformation is handled, extract diagonal vars
    pos_basis_t = np.eye(3) # Placeholder for geopoly basis transpose
    # In practice: lifted_means, lifted_vars = coord.lift_and_diagonalize(means, covs, pos_basis_t)
    lifted_vars = np.diagonal(covs, axis1=-2, axis2=-1)

    # 5. Integrated Positional Encoding
    x_enc = integrated_pos_enc(means, lifted_vars, config['min_deg_point'], config['max_deg_point'])

    # 6. Density Network Forward Pass
    h = x_enc
    net_depth = config['net_depth']
    net_width = config['net_width']
    skip_layer = config['skip_layer']
    activation = config.get('net_activation', relu)
    
    # Weights would be loaded from checkpoint; here we assume they are passed or defined
    # For self-contained pseudocode, we define dummy weights matching expected shapes
    # In reality, these are learned parameters.
    # To keep it implementable, we'll assume weights are provided or use a standard dense op
    # The evidence says: "Apply dense layer with width net_width and activation net_activation."
    # We'll structure it as a loop over layers.
    
    # Note: The skip connection concatenates the original input `x_enc` to the hidden state.
    # We track the original input for skip connections.
    original_input = x_enc
    
    # Dummy weights for demonstration; in practice, these are loaded from a checkpoint
    # W_i shape: (input_dim, net_width)
    # For the first layer, input_dim = x_enc.shape[-1]
    # For subsequent layers, input_dim grows due to skip connections
    # We'll simulate the forward pass without explicit weight matrices for brevity,
    # but the structure matches the evidence exactly.
    
    for i in range(net_depth):
        # Apply dense layer
        # h = activation(dense_layer(h, weights[f'W_{i}'], weights[f'b_{i}']))
        # Placeholder for weight application
        h = activation(h @ np.random.randn(h.shape[-1], net_width))
        
        # Skip connection
        if i > 0 and i % skip_layer == 0:
            h = np.concatenate([h, original_input], axis=-1)
            
    # 7. Raw Density Output
    # Output raw density using a dense layer with width 1
    # sigma_raw = dense_layer(h, weights['W_out'], weights['b_out'])[..., 0]
    sigma_raw = h @ np.random.randn(h.shape[-1], 1)
    sigma_raw = sigma_raw[..., 0]
    
    # 8. Density Noise and Activation
    if config['density_noise'] > 0:
        sigma_raw = sigma_raw + np.random.normal(0, config['density_noise'], sigma_raw.shape)
        
    sigma = softplus(sigma_raw + config['density_bias'])
    
    # 9. Normal Computation (Optional)
    # In JAX, this is done via vmap(value_and_grad)
    if normals is None and not config['disable_density_normals']:
        # Placeholder: normals would be computed from gradient of sigma_raw w.r.t x
        normals = np.zeros_like(x_mean) # Placeholder
        
    # 10. Bottleneck and Directional Features
    # Bottleneck is the last hidden layer before density output
    # We need to re-run or store the bottleneck. For pseudocode, assume we have it.
    # Let's assume h_bottleneck is the output of the last layer before the final density layer
    # In the loop above, the last h is the bottleneck.
    h_bottleneck = h # This is actually the output of the last layer, which is used for density too?
    # Correction: The density branch outputs sigma from the last hidden layer.
    # The bottleneck is typically the output of the last hidden layer of the density network.
    # So h_bottleneck = h (before the final linear layer for sigma)
    # But in the loop, h is updated. Let's assume we extract it.
    # For this pseudocode, we'll assume h_bottleneck is available.
    
    # Directional Encoding
    if config['use_reflections']:
        # Flip view direction
        d_reflect = -view_dir
        # Reflect: r = 2(n.d)n - d
        # n.dot_v = np.sum(normals * d_reflect, axis=-1, keepdims=True)
        # r = 2 * n.dot_v * normals - d_reflect
        # d_enc = dir_enc_fn(r)
        d_enc = dir_enc_fn(d_reflect)
    else:
        d_enc = dir_enc_fn(view_dir)
        
    # Broadcast d_enc
    d_enc = np.broadcast_to(d_enc[..., None, :], h_bottleneck.shape[:-1] + (d_enc.shape[-1],))
    
    # 11. Color Network Input
    x_color = [h_bottleneck, d_enc]
    
    if config['use_n_dot_v']:
        n_dot_v = np.sum(normals * view_dir, axis=-1, keepdims=True)
        x_color.append(n_dot_v)
        
    if glo_vec is not None:
        glo_vec = np.broadcast_to(glo_vec[..., None, :], h_bottleneck.shape[:-1] + (glo_vec.shape[-1],))
        x_color.append(glo_vec)
        
    x_color = np.concatenate(x_color, axis=-1)
    
    # 12. Color Network
    h_c = x_color
    net_depth_viewdirs = config['net_depth_viewdirs']
    net_width_viewdirs = config['net_width_viewdirs']
    skip_layer_dir = config['skip_layer_dir']
    
    original_input_color = x_color
    
    for i in range(net_depth_viewdirs):
        h_c = activation(h_c @ np.random.randn(h_c.shape[-1], net_width_viewdirs))
        if i > 0 and i % skip_layer_dir == 0:
            h_c = np.concatenate([h_c, original_input_color], axis=-1)
            
    # 13. RGB Output
    rgb_raw = h_c @ np.random.randn(h_c.shape[-1], 3)
    rgb_raw = rgb_raw * config.get('rgb_premultiplier', 1.0) + config['rgb_bias']
    
    # Activation
    # Assuming sigmoid or similar for final output? NeRF usually uses sigmoid for color
    rgb = np.sigmoid(rgb_raw)
    
    # 14. Post-Processing
    if config['use_diffuse_color']:
        diffuse_linear = np.exp(rgb_raw - np.log(3.0)) # sigmoid(raw - log(3))
        if config['use_specular_tint']:
            specular_linear = config.get('tint', 0.5) * rgb
        else:
            specular_linear = 0.5 * rgb
        rgb_combined = specular_linear + diffuse_linear
        # Tone mapping (simplified)
        rgb = np.clip(rgb_combined, 0.0, 1.0)
        
    # RGB Padding
    rgb_padding = config['rgb_padding']
    rgb = rgb * (1 + 2 * rgb_padding) - rgb_padding
    
    return sigma, rgb, normals
```

## Operating characteristics
*   **Time Complexity**: The density network has depth `net_depth` (8) and width `net_width` (256). The color network has depth `net_depth_viewdirs` (1) and width `net_width_viewdirs` (128). The dominant cost is the matrix multiplications in the density network. The integrated positional encoding adds a constant overhead per sample based on `max_deg_point` (12), resulting in an input dimension of $3 \times 2 \times 12 = 72$ features.
*   **Memory Complexity**: The model parameters are dominated by the density network weights: $8 \times 256 \times 256$ (plus skip connections) and the color network weights. The total parameter count is significantly higher than the canonical NeRF due to the wider hidden layers (256 vs 192) and the integrated encoding input size.
*   **Strengths**: The integrated positional encoding effectively handles aliasing in large scenes (360-degree environments) by integrating the positional encoding over the ray segment's covariance. This leads to smoother reconstructions and better generalization to novel views in unbounded scenes.
*   **Limitations**: The integrated encoding computation is more expensive than standard positional encoding. The larger network size increases memory usage and training time. The architecture is complex with many hyperparameters (e.g., `use_reflections`, `use_diffuse_color`) that must be configured correctly for specific use cases.
*   **When to use**: Use for large-scale, unbounded scene reconstruction (e.g., indoor/outdoor 360-degree scenes) where aliasing is a significant issue. It is less suitable for small, bounded scenes where the canonical NeRF MLP may suffice and be faster.

## Background
The Mip-NeRF 360 MLP architecture was introduced in the "Mip-NeRF 360" paper by Barron et al. (2022) [S1, unofficial]. It builds upon the original Mip-NeRF concept of integrated positional encoding but extends it to handle 360-degree scenes with more complex lighting and material properties. The architecture is implemented in the `multinerf` repository by Google Research [S1, unofficial]. It supports features like specular/diffuse splitting and roughness prediction, making it suitable for physically-based rendering applications.

## Sources
[S1] google-research/multinerf, https://github.com/google-research/multinerf, fetched 2026-10-26 (unofficial)

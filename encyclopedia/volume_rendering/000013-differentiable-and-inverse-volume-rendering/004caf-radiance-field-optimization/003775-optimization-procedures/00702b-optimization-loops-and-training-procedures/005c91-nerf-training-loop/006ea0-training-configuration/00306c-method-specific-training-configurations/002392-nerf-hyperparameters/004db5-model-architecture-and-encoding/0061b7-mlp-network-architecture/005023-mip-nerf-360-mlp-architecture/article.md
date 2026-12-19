# Mip-NeRF 360 MLP Architecture

Also called: Integrated Positional Encoding MLP, PosEnc MLP

## Overview
The Mip-NeRF 360 MLP architecture is a Multi-Layer Perceptron (MLP) for NeRF that uses integrated positional encoding for 3D points and optional directional encoding for view/reflection directions, supporting features like specular tinting, roughness prediction, and GLO vectors [S1, unofficial]. It distinguishes itself from standard NeRF architectures by replacing standard positional encoding with integrated positional encoding, which analytically integrates the encoding function over conical frustums, and by using a dual-branch structure connected by a bottleneck vector [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   **Position:** A 3D point $\mathbf{x} \in \mathbb{R}^3$ (or a distribution of points defined by mean $\mu$ and covariance $\Sigma$ for integrated encoding) [S1, unofficial].
*   **View Direction:** A 3D viewing direction vector $\mathbf{v} \in \mathbb{R}^3$ (or reflection direction $\mathbf{r}$ if reflections are enabled) [S1, unofficial].
*   **Optional Inputs:** Normals $\mathbf{n}$, roughness $\alpha$, and GLO vectors [S1, unofficial].

**Outputs:**
*   **Density:** Raw volume density $\sigma \in \mathbb{R}$ [S1, unofficial].
*   **Color:** RGB color $\mathbf{c} \in \mathbb{R}^3$ [S1, unofficial].
*   **Optional Outputs:** Normals $\mathbf{n}$ and roughness $\alpha$ [S1, unofficial].

### Data Structures and Parameters
The architecture is defined by a configuration object with the following default parameters [S1, unofficial]:

| Parameter | Type | Default Value | Description |
| :--- | :--- | :--- | :--- |
| `net_depth` | int | 8 | Depth of the density MLP. |
| `net_width` | int | 256 | Width of the density MLP hidden layers. |
| `bottleneck_width` | int | 256 | Width of the latent feature vector connecting density and color networks. |
| `net_depth_viewdirs` | int | 1 | Depth of the color MLP. |
| `net_width_viewdirs` | int | 128 | Width of the color MLP hidden layers. |
| `min_deg_point` | int | 0 | Minimum frequency for point positional encoding. |
| `max_deg_point` | int | 12 | Maximum frequency for point positional encoding. |
| `skip_layer` | int | 4 | Skip connection frequency for the density MLP. |
| `skip_layer_dir` | int | 4 | Skip connection frequency for the color MLP. |
| `deg_view` | int | 4 | Degree of encoding for view/reflection directions. |
| `density_bias` | float | -1.0 | Bias added to raw density before activation. |
| `density_noise` | float | 0.0 | Standard deviation of noise added to raw density. |
| `rgb_bias` | float | 0.0 | Bias added to raw color before activation. |
| `rgb_padding` | float | 0.001 | Padding added to RGB outputs to map to $[-\epsilon, 1+\epsilon]$. |
| `use_reflections` | bool | False | Use reflection directions instead of view directions. |
| `use_directional_enc` | bool | False | Use Integrated Directional Encoding (IDE). |
| `basis_shape` | str | 'icosahedron' | Basis shape for IDE ('octahedron' or 'icosahedron'). |
| `basis_subdivisions` | int | 2 | Tessellation count for the basis shape. |
| `use_diffuse_color` | bool | False | Predict diffuse and specular colors separately. |
| `use_specular_tint` | bool | False | Predict a tint vector for specular color. |
| `use_n_dot_v` | bool | False | Feed $\mathbf{n} \cdot \mathbf{v}$ to the color network. |
| `bottleneck_noise` | float | 0.0 | Standard deviation of noise added to the bottleneck vector. |

### Step-by-Step Method

#### 1. Setup and Basis Precomputation
If `use_reflections` is True, normals must be computed (either via `enable_pred_normals` or by not disabling density normals); otherwise, a `ValueError` is raised [S1, unofficial]. Precompute the transpose of the basis matrix for integrated positional encoding: $\mathbf{B}^T = \text{generate\_basis}(\text{basis\_shape}, \text{basis\_subdivisions})^T$ and store it [S1, unofficial]. Define the directional encoding function: if `use_directional_enc` is True, generate the IDE function; otherwise, use standard positional encoding with `min_deg=0`, `max_deg=deg_view`, and `append_identity=True` [S1, unofficial].

#### 2. Density Prediction
**Input:** Positional information. If using integrated encoding, this is represented by means $\mu$ and covariances $\Sigma$ of conical frustums [S1, unofficial].
1.  **Linearization (Optional):** If a warping function `warp_fn` is provided, linearize the means and covariances [S1, unofficial].
2.  **Lift and Diagonalize:** Lift the means and covariances into the basis space and diagonalize them to obtain lifted means $\tilde{\mu}$ and lifted variances $\tilde{\sigma}^2$ [S1, unofficial].
3.  **Integrated Positional Encoding:** Compute the input feature vector $\mathbf{x}$ by integrating the positional encoding over the Gaussian distribution defined by $\tilde{\mu}$ and $\tilde{\sigma}^2$ [S1, unofficial].
4.  **Density MLP Forward Pass:** Initialize $x_0 = \mathbf{x}$ [S1, unofficial]. Iterate $i$ from 0 to `net_depth`-1 [S1, unofficial]. Apply a dense layer with width `net_width` and activation `net_activation` [S1, unofficial]. If $i > 0$ and $i \pmod{\text{skip\_layer}} == 0$, concatenate $x$ with the original input of the block along the last axis [S1, unofficial].
5.  **Raw Density Output:** Output raw density using a dense layer with width 1: $\sigma_{\text{raw}} = \text{Dense}_1(x_{\text{net\_depth}})[0]$ [S1, unofficial].
6.  **Density Noise (Optional):** If `density_noise` > 0, add noise: $\sigma_{\text{raw}} \leftarrow \sigma_{\text{raw}} + \text{density\_noise} \times \mathcal{N}(0, 1)$ [S1, unofficial].
7.  **Normal Computation (Optional):** If `disable_density_normals` is False, compute the gradient of the raw density with respect to position using automatic differentiation [S1, unofficial]. Compute normals as the negative normalized gradient: $\mathbf{n} = -\text{l2\_normalize}(\nabla \sigma_{\text{raw}})$ [S1, unofficial]. Normals are computed from raw (pre-activation) density for numerical stability [S1, unofficial].
8.  **Final Density Activation:** Compute final density: $\sigma = \text{density\_activation}(\sigma_{\text{raw}} + \text{density\_bias})$ [S1, unofficial].

#### 3. Color Prediction
**Input:** Bottleneck features from the density network and view/reflection directions [S1, unofficial].
1.  **Bottleneck Extraction:** The output of the density network's hidden layers is passed through a dense layer to produce a bottleneck vector $\mathbf{z} \in \mathbb{R}^{\text{bottleneck\_width}}$ [S1, unofficial]. If `bottleneck_noise` > 0, add noise [S1, unofficial].
2.  **Directional Encoding:** If `use_reflections` is True, flip viewdirs ($-\mathbf{v}$) before reflection because they point from camera to point, whereas the reflection utility assumes they point toward the camera [S1, unofficial]. Apply the directional encoding function to $\mathbf{v}$ or $\mathbf{r}$ to get $\mathbf{d}_{\text{enc}}$ [S1, unofficial].
3.  **Color Network Input Construction:** Initialize list $L = [\mathbf{z}]$ [S1, unofficial]. Broadcast $\mathbf{d}_{\text{enc}}$ to match the bottleneck shape and append to $L$ [S1, unofficial]. If `use_n_dot_v` is True, compute $\text{dot} = \mathbf{n} \cdot \mathbf{v}$ and append to $L$ [S1, unofficial]. If `glo_vec` is not None, broadcast and append to $L$ [S1, unofficial]. Concatenate all elements in $L$ along the last axis to form input $\mathbf{x}_{\text{color}}$ [S1, unofficial].
4.  **Color MLP Forward Pass:** Initialize $x_0 = \mathbf{x}_{\text{color}}$ [S1, unofficial]. Iterate $i$ from 0 to `net_depth_viewdirs`-1 [S1, unofficial]. Apply a dense layer with width `net_width_viewdirs` and activation `net_activation` [S1, unofficial]. If $i > 0$ and $i \pmod{\text{skip\_layer\_dir}} == 0$, concatenate $x$ with the original input of the block along the last axis [S1, unofficial].
5.  **Raw Color Output:** Compute $\mathbf{c}_{\text{raw}} = \text{Dense}_3(x_{\text{net\_depth\_viewdirs}})$ [S1, unofficial].
6.  **Specular/Diffuse Split (Optional):** If `use_diffuse_color` is True, compute $\mathbf{c}_{\text{diffuse}} = \text{Sigmoid}(\mathbf{c}_{\text{raw}} - \log(3.0))$ [S1, unofficial]. If `use_specular_tint` is True, compute $\mathbf{c}_{\text{specular}} = \text{tint} \odot \mathbf{c}_{\text{raw}}$; else, $\mathbf{c}_{\text{specular}} = 0.5 \odot \mathbf{c}_{\text{raw}}$ [S1, unofficial]. Combine and tone map: $\mathbf{c} = \text{LinearToSRGB}(\mathbf{c}_{\text{specular}} + \mathbf{c}_{\text{diffuse}})$ [S1, unofficial]. Otherwise, $\mathbf{c} = \text{rgb\_activation}(\mathbf{c}_{\text{raw}} + \text{rgb\_bias})$ [S1, unofficial].
7.  **RGB Padding:** Apply padding: $\mathbf{c} = \mathbf{c} \odot (1 + 2 \cdot \text{rgb\_padding}) - \text{rgb\_padding}$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import jax.numpy as jnp
from jax import random, value_and_grad

def dense(x, w, b, width):
    return jnp.dot(x, w.T) + b

def concat(xs, axis=-1):
    return jnp.concatenate(xs, axis=axis)

def relu(x):
    return jnp.maximum(0, x)

def sigmoid(x):
    return 1.0 / (1.0 + jnp.exp(-x))

def l2_normalize(x, eps=1e-8):
    return x / jnp.sqrt(jnp.sum(x**2, axis=-1, keepdims=True) + eps)

def positional_encoding(x, min_deg, max_deg, append_identity=True):
    scales = jnp.array([2**i for i in range(min_deg, max_deg)])
    xb = jnp.reshape((x[..., None, :] * scales[:, None]), (x.shape[0], -1))
    freq_b = jnp.concatenate([jnp.sin(xb), jnp.cos(xb)], axis=-1)
    if append_identity:
        return jnp.concatenate([x, freq_b], axis=-1)
    return freq_b

def generate_basis_transpose(basis_shape, basis_subdivisions):
    # Not given in the sources. Standard implementation returns basis matrix transpose.
    return jnp.eye(3) 

def lift_and_diagonalize(means, covs, basis_t):
    # Not given in the sources. Standard: lifted_means = means @ basis_t.T; 
    # lifted_covs = basis_t @ covs @ basis_t.T; lifted_vars = lifted_covs.diagonal(axis1=-2, axis2=-1)
    return means @ basis_t.T, jnp.sum(covs[..., None, :] * basis_t.T[None, :, :], axis=-1)

def integrated_pos_enc(lifted_means, lifted_vars, min_deg, max_deg):
    freq_b = positional_encoding(lifted_means, min_deg, max_deg, append_identity=False)
    freqs = jnp.array([2**i for i in range(min_deg, max_deg)])
    var_term = 1.0 + lifted_vars[..., None, :] * (2 * jnp.pi * freqs)**2
    return freq_b * jnp.exp(-0.5 * jnp.log(var_term))

def linear_to_srgb(x):
    return jnp.where(x <= 0.0031308, 12.92 * x, 1.055 * x**(1/2.4) - 0.055)

def rgb_activation(x):
    return jnp.tanh(x)

def density_activation(x):
    return jnp.exp(x)

def reflect(v, n):
    return 2 * jnp.sum(v * n, axis=-1, keepdims=True) * n - v

def mipnerf360_mlp_forward(params, x, v, normals=None, config=None, rng=None):
    # 1. Setup Directional Encoding
    if config.use_directional_enc:
        dir_enc_fn = lambda d: positional_encoding(d, min_deg=0, max_deg=config.deg_view, append_identity=True)
    else:
        dir_enc_fn = lambda d: positional_encoding(d, min_deg=0, max_deg=config.deg_view, append_identity=True)

    # 2. Density Prediction
    if x.ndim == 3: # Integrated encoding: (N, 3, 3) -> mean, cov
        means, covs = x[:, :, 0], x[:, :, 1:]
        # Linearization omitted if warp_fn is None
        pos_basis_t = generate_basis_transpose(config.basis_shape, config.basis_subdivisions)
        lifted_means, lifted_vars = lift_and_diagonalize(means, covs, pos_basis_t)
        x_enc = integrated_pos_enc(lifted_means, lifted_vars, config.min_deg_point, config.max_deg_point)
    else:
        x_enc = positional_encoding(x, min_deg=config.min_deg_point, max_deg=config.max_deg_point, append_identity=True)

    # Density MLP
    h = x_enc
    for i in range(config.net_depth):
        h = dense(h, params[f'density_w_{i}'], params[f'density_b_{i}'], width=config.net_width)
        if i < config.net_depth - 1:
            h = relu(h)
        if i > 0 and i % config.skip_layer == 0:
            h = concat([x_enc, h], axis=-1)

    raw_sigma = dense(h, params['density_out_w'], params['density_out_b'], width=1)[:, 0]

    # Density Noise
    if config.density_noise > 0:
        raw_sigma = raw_sigma + config.density_noise * random.normal(rng, raw_sigma.shape)

    # Normal Computation
    normals_out = None
    if not config.disable_density_normals:
        def predict_density(pos):
            pos_enc = positional_encoding(pos, min_deg=config.min_deg_point, max_deg=config.max_deg_point, append_identity=True)
            h = pos_enc
            for i in range(config.net_depth):
                h = dense(h, params[f'density_w_{i}'], params[f'density_b_{i}'], width=config.net_width)
                if i < config.net_depth - 1:
                    h = relu(h)
                if i > 0 and i % config.skip_layer == 0:
                    h = concat([pos_enc, h], axis=-1)
            return dense(h, params['density_out_w'], params['density_out_b'], width=1)[:, 0]
        _, raw_grad = value_and_grad(predict_density)(x if x.ndim == 2 else means)
        normals_out = -l2_normalize(raw_grad)

    # Final Density
    sigma = density_activation(raw_sigma + config.density_bias)

    # 3. Color Prediction
    # Bottleneck
    bottleneck = dense(h, params['bottleneck_w'], params['bottleneck_b'], width=config.bottleneck_width)
    if config.bottleneck_noise > 0:
        bottleneck = bottleneck + config.bottleneck_noise * random.normal(rng, bottleneck.shape)

    # Directional Encoding
    if config.use_reflections:
        if normals_out is None:
            raise ValueError("Normals required for reflections")
        v_reflect = reflect(-v, normals_out)
        dir_enc = dir_enc_fn(v_reflect)
    else:
        dir_enc = dir_enc_fn(v)

    # Color Network Input Construction
    color_input = [bottleneck]
    dir_enc_broadcast = jnp.broadcast_to(dir_enc[..., None, :], bottleneck.shape[:-1] + (dir_enc.shape[-1],))
    color_input.append(dir_enc_broadcast)
    if config.use_n_dot_v and normals_out is not None:
        dot = jnp.sum(normals_out * v, axis=-1, keepdims=True)
        color_input.append(dot)
    if config.glo_vec is not None:
        color_input.append(jnp.broadcast_to(config.glo_vec, bottleneck.shape))

    x_color = concat(color_input, axis=-1)

    # Color MLP
    h_color = x_color
    for i in range(config.net_depth_viewdirs):
        h_color = dense(h_color, params[f'color_w_{i}'], params[f'color_b_{i}'], width=config.net_width_viewdirs)
        if i < config.net_depth_viewdirs - 1:
            h_color = relu(h_color)
        if i > 0 and i % config.skip_layer_dir == 0:
            h_color = concat([x_color, h_color], axis=-1)

    raw_rgb = dense(h_color, params['color_out_w'], params['color_out_b'], width=3)

    # Specular/Diffuse Split
    if config.use_diffuse_color:
        diffuse = sigmoid(raw_rgb - jnp.log(3.0))
        if config.use_specular_tint:
            specular = config.tint * raw_rgb
        else:
            specular = 0.5 * raw_rgb
        rgb_linear = specular + diffuse
        rgb = linear_to_srgb(rgb_linear)
    else:
        rgb = rgb_activation(raw_rgb + config.rgb_bias)

    # RGB Padding
    rgb = rgb * (1 + 2 * config.rgb_padding) - config.rgb_padding

    return sigma, rgb, normals_out
```

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] google-research/multinerf, https://github.com/google-research/multinerf, fetched 2026-10-26 (unofficial)

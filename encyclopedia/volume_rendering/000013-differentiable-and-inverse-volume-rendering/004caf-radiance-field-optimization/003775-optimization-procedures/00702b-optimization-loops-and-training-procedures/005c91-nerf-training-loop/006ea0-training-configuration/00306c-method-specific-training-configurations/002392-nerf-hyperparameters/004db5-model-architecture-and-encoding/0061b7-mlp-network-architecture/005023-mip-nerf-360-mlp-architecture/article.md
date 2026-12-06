# Mip-NeRF 360 MLP Architecture

Also called: Integrated Positional Encoding MLP, PosEnc MLP

## Overview
The Mip-NeRF 360 MLP architecture is a multi-layer perceptron designed to predict volume density and view-dependent color from 3D positions and viewing directions, specifically optimized for unbounded scenes. It distinguishes itself from standard NeRF architectures by integrating positional encoding over conical frustums (via integrated positional encoding) to handle aliasing, and by supporting advanced material properties such as specular tinting, roughness prediction, and reflection-based shading [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   `means`: 3D coordinates of sample points, shape $(..., 3)$.
*   `covs`: Covariance matrices of the conical frustums at sample points, shape $(..., 3, 3)$.
*   `viewdirs` or `refdirs`: Viewing or reflection directions, shape $(..., 3)$.
*   `normals`: Surface normals, shape $(..., 3)$, required if reflections are enabled.

**Outputs:**
*   `density`: Volume density, scalar.
*   `rgb`: Rendered color, shape $(..., 3)$.
*   `normals`: Computed surface normals, shape $(..., 3)$, if enabled.
*   `roughness`: Predicted roughness, scalar, if enabled.

### Data Structures
The architecture is defined by a configuration object containing the following fields:

*   `net_depth`: int, depth of density MLP (default 8).
*   `net_width`: int, width of density MLP (default 256).
*   `bottleneck_width`: int, width of bottleneck vector (default 256).
*   `net_depth_viewdirs`: int, depth of color MLP (default 1).
*   `net_width_viewdirs`: int, width of color MLP (default 128).
*   `min_deg_point`: int, min degree of positional encoding for points (default 0).
*   `max_deg_point`: int, max degree of positional encoding for points (default 12).
*   `skip_layer`: int, skip connection frequency for density MLP (default 4).
*   `skip_layer_dir`: int, skip connection frequency for color MLP (default 4).
*   `deg_view`: int, degree of directional encoding (default 4).
*   `density_bias`: float, bias added to raw density (default -1).
*   `density_noise`: float, std dev of density noise (default 0).
*   `rgb_bias`: float, bias added to raw color (default 0).
*   `rgb_padding`: float, padding for RGB output range (default 0.001).
*   `use_reflections`: bool, use reflection directions (default False).
*   `use_directional_enc`: bool, use Integrated Directional Encoding (IDE) (default False).
*   `enable_pred_roughness`: bool, predict roughness (default False).
*   `roughness_bias`: float, bias for roughness (default -1).
*   `use_diffuse_color`: bool, separate diffuse/specular (default False).
*   `use_specular_tint`: bool, predict specular tint (default False).
*   `use_n_dot_v`: bool, include $N \cdot V$ dot product (default False).
*   `bottleneck_noise`: float, std dev of bottleneck noise (default 0).
*   `basis_shape`: str, basis for IPE ('icosahedron' or 'octahedron', default 'icosahedron').
*   `basis_subdivisions`: int, tessellation count for basis (default 2).
*   `density_activation`: Callable, activation for density (default softplus).
*   `rgb_activation`: Callable, activation for RGB (default sigmoid).
*   `net_activation`: Callable, activation for hidden layers (default relu).
*   `warp_fn`: Callable, optional warping function for coordinates.
*   `enable_pred_normals`: bool, enable normal prediction via network.
*   `disable_density_normals`: bool, disable normal prediction via gradient.

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import jax.numpy as jnp
import jax
from jax import random

def mipnerf360_mlp(
    means,          # (..., 3)
    covs,           # (..., 3, 3)
    viewdirs,       # (..., 3)
    normals,        # (..., 3), optional
    config,         # Configuration object
    key             # PRNGKey
):
    """
    Forward pass of the Mip-NeRF 360 MLP.
    """
    # 1. Setup and Validation
    if config.use_reflections:
        if not config.enable_pred_normals and config.disable_density_normals:
            raise ValueError("Reflections require normals to be computed.")
        
        # Flip viewdirs because they point from camera to point, 
        # but reflection functions typically assume direction toward camera.
        viewdirs = -viewdirs
        refdirs = ref_utils.reflect(viewdirs, normals)
    else:
        refdirs = viewdirs

    # Precompute basis transpose if not cached (assumed precomputed in init)
    # pos_basis_t shape: (basis_size, basis_size)
    pos_basis_t = config.pos_basis_t 

    # 2. Density Prediction
    # Warp coordinates if applicable
    if config.warp_fn is not None:
        means, covs = coord.track_linearize(config.warp_fn, means, covs)

    # Lift and diagonalize covariances using the basis
    lifted_means, lifted_vars = coord.lift_and_diagonalize(
        means, covs, pos_basis_t
    )

    # Integrated Positional Encoding (IPE)
    # Input x shape: (..., (max_deg_point + 1) * 2 * 3)
    x = coord.integrated_pos_enc(
        lifted_means, lifted_vars, 
        config.min_deg_point, config.max_deg_point
    )

    # Density MLP
    for i in range(config.net_depth):
        x = dense(x, config.net_width)
        x = config.net_activation(x)
        if i > 0 and i % config.skip_layer == 0:
            x = jnp.concatenate([x, x_orig], axis=-1)
    
    # Note: x_orig is the input x at the start of the loop. 
    # In implementation, skip connections usually concatenate with the 
    # input to that specific block or the initial input. 
    # Standard NeRF implementation concatenates with the initial input x.
    # Re-evaluating standard skip connection logic:
    # Usually: x = dense(x); if skip: x = concat(x, initial_x)
    # The source says "concatenate x with original inputs". 
    # We assume 'original inputs' refers to the input of the density block.
    
    raw_density = dense(x, 1)[..., 0]

    # Density Noise
    if config.density_noise > 0:
        raw_density = raw_density + config.density_noise * random.normal(key, raw_density.shape)

    # Normal Computation (if enabled)
    normals_out = None
    if not config.disable_density_normals:
        # Compute gradient of raw density w.r.t means
        # Using jax.vmap for batched gradients
        def predict_density_single(m):
            # Re-run IPE and MLP for single point to get scalar density
            # This is computationally expensive; usually implemented via vmap over batch
            # For pseudocode clarity, we assume a vectorized gradient function exists
            pass 
        
        # Efficient implementation:
        # raw_density_fn = lambda m: density_mlp(m, covs, ...)
        # raw_density, raw_grad_density = jax.value_and_grad(density_mlp_fn, has_aux=False)(means)
        # However, covs also depend on position in some formulations, but here covs are inputs.
        # Assuming covs are fixed for this gradient step.
        
        # Simplified gradient step:
        raw_grad_density = jax.grad(lambda m: density_mlp_forward(m, covs, config))(means)
        normals_out = -ref_utils.l2_normalize(raw_grad_density)
        
        if config.enable_pred_normals:
            # If network predicts normals, use those instead or in addition?
            # Source implies disable_density_normals controls gradient-based normals.
            # If enable_pred_normals is True, normals might come from a separate head.
            # For this pseudocode, we stick to gradient-based if disable_density_normals is False.
            pass

    # Density Activation
    density = config.density_activation(raw_density + config.density_bias)

    # 3. Directional Encoding
    if config.use_directional_enc:
        dir_enc = ref_utils.generate_ide_fn(config.deg_view)(refdirs)
    else:
        dir_enc = coord.pos_enc(
            refdirs, 
            min_deg=0, 
            max_deg=config.deg_view, 
            append_identity=True
        )

    # 4. Color Network Input Preparation
    # Bottleneck is the output of the density MLP before the final density layer?
    # Source says: "Append dir_enc to bottleneck list x".
    # In standard NeRF, the bottleneck is the output of the density MLP's hidden layers.
    # Let's assume `bottleneck` is the output of the last hidden layer of the density MLP.
    
    # Re-running density MLP to get bottleneck
    bottleneck = x # From the last iteration of density MLP loop
    
    # Add noise to bottleneck
    if config.bottleneck_noise > 0:
        bottleneck = bottleneck + config.bottleneck_noise * random.normal(key, bottleneck.shape)

    # Broadcast dir_enc to match bottleneck dimensions
    # dir_enc shape: (..., D_dir)
    # bottleneck shape: (..., D_bottleneck)
    dir_enc = jnp.broadcast_to(
        dir_enc[..., None, :], 
        bottleneck.shape[:-1] + (dir_enc.shape[-1],)
    )

    x_color = [bottleneck, dir_enc]

    # Add N.V dot product if enabled
    if config.use_n_dot_v:
        normals_to_use = normals_out if normals_out is not None else normals
        dotprod = jnp.sum(normals_to_use * viewdirs[..., None, :], axis=-1, keepdims=True)
        x_color.append(dotprod)

    # Add GLO vectors if present (not detailed in source steps, but in config)
    if config.glo_vec is not None:
        glo_vec = jnp.broadcast_to(
            config.glo_vec[..., None, :], 
            bottleneck.shape[:-1] + (config.glo_vec.shape[-1],)
        )
        x_color.append(glo_vec)

    x_color = jnp.concatenate(x_color, axis=-1)

    # Color MLP
    for i in range(config.net_depth_viewdirs):
        x_color = dense(x_color, config.net_width_viewdirs)
        x_color = config.net_activation(x_color)
        if i > 0 and i % config.skip_layer_dir == 0:
            x_color = jnp.concatenate([x_color, x_color_orig], axis=-1)

    # RGB Output
    raw_rgb = dense(x_color, config.num_rgb_channels)
    rgb = config.rgb_activation(config.rgb_premultiplier * raw_rgb + config.rgb_bias)

    # 5. Specular/Diffuse Split and Tone Mapping
    if config.use_diffuse_color:
        # Predict diffuse and specular separately
        # raw_rgb_diffuse is assumed to be part of raw_rgb or separate head
        # Source: diffuse_linear = nn.sigmoid(raw_rgb_diffuse - jnp.log(3.0))
        # This implies raw_rgb contains diffuse component or is split.
        # Assuming raw_rgb is split into diffuse and specular channels or predicted separately.
        # For simplicity, assuming raw_rgb_diffuse is available.
        diffuse_linear = jnp.sigmoid(raw_rgb[..., 0] - jnp.log(3.0)) # Placeholder index
        
        if config.use_specular_tint:
            # Tint vector prediction
            specular_linear = config.tint * rgb
        else:
            specular_linear = 0.5 * rgb
            
        rgb = jnp.clip(
            image.linear_to_srgb(specular_linear + diffuse_linear), 
            0.0, 1.0
        )
    else:
        # Standard RGB padding
        rgb = rgb * (1 + 2 * config.rgb_padding) - config.rgb_padding

    return density, rgb, normals_out
```

### Parameters and Typical Values
*   **Network Depth/Width**: Density MLP depth 8, width 256. Color MLP depth 1, width 128.
*   **Encoding**: Point encoding degrees 0 to 12. Directional encoding degree 4.
*   **Biases**: Density bias -1. RGB bias 0.
*   **Skip Connections**: Every 4 layers in both MLPs.
*   **Basis**: Icosahedron with 2 subdivisions for integrated positional encoding.

### Edge Cases and Pitfalls
*   **Reflections**: If `use_reflections` is True, normals must be available. If normals are not predicted by the network (`enable_pred_normals` is False) and density normals are disabled (`disable_density_normals` is True), a `ValueError` is raised [S1, unofficial].
*   **View Direction Flip**: Reflection directions require flipping view directions (`-viewdirs`) because the standard reflection utility assumes directions pointing toward the camera, while NeRF rays point from camera to point [S1, unofficial].
*   **Normal Stability**: Normals are computed from the gradient of the *raw* (pre-activation) density, not the activated density, to ensure numerical stability, especially when the activation function has steep or flat gradients [S1, unofficial].

## Operating characteristics
*   **Complexity**: The use of Integrated Positional Encoding (IPE) increases the computational cost per sample compared to standard positional encoding due to the lifting and diagonalization of covariance matrices. The MLP size is comparable to standard NeRF but with specific skip connections.
*   **Performance**: Optimized for unbounded scenes (360-degree environments) where aliasing is a significant issue. The IPE handles large depth ranges more effectively than standard NeRF.
*   **Limitations**: Higher memory and compute usage per sample due to IPE calculations. The support for reflections and roughness adds complexity and potential instability if normals are inaccurate.

## Background
The Mip-NeRF 360 MLP architecture was introduced by Google Research as part of the Mip-NeRF 360 project, which extends the original Mip-NeRF approach to unbounded, 360-degree scenes. It builds upon the integrated positional encoding technique to mitigate aliasing artifacts. The architecture supports advanced rendering features like specular tinting and roughness, making it suitable for high-fidelity neural radiance field optimization in complex environments [S1, unofficial].

## Sources
[S1] google-research/multinerf, https://github.com/google-research/multinerf, fetched 2026-10-26 (unofficial)

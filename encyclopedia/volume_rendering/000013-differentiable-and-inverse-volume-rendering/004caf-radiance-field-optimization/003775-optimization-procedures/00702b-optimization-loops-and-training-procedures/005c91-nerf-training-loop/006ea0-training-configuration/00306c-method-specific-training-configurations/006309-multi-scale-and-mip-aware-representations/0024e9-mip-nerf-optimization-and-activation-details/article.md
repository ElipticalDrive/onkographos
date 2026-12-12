# Mip-NeRF Optimization and Activation Details

Also called: JaxNeRF Training Procedure, Mip-NeRF Misc. Changes

## Overview
This article defines the specific hyperparameters, activation functions, and input preprocessing steps used to train Mip-NeRF and JaxNeRF, designed to improve training stability and robustness without significantly altering accuracy or speed [S1]. It distinguishes itself from standard NeRF configurations by removing identity concatenation, using shifted softplus and widened sigmoid activations, and employing a specific learning rate warmup schedule [S1]. These details are critical for reproducing the results in [S1] and serve as the foundation for variants like Mip-NeRF 360 [S2] and S-NeRF [S1].

## How it works
### Inputs and Outputs
*   **Inputs:** Integrated Positional Encoding (IPE) features derived from ray intervals (mean $\mu$ and covariance $\Sigma$); normalized view direction $d$ [S1].
*   **Outputs:** Volume density $\tau$ and color $\mathbf{c}$ [S1].

### Data Structures
*   **MLP Input:** A vector containing only the IPE features [S1]. The original position and view direction are **not** concatenated with the encoding [S1].
*   **View Direction Injection:** The encoded view direction is added to the last layer of the MLP, after density prediction but before color prediction [S1].

### Steps
1.  **Input Preprocessing:** Compute IPE features for the ray interval [S1]. Do not concatenate original coordinates or view directions [S1].
2.  **Density Prediction:** Pass IPE features through the MLP [S1]. Apply the shifted softplus activation to produce $\tau$ [S1].
3.  **View Direction Handling:** Normalize the ray direction $d$ [S1]. Apply positional encoding with $L=4$ levels [S1]. Inject the encoded direction into the last layer of the MLP [S1].
4.  **Color Prediction:** Apply the widened sigmoid activation to produce $\mathbf{c}$ [S1].
5.  **Optimization:** Train using Adam optimizer with the specific learning rate schedule defined below [S1].

### Formulas
**Density Activation (Shifted Softplus):**
$$ \tau = \log(1 + \exp(x - 1)) $$
Where $x$ is the MLP output [S1]. The shift by $-1$ initializes biases to $-1$, resulting in small initial $\tau$ values [S1].

**Color Activation (Widened Sigmoid):**
$$ \mathbf{c} = \frac{1 + 2\epsilon}{1 + \exp(-x)} - \epsilon $$
Where $\epsilon = 0.001$ and $x$ is the MLP output [S1]. This saturates slightly outside $[0, 1]$ to avoid optimization failure on black/white pixels [S1].

**Learning Rate Schedule:**
$$ \eta_i = \left(\lambda_w + (1 - \lambda_w) \sin\left(\frac{\pi}{2} \operatorname{clip}\left(\frac{i}{n_w}, 0, 1\right)\right)\right) \times \left(\exp\left((1 - \frac{i}{n}) \log(\eta_0) + \frac{i}{n} \log(\eta_n)\right)\right) $$
*   $i$: Current iteration.
*   $n$: Total iterations ($10^6$) [S1].
*   $n_w$: Warmup iterations ($2500$) [S1].
*   $\eta_0$: Initial learning rate ($5 \cdot 10^{-4}$) [S1].
*   $\eta_n$: Final learning rate ($5 \cdot 10^{-6}$) [S1].
*   $\lambda_w$: Warmup scale factor, annealed from $0.01$ to $1$ during the first $n_w$ iterations [S1].

### Parameters
*   **Optimizer:** Adam [S1].
*   **Total Iterations:** $1,000,000$ [S1].
*   **Batch Size:** $4096$ [S1].
*   **Warmup Iterations ($n_w$):** $2500$ [S1].
*   **Initial Learning Rate ($\eta_0$):** $5 \cdot 10^{-4}$ [S1].
*   **Final Learning Rate ($\eta_n$):** $5 \cdot 10^{-6}$ [S1].
*   **Positional Encoding Levels for View Direction ($L$):** $4$ [S1].

### Edge Cases and Pitfalls
*   **Catastrophic Failure:** Using standard ReLU for density can cause the MLP to emit negative values everywhere, resulting in zero gradients and optimization failure [S1]. The shifted softplus prevents this [S1].
*   **Saturation Failure:** Standard sigmoid saturation can cause optimization failure when explaining extreme black or white pixels [S1]. The widened sigmoid mitigates this [S1].
*   **Identity Concatenation:** Concatenating original coordinates with IPE is unnecessary and makes formalization challenging [S1]. Removing it simplifies the method without performance loss [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def shifted_softplus(x):
    """Shifted softplus activation for density: log(1 + exp(x - 1))."""
    return np.log(1 + np.exp(x - 1))

def widened_sigmoid(x, eps=0.001):
    """Widened sigmoid activation for color: (1 + 2*eps)/(1 + exp(-x)) - eps."""
    return (1 + 2 * eps) / (1 + np.exp(-x)) - eps

def mip_nerf_forward(mlp, ray_interval, view_direction):
    """
    Forward pass for Mip-NeRF with specific activation and input details.
    
    Args:
        mlp: Neural network model.
        ray_interval: Object containing mean (mu) and covariance (Sigma) of the ray interval.
        view_direction: 3D vector representing the ray direction.
        
    Returns:
        density: Scalar volume density.
        color: 3D vector color.
    """
    # Step 1: Compute Integrated Positional Encoding (IPE)
    # Note: IPE computation from mu and Sigma is a standard step not detailed in the sources.
    ipe_features = ray_interval.mu  # Placeholder for actual IPE computation
    
    # Step 2: Predict Density
    # Pass IPE features through the MLP
    density_logit = mlp(ipe_features)
    
    # Apply shifted softplus activation: log(1 + exp(x - 1))
    density = shifted_softplus(density_logit)
    
    # Step 3: Handle View Direction
    # Normalize view direction
    normalized_dir = view_direction / np.linalg.norm(view_direction)
    
    # Apply positional encoding with L=4
    # Note: Standard sinusoidal positional encoding is used here.
    dir_pe = np.concatenate([np.sin(2**i * np.pi * normalized_dir) for i in range(4)] + 
                            [np.cos(2**i * np.pi * normalized_dir) for i in range(4)], axis=-1)
    
    # Inject into the last layer of the MLP
    # This is typically done by adding dir_pe to the last layer's weights or biases,
    # or by appending it to the feature vector before the final linear layer.
    # Assuming mlp.last_layer takes features and adds dir_pe:
    color_logit = mlp.last_layer(ipe_features, dir_pe)
    
    # Step 4: Predict Color
    # Apply widened sigmoid activation: (1 + 2*eps)/(1 + exp(-x)) - eps
    color = widened_sigmoid(color_logit)
    
    return density, color

def learning_rate_schedule(i, n, n_w, eta_0, eta_n):
    """
    Calculate the learning rate for a given iteration using the Mip-NeRF schedule.
    """
    # Calculate warmup scale factor lambda_w
    # Annealed from 0.01 to 1 during warmup
    progress = min(i / n_w, 1.0)
    lambda_w = 0.01 + (1 - 0.01) * np.sin(np.pi / 2 * progress)
    
    # Calculate base logarithmic annealing
    # exp((1 - i/n) * log(eta_0) + (i/n) * log(eta_n))
    base_lr = np.exp((1 - i / n) * np.log(eta_0) + (i / n) * np.log(eta_n))
    
    # Combine warmup and base LR
    lr = lambda_w * base_lr
    
    return lr
```

## Subtopics

### [Mip-NeRF 360 Optimization Setup](3426-mip-nerf-360-optimization-setup.md)
Mip-NeRF 360 optimization setup defines the training configuration for unbounded neural radiance fields, specifically addressing the challenge of rendering large-scale urban scenes with limited video memory by warping the infinite scene domain into a finite sphere. It distinguishes itself from standard NeRF training by combining a specific scene contraction function, a multi-stage proposal network sampling strategy, and a robust learning schedule that prevents aliasing artifacts in unbounded spaces.

### [Scale-Dependent Downweighting for Grid Interpolation](8571-scale-dependent-downweighting-for-grid-interpolation.md)
Scale-Dependent Downweighting is a technique to anti-alias trilinear interpolation in neural radiance fields by downweighting features interpolated from grid cells that are small relative to the sampling Gaussian's spread, preventing aliasing artifacts from high-frequency content. Unlike naive trilinear interpolation which causes aliasing at high frequencies, this method uses the Gaussian CDF to weight samples, similar to Mip-NeRF's IPE features but applied to grid-based representations.

### [S-NeRF Training Configuration](15165-s-nerf-training-configuration.md)
S-NeRF defines the specific hyperparameters, network architectures, and training loops required to optimize Neural Radiance Fields for dynamic street scenes using LiDAR and RGB data. It distinguishes itself from standard NeRF variants by separating the optimization of foreground moving vehicles from the static background, applying distinct loss weights, sampling strategies, and confidence-guided learning to handle depth outliers and motion. This configuration builds on [Mip-NeRF Optimization and Activation Details](3409-mip-nerf-optimization-and-activation-details.md) by adopting its coarse-fine network sharing and log-linear scheduling while introducing scene-specific parameters for large-scale urban environments.

### [Mip-Grid](21844-mip-grid.md)
Mip-Grid is a method for integrating anti-aliasing techniques into grid-based radiance field representations, mitigating aliasing artifacts that occur when rendering scenes at varying camera distances or resolutions. Unlike methods that store distinct grids for each scale or rely on heavy multisampling, Mip-Grid generates multi-scale grid representations from a single shared base grid using learnable depth-wise convolutions, allowing features to vary with camera distance while maintaining fast training times and minimal storage overhead.

### [Exact-NeRF](24441-exact-nerf.md)
Exact-NeRF is a volumetric parameterization for Neural Radiance Fields that replaces the multivariate Gaussian approximation of Integrated Positional Encoding (IPE) used in mip-NeRF with an exact analytical solution based on square pyramidal frustums. It solves the degradation of approximation accuracy in highly elongated frustums (distant objects) by providing a precise calculation of the positional encoding integral, resulting in sharper edge reconstruction and cleaner background details in unbounded scenes.

### Alternative Gaussian Positional Encoding
An alternative to IPE involves concatenating the positional encodings of the mean and the (signed) square root of the covariance matrix elements as input to the MLP [S1]. This approach performs comparably to IPE but is sensitive to hyperparameters $L$ and covariance parameterization, whereas IPE is hyperparameter-free and compact [S1]. Additionally, IPE features are insensitive to off-diagonal elements of $\Sigma$ (correlation), but experiments show that modeling this correlation does not improve accuracy, suggesting it is not a helpful cue [S1].

### Reflected Cone Derivation
A geometric derivation to shift the origin of a reflected ray so that its cone radius matches the incident ray's cone radius at the intersection point, ensuring consistent view-dependent appearance for reflections [S2]. The condition for equating radii is $\dot{r}\|\bar{\mathbf{x}} - \mathbf{o}\| = \dot{r}'\|\bar{\mathbf{x}} - \mathbf{o}'\|$, where $\dot{r}$ is the incident ray radius parameter, $\bar{\mathbf{x}}$ is the intersection point, $\mathbf{o}$ is the incident ray origin, $\dot{r}'$ is the reflected ray radius parameter, and $\mathbf{o}'$ is the reflected ray origin [S2].

### Mip-NeRF Covariance Annealing
A technique to define the covariance matrix $\Sigma$ of the ray interval Gaussian distribution using a linearly annealed scale parameter $\lambda_\Sigma$, rather than deriving it from camera geometry [S3, unofficial]. $\lambda_\Sigma$ is a scale parameter linearly annealed from $5 \times 10^{-2}$ to $2 \times 10^{-3}$ over the first 5k steps of optimization (out of 15k total) [S3, unofficial].

### PL-MipNeRF
A variant of Mip-NeRF that integrates the piecewise linear opacity formulation into the volume rendering integral as a drop-in replacement [S4]. It shows significant improvement over baseline Mip-NeRF in difficult scenarios such as fine texture details (Chair) and grazing angle views (Mic) [S4].

## Operating characteristics
*   **Training Speed:** Mip-NeRF is 13x faster to train than a brute-force supersampling baseline (16 rays/pixel) [S1].
*   **Evaluation Speed:** Mip-NeRF is 16x faster to evaluate than the supersampling baseline [S1].
*   **Quality:** Mip-NeRF outperforms the supersampling baseline in quality metrics (PSNR, SSIM, LPIPS) [S1].
*   **Stability:** The specific activation functions and learning rate schedule improve training stability, particularly with large learning rates [S1].
*   **Memory:** The method uses a single unified multiscale model, reducing memory overhead compared to NeRF's separate per-scale models [S1].

## Background
The details described in this article originate from the Mip-NeRF paper [S1], which introduced a multiscale representation for anti-aliasing neural radiance fields. The "miscellaneous" changes, including activation functions and optimization details, were included to improve robustness and reproducibility [S1]. These details have since been adopted and adapted by various other methods, including JaxNeRF [S1], Mip-NeRF 360 [S2], S-NeRF [S1], and PL-MipNeRF [S4].

## Sources
[S1] Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00580, fetched 2026-10-26
[S2] NeRF-Casting: Improved View-Dependent Appearance with Consistent Reflections, https://arxiv.org/abs/2405.14871v1, fetched 2026-10-26
[S3] DreamFusion: Text-to-3D using 2D Diffusion, https://doi.org/10.48550/arxiv.2209.14988, fetched 2026-10-27 (unofficial)
[S4] NeRF Revisited: Fixing Quadrature Instability in Volume Rendering, https://doi.org/10.52202/075280-1139, fetched 2026-10-26

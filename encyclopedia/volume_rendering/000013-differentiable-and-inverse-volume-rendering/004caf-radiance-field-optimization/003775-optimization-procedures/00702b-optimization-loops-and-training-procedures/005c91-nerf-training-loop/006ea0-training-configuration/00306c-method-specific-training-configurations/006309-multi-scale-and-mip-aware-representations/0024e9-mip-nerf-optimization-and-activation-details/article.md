# Mip-NeRF Optimization and Activation Details

Also called: JaxNeRF Training Procedure, Mip-NeRF Misc. Changes

## Overview
This article defines the specific training configuration, activation functions, and input processing details for Mip-NeRF and JaxNeRF, designed to improve optimization stability and robustness without significantly altering accuracy or speed [S1]. It builds on [Method-Specific Training Configurations](6267-method-specific-training-configurations.md) by providing the concrete hyperparameters and architectural tweaks required to train the multi-scale, anti-aliased radiance field representation effectively [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Integrated Positional Encoding (IPE) features derived from the ray interval's mean and covariance; normalized ray direction $d$ [S1].
*   **Outputs:** Density $\tau$ and color $c$ [S1].

**Data Structures:**
*   **MLP Input:** A vector containing only the IPE features [S1]. The original NeRF identity encoding, which concatenated raw position and view direction with their positional encodings, is removed [S1].
*   **View Direction Injection:** The view direction is processed separately and injected into the final layer of the MLP [S1].

**Numbered Steps:**
1.  **Input Processing:** Compute the IPE features for the ray interval without concatenating raw position or view direction vectors [S1].
2.  **Density Prediction:** Pass the IPE features through the MLP layers to the density head [S1].
3.  **Density Activation:** Apply the shifted softplus activation to the raw density output $x$ to obtain $\tau$:
    $$ \tau = \log(1 + \exp(x - 1)) $$
    This shift initializes biases to $-1$, resulting in small initial density values which accelerates early optimization by preventing dense scene content from suppressing gradients from background content [S1].
4.  **View Direction Handling:** Normalize the ray direction $d$ [S1]. Apply positional encoding with $L=4$ levels [S1]. Inject this encoded view direction into the last layer of the MLP [S1].
5.  **Color Prediction:** Pass the combined features through the final MLP layer to get raw color output $x$ [S1].
6.  **Color Activation:** Apply the widened sigmoid activation to $x$ to obtain color $c$:
    $$ c = \frac{1 + 2\epsilon}{1 + \exp(-x)} - \epsilon $$
    where $\epsilon = 0.001$ [S1]. This saturation outside $[0, 1]$ prevents optimization failure when explaining pure black or white pixels [S1].

**Parameters:**
*   **Optimizer:** Adam [S1].
*   **Total Iterations:** $n = 1,000,000$ [S1].
*   **Batch Size:** 4096 [S1].
*   **Learning Rate Annealing:** Logarithmic annealing from $\eta_0 = 5 \cdot 10^{-4}$ to $\eta_n = 5 \cdot 10^{-6}$ over $n$ iterations [S1].
*   **Warmup:** $n_w = 2500$ iterations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def shifted_softplus(x):
    """Density activation function. Shifted softplus to prevent catastrophic failure from negative outputs."""
    return math.log(1 + math.exp(x - 1))

def widened_sigmoid(x, epsilon=0.001):
    """Color activation function. Widened sigmoid to handle black/white pixels without saturation failure."""
    return (1 + 2 * epsilon) / (1 + math.exp(-x)) - epsilon

def positional_encoding(v, levels=4):
    """Standard sinusoidal positional encoding for a vector v."""
    encoded = []
    for i in range(levels):
        band = 2.0 ** i
        encoded.extend([math.sin(band * v), math.cos(band * v)])
    return encoded

def compute_learning_rate(i, n, n_w, eta_0, eta_n):
    """Compute the learning rate at iteration i with warmup and logarithmic annealing."""
    lambda_w = 0.01
    progress = min(i / n_w, 1.0)
    warmup_factor = lambda_w + (1 - lambda_w) * math.sin((math.pi / 2) * progress)
    log_eta = (1 - i / n) * math.log(eta_0) + (i / n) * math.log(eta_n)
    base_lr = math.exp(log_eta)
    return warmup_factor * base_lr

def mlp_forward(ipe_features, ray_direction, density_weights, density_bias, color_weights, color_bias):
    """Forward pass of the Mip-NeRF MLP."""
    # 1. Density prediction
    raw_density = sum(w * x for w, x in zip(density_weights, ipe_features)) + density_bias
    tau = shifted_softplus(raw_density)
    
    # 2. View direction handling
    d_norm = ray_direction / math.sqrt(sum(d * d for d in ray_direction))
    view_pe = positional_encoding(d_norm, levels=4)
    
    # 3. Color prediction with view injection
    combined_features = ipe_features + view_pe
    raw_color = sum(w * x for w, x in zip(color_weights, combined_features)) + color_bias
    c = widened_sigmoid(raw_color)
    
    return tau, c
```

**Edge Cases and Pitfalls:**
*   **Negative Density:** Using standard ReLU for density can cause catastrophic failure if the MLP outputs negative values everywhere, resulting in zero gradients [S1].
*   **Black/White Pixels:** Standard sigmoid saturation can cause optimization failure when trying to explain extreme pixel values [S1].
*   **Identity Concatenation:** Including raw position and view direction in the MLP input makes the formalization of IPE features challenging and does not improve performance [S1].

## Subtopics

### [Mip-NeRF 360 Optimization Setup](3426-mip-nerf-360-optimization-setup.md)
Mip-NeRF 360 optimization setup defines the training configuration for unbounded neural radiance fields, specifically addressing the challenge of rendering large-scale urban scenes with limited video memory by warping the infinite scene domain into a finite sphere. It distinguishes itself from standard NeRF training by combining a specific scene contraction function, a multi-stage proposal network sampling strategy, and a robust learning schedule that prevents aliasing artifacts in unbounded spaces.

### [Scale-Dependent Downweighting for Grid Interpolation](8571-scale-dependent-downweighting-for-grid-interpolation.md)
Scale-Dependent Downweighting is a technique to anti-alias trilinear interpolation in neural radiance fields by downweighting features interpolated from grid cells that are small relative to the sampling Gaussian's spread, preventing aliasing artifacts from high-frequency content. Unlike naive trilinear interpolation which causes aliasing at high frequencies, this method uses the Gaussian CDF to weight samples, similar to Mip-NeRF's IPE features but applied to grid-based representations.

### [S-NeRF Training Configuration](15165-s-nerf-training-configuration.md)
S-NeRF defines the specific hyperparameters, network architectures, and training loops required to optimize Neural Radiance Fields for dynamic street scenes using LiDAR and RGB data. It distinguishes itself from standard NeRF variants by separating the optimization of foreground moving vehicles from the static background, applying distinct loss weights, sampling strategies, and confidence-guided learning to handle depth outliers and motion. This configuration builds on [Mip-NeRF Optimization and Activation Details](3409-mip-nerf-optimization-and-activation-details.md) by adopting its coarse-fine network sharing and log-linear scheduling while introducing scene-specific parameters for large-scale urban environments.

### [Mip-Grid](21844-mip-grid.md)
Mip-Grid is a method for integrating anti-aliasing techniques into grid-based radiance field representations, mitigating aliasing artifacts that occur when rendering scenes at varying camera distances or resolutions. Unlike methods that store distinct grids for each scale or rely on heavy multisampling, Mip-Grid generates multi-scale grid representations from a single shared base grid using learnable depth-wise convolutions, allowing features to vary with camera distance while maintaining fast training times and minimal storage overhead.

### Alternative Gaussian Positional Encoding
An alternative to Integrated Positional Encoding (IPE) involves concatenating the positional encodings of the mean $\mu$ and the covariance matrix $\Sigma$ [S1]. Specifically, positional encoding is applied to $\mu$ with $L=12$, and to $\text{vec}(\text{triu}(\text{sign}(\Sigma) \circ \sqrt{|\Sigma|}))$ with $L=2$ [S1]. This approach performs comparably to IPE in terms of accuracy but is sensitive to hyperparameters $L$ and covariance parameterization, whereas IPE is hyperparameter-free and compact [S1]. A key pitfall is that IPE features are insensitive to the off-diagonal elements of $\Sigma$ (correlation), but experiments show that modeling this correlation does not improve accuracy, suggesting it is not a helpful cue [S1].

### Reflected Cone Derivation
A geometric derivation used to shift the origin of a reflected ray so that its cone radius matches the incident ray's cone radius at the intersection point, ensuring consistent view-dependent appearance for reflections [S2]. The condition for equating radii is $\dot{r}\|\bar{\mathbf{x}} - \mathbf{o}\| = \dot{r}'\|\bar{\mathbf{x}} - \mathbf{o}'\|$, where $\dot{r}$ is the incident ray radius parameter, $\bar{\mathbf{x}}$ is the intersection point, $\mathbf{o}$ is the incident ray origin, $\dot{r}'$ is the reflected ray radius parameter, and $\mathbf{o}'$ is the reflected ray origin [S2]. Solving this equation along with the constraint that $\mathbf{o}'$ lies on the reflected ray yields the shifted origin [S2].

### Mip-NeRF Covariance Annealing
A technique used in some variants (e.g., DreamFusion) to define the covariance matrix $\Sigma$ of the ray interval Gaussian distribution using a linearly annealed scale parameter $\lambda_\Sigma$, rather than deriving it from camera geometry [S3, unofficial]. The covariance is defined as $\Sigma = \lambda_\Sigma^2 I_3$ [S3, unofficial]. The parameter $\lambda_\Sigma$ is linearly annealed from $5 \times 10^{-2}$ to $2 \times 10^{-3}$ over the first 5k steps of optimization (out of 15k total) [S3, unofficial]. This coarse to fine annealing has a similar effect to other annealing strategies but uses integrated positional encoding [S3, unofficial].

### PL-MipNeRF
A variant of Mip-NeRF that integrates the piecewise linear opacity formulation into the volume rendering integral as a drop-in replacement [S4]. It shows significant improvement over baseline Mip-NeRF in difficult scenarios such as fine texture details (Chair) and grazing angle views (Mic) [S4].

## Operating characteristics
*   **Performance:** Mip-NeRF outperforms brute-force supersampling (16 rays/pixel) in quality, is 13x faster to train, and 16x faster to evaluate [S1].
*   **Stability:** The activation functions and learning rate schedule improve training stability, particularly with large learning rates, though they do not significantly change the final accuracy or speed compared to the baseline [S1].
*   **Complexity:** The method uses a single unified multiscale model, reducing the complexity compared to NeRF's separate per-scale models [S1].

## Background
Mip-NeRF was introduced by Barron et al. in 2021 [S1]. The optimization details described here are based on the JaxNeRF codebase implementation [S1]. The miscellaneous changes, including activation functions and identity concatenation removal, were identified as improvements for robustness during the development of Mip-NeRF and JaxNeRF [S1].

## Sources
[S1] Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00580, fetched 2026-10-26
[S2] NeRF-Casting: Improved View-Dependent Appearance with Consistent Reflections, https://arxiv.org/abs/2405.14871v1, fetched 2026-10-26
[S3] DreamFusion: Text-to-3D using 2D Diffusion, https://doi.org/10.48550/arxiv.2209.14988, fetched 2026-10-27 (unofficial)
[S4] NeRF Revisited: Fixing Quadrature Instability in Volume Rendering, https://doi.org/10.52202/075280-1139, fetched 2026-10-26

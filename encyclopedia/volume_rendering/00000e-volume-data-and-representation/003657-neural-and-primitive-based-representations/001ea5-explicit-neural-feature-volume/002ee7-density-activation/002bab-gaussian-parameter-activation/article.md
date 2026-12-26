# Gaussian Parameter Activation

Also called: Gaussian parameterization, toGaus layer, Gaussian-like activation

## Overview
Gaussian Parameter Activation converts raw neural network outputs (pre-activations) into valid Gaussian parameters such as scales, rotations, and opacities [S1, unofficial]. Unlike Density Activation, which maps scalar features to density values using softplus or ReLU, this method enforces constraints like non-negative scales and unit-length rotations to ensure physical validity [G].

## How it works
### Inputs and Outputs
*   **Inputs:** Raw pre-activation tensors from the network, commonly named `pre_act_scales`, `pre_act_quats`, `pre_act_opacities`, and `pre_act_means`, or intermediate feature maps $x_l$ [S1, unofficial][S3].
*   **Outputs:** Validated Gaussian parameters: scales (positive real values), rotations (unit quaternions), opacities (values in $[0, 1]$), and positions (Cartesian coordinates) [S1, S2, unofficial][S3].

### Data Structures
Input data is stored as tensors with layouts matching the network's output: `pre_act_scales` shape $(N, 3)$, `pre_act_quats` shape $(N, 4)$, `pre_act_opacities` shape $(N,)$, and `pre_act_means` shape $(N, 3)$ [S1, unofficial]. For hierarchical variants, inputs are intermediate feature maps $x_l$ at level $l$ [S3].

### Standard 3DGS Activation (S1)
This variant applies direct transformations to pre-activations [S1, unofficial]:
1.  **Scales:** Exponentiate to ensure positivity [S1, unofficial].
    $$ \text{scales} = \exp(\text{pre\_act\_scales}) $$
2.  **Rotations:** Normalize to unit length.
    $$ \text{quats} = \text{normalize}(\text{pre\_act\_quats}) $$
3.  **Opacities:** Apply sigmoid to bound to $(0, 1)$ [S1, unofficial].
    $$ \text{opacities} = \sigma(\text{pre\_act\_opacities}) = \frac{1}{1 + e^{-\text{pre\_act\_opacities}}} $$

### ZipSplat Parameterization (S2)
This variant uses specific biases and clamping for a token-based representation with 32 Gaussians per token [S2, unofficial]:
1.  **Positions:** Apply inverse-log activation to raw outputs $y$, clamped to $[-5, 5]$ [S2, unofficial].
    $$ \text{pos} = \operatorname{sign}(y)(\exp|y| - 1) $$
2.  **Scales:** Apply softplus to $(x - 4)$, then clamp to $[10^{-6}, 15]$ [S2, unofficial].
    $$ \text{scale} = \text{clamp}(\text{softplus}(x - 4), 10^{-6}, 15) $$
3.  **Rotations:** Normalize quaternions.
4.  **Opacities:** Apply sigmoid with a bias of $-1.5$ [S2, unofficial].
    $$ \text{opacity} = \sigma(\text{pre\_act\_opacity} - 1.5) $$
5.  **Colors:** Encoded as degree-1 spherical harmonics (12 coefficients) [S2, unofficial].
6.  **Initialization:** All 32 Gaussians in a token start from a shared template with a forward bias of $z=0.5$ [S2, unofficial].

### GSGAN Hierarchical Prediction (S3)
This variant predicts parameters from intermediate feature maps $x_l$ at hierarchy level $l$, using parallel linear layers [S3]:
1.  **Base Projection:**
    $$ p_l = \text{Lin}_p(x_l) $$
    where $p \in \{\hat{\alpha}, \hat{q}\}$ [S3].
2.  **Mean (Position):**
    $$ \hat{\mu}_l = \tanh(\text{Lin}_{\hat{\mu}}(x_l)) $$
    The tanh activation restricts the output range [S3].
3.  **Scale Difference:**
    $$ \hat{s}_l = -\text{softplus}(\text{Lin}_{\hat{s}}(x_l)) $$
    The negative softplus ensures negative values, which are used as scale differences [S3].
4.  **Color:**
    $$ \hat{c}_l = \text{Lin}_{\hat{c}}(x_l, \theta) $$
    Includes camera parameter $\theta$ [S3].
5.  **Bias Initialization:**
    *   Quaternion bias: Set to produce an identity rotation matrix [S3].
    *   Opacity bias: Set to $0.1$ [S3].
    *   Scale bias: Set to $e^{-\frac{1}{\sqrt{N}}}$, where $N$ is the initial number of Gaussians [S3].
6.  **Scale Reduction Constant:**
    $$ \Delta s = -\log\left(\sqrt{\frac{H \times W}{L \times N}}\right) $$
    where $H, W$ are image dimensions, $L$ is the total hierarchy level, and $N$ is the initial Gaussian count [S3].

### 2DGH Gaussian-like (GL) Activation (S4)
This variant applies a specific activation to the Gaussian kernel output to restrict values to $[0, 1]$ [S4]:
1.  **GL Activation:**
    $$ GL(x) = 1 - \exp(-\sigma x^2) $$
    where $x$ is the input value from the kernel and $\sigma$ is a hyperparameter [S4].
2.  **Hyperparameter:** $\sigma$ is fixed empirically to $5$ [S4].
3.  **Rationale:** Sigmoid activations are avoided because they saturate near zero and degrade performance compared to GL functions [S4].

### Pseudocode
The following Python-like pseudocode implements the standard, ZipSplat, and GSGAN variants [G]. It assumes input tensors are PyTorch-compatible [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def gaussian_parameter_activation(pre_act_scales, pre_act_quats, pre_act_opacities, 
                                  pre_act_means=None, variant="standard"):
    """
    Converts raw network outputs into valid Gaussian parameters.
    
    Args:
        pre_act_scales: Tensor of shape (N, 3)
        pre_act_quats: Tensor of shape (N, 4)
        pre_act_opacities: Tensor of shape (N,)
        pre_act_means: Tensor of shape (N, 3), optional
        variant: "standard" (3DGS), "zipsplat" (ZipSplat), or "gsgan"
        
    Returns:
        scales: Tensor of shape (N, 3)
        quats: Tensor of shape (N, 4)
        opacities: Tensor of shape (N,)
        means: Tensor of shape (N, 3), if provided
    """
    # 1. Scales
    if variant == "standard":
        scales = torch.exp(pre_act_scales)
    elif variant == "zipsplat":
        scales = torch.clamp(F.softplus(pre_act_scales - 4.0), min=1e-6, max=15.0)
    elif variant == "gsgan":
        scales = -F.softplus(pre_act_scales)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    # 2. Rotations
    quats = F.normalize(pre_act_quats, p=2, dim=-1)

    # 3. Opacities
    if variant == "standard":
        opacities = torch.sigmoid(pre_act_opacities)
    elif variant == "zipsplat":
        opacities = torch.sigmoid(pre_act_opacities - 1.5)
    elif variant == "gsgan":
        opacities = pre_act_opacities
    else:
        raise ValueError(f"Unknown variant: {variant}")

    # 4. Means (Positions)
    means = None
    if pre_act_means is not None:
        if variant == "zipsplat":
            y = torch.clamp(pre_act_means, min=-5.0, max=5.0)
            means = torch.sign(y) * (torch.exp(torch.abs(y)) - 1.0)
        elif variant == "gsgan":
            means = torch.tanh(pre_act_means)
        else:
            means = pre_act_means

    return scales, quats, opacities, means

def gaussian_like_activation(x, sigma=5.0):
    """
    Applies Gaussian-like (GL) activation to restrict values to [0, 1].
    
    Args:
        x: Input tensor from kernel
        sigma: Hyperparameter, default 5.0
        
    Returns:
        Activated tensor in [0, 1]
    """
    return 1.0 - torch.exp(-sigma * x**2)
```

### Edge Cases and Pitfalls
*   **Precision:** Exponentiating large scale values can lead to overflow. Clamping or using log-space representations (as in ZipSplat) mitigates this [S2, unofficial].
*   **Boundary Conditions:** Opacities must be strictly positive for rendering stability [S2, unofficial]. Sigmoid naturally handles this, but biases (e.g., -1.5 in ZipSplat) must be tuned to avoid saturation [S2, unofficial].
*   **Quaternion Normalization:** Failure to normalize quaternions after network output leads to invalid rotations [S1, unofficial]. Always use normalization.
*   **Scale Constraints:** Scales must be positive [S1, S2, unofficial]. Using `exp` or `softplus` ensures this. Negative scales are physically invalid.
*   **Initialization:** Biases significantly impact early training. Quaternion bias is set to produce an identity rotation matrix, and opacity bias is set to 0.1 [S3].

## Subtopics

### [Gaussian Parameter Extraction](18825-gaussian-parameter-extraction.md)
Gaussian Parameter Extraction retrieves and decodes raw Gaussian parameters from saved model checkpoints at selected training iterations and the final model for statistical analysis. It converts stored latent scaling and opacity values into activated parameters to characterize the internal representation of a trained 3D Gaussian Splatting model. Unlike rendering, which synthesizes images, this method focuses on evaluating attribute distributions and spatial associations rather than direct reconstruction correctness.

### [Activation Function Selection for Gaussian Parameters](20601-activation-function-selection-for-gaussian-parameters.md)
This method defines the specific non-linear transformations applied to raw neural network outputs (pre-activations) to produce valid Gaussian intensity and scaling parameters. It solves the problem of ensuring physical validity (non-negative scales, bounded intensities) while optimizing reconstruction quality [G]. It is distinguished from sibling methods by ablation results comparing sigmoid, tanh, exponential, and softmax activations, highlighting that sigmoid is superior for intensity and exponential is slightly preferred for scaling.

### Gaussian Parameterization
This variant, used in ZipSplat, encodes positions using inverse-log activation, scales using softplus with bias, rotations as normalized quaternions, opacities using sigmoid with bias, and colors as degree-1 spherical harmonics [S2, unofficial]. It initializes all 32 Gaussians of a token from a shared template with a forward bias [S2, unofficial]. Pitfalls include ensuring scales are kept in $[10^{-6}, 0.1]$, opacities above 0.01, and positions within a radius of 10 using squared-hinge penalties [S2, unofficial].

### Gaussian Parameter Prediction from Feature Maps
This variant, used in GSGAN, uses a set of 5 parallel linear layers to synthesize Gaussian parameters (mean, scale, opacity, quaternion, color) from an intermediate feature map, with specific activation functions and camera conditioning [S3]. It uses tanh for mean, negative softplus for scale difference, and specific bias initializations for quaternions, opacities, and scales [S3]. The scale reduction constant $\Delta s$ is calculated based on image resolution and hierarchy levels [S3].

### Gaussian-like (GL) Activation
This variant applies an activation function to the GH kernel output to restrict values to the range $[0, 1]$ for numerical stability and physical significance [S4]. The GL activation is defined as $GL(x) = 1 - \exp(-\sigma x^2)$, where $\sigma$ is fixed to 5 [S4]. Sigmoid activations are avoided because they are more prone to saturation near zero and degrade performance compared to GL functions [S4].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of Gaussians [G]. Each parameter is computed independently per Gaussian [G].
*   **Memory Complexity:** $O(N)$ for storing the pre-activations and activated parameters [G].
*   **Performance:** The choice of activation function significantly impacts convergence speed and final reconstruction quality [G]. ZipSplat uses softplus for scales to handle dynamic ranges and clamping [S2, unofficial]. GSGAN uses negative softplus for scale differences to ensure negative values [S3]. 2DGH uses GL activation to avoid sigmoid saturation near zero [S4].
*   **Strengths:** Ensures physical validity of Gaussian parameters; flexible enough to accommodate various network architectures (linear layers, MLPs); enables stable training through proper initialization and biasing [S1, unofficial][S3].
*   **Limitations:** Requires careful tuning of biases and hyperparameters (e.g., $\sigma$ in GL activation); some variants (like ZipSplat) require additional constraints (clamping, penalties) to prevent degenerate solutions [S2, unofficial].
*   **When to Use:** When rendering or analyzing scenes represented as 3D Gaussian primitives from neural network outputs [S1, S2, unofficial][S3].
*   **When Not to Use:** When the scene representation does not involve Gaussian primitives (e.g., pure voxel or mesh-based representations) [G].

## Background
Gaussian Parameter Activation originated with the introduction of 3D Gaussian Splatting (3DGS) [S1, unofficial]. The standard implementation uses exponential, normalization, and sigmoid activations to decode Gaussian parameters from pre-activations [S1, unofficial]. Subsequent works have refined these activations to improve performance, stability, and efficiency [S2, unofficial][S3][S4]. ZipSplat introduced inverse-log and softplus activations with specific biases for token-based representations [S2, unofficial]. GSGAN proposed a hierarchical prediction approach with specialized activations for scale differences and position bounds [S3]. 2DGH introduced the Gaussian-like (GL) activation to improve numerical stability and spectral coherence in 2D Gaussian splatting [S4].

## Sources
[S1] Fhz2346/3D-Gaussian-Splatting, https://github.com/Fhz2346/3D-Gaussian-Splatting, fetched 2026-10-27 (unofficial)
[S2] ZipSplat: Fewer Gaussians, Better Splats, https://doi.org/10.48550/arXiv.2606.05102, fetched 2026-10-29 (unofficial)
[S3] GSGAN: Adversarial Learning for Hierarchical Generation of 3D Gaussian Splats, https://doi.org/10.52202/079017-2171, fetched 2026-10-29
[S4] 2DGH: 2D Gaussian-Hermite Splatting for High-Quality Rendering and Better Geometry Features, https://doi.org/10.1109/tvcg.2025.3622157, fetched 2026-10-27

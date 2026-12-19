# Straight-Through Estimator (STE) for Gradient Extension

Also called: Identity STE, Straight-Through Estimator, Straight-Through Estimator (STE) for Codec Round-Trip, Surrogate Gradient

## Overview
The Straight-Through Estimator (STE) is a gradient extension technique that enables backpropagation through non-differentiable operations, such as quantization, hard thresholding, or standard codec round-trips, by treating them as identity mappings during the backward pass [S1, S2]. It solves the problem of zero gradients in discrete or black-box transformations, allowing end-to-end optimization of representations that must pass through standard, non-differentiable compression or rendering primitives [S1, S3]. Unlike [Analytical Gradients](7613-analytical-gradients.md) which derive closed-form derivatives, or [Adjoint Method](43-differentiable-volume-rendering.md) approaches that propagate adjoint variables, STE decouples the forward and backward computational graphs, using a simple surrogate gradient that ignores the internal mechanics of the non-differentiable block [S1, S3].

## How it works
**Inputs and Outputs:**
- Input: A tensor or scalar value $v$ (e.g., feature plane, density, or quantization input) [S1, S2].
- Operation: A non-differentiable function $Q(v)$ (e.g., quantization, codec encoding/decoding, hard windowing) [S1, S2, S3].
- Output: The transformed value $\tilde{v} = Q(v)$ and the gradient $\frac{\partial \mathcal{L}}{\partial v}$ for the preceding layer [S2].

**Data Structures:**
- The input $v$ and output $\tilde{v}$ share the same shape and data type (typically floating-point for gradient accumulation, though $\tilde{v}$ may be integer or fixed-point internally before conversion) [S2].
- No additional state is required for the basic identity STE [G].

**Steps:**
1. **Forward Pass:** Compute the output of the non-differentiable operation [S1, S2, S3].
   - For quantization: $\tilde{v} = Q(v)$ [S2].
   - For codec round-trip: $\hat{P} = \mathcal{C}(P)$, where $\mathcal{C}$ is the codec [S1].
   - For hard windowing (e.g., primitive boundary): Determine the rendered image using the hard window function $w(x)$ [S3].
2. **Loss Computation:** Compute the loss $\mathcal{L}$ from the output $\tilde{v}$ (or $\hat{P}$) [S1, S2].
3. **Backward Pass:** Compute the gradient with respect to the output, $\frac{\partial \mathcal{L}}{\partial \tilde{v}}$ [S1, S2].
4. **Gradient Extension:** Apply the identity surrogate to compute the gradient with respect to the input [S1, S2, S3].
   - Formula: $\frac{\partial \mathcal{L}}{\partial v} = \frac{\partial \mathcal{L}}{\partial \tilde{v}} \cdot \frac{\partial \tilde{v}}{\partial v} = \frac{\partial \mathcal{L}}{\partial \tilde{v}} \cdot 1$ [S2].
   - For codecs: $\frac{\partial \mathcal{L}}{\partial P} = \frac{\partial \mathcal{L}}{\partial \hat{P}}$ [S1].
   - For hard windows: Replace the hard window gradient with a smooth surrogate $\tilde{w}(x)$ in the backward pass to allow gradient flow outside the primitive boundary [S3].

**Formulas:**
- **Basic Identity STE:**
  $$ \frac{\partial \mathcal{L}}{\partial v} = \frac{\partial \mathcal{L}}{\partial \tilde{v}} $$
  where $\tilde{v} = Q(v)$ [S2].

- **Hard Window Surrogate (Fourier Splatting):**
  When the forward pass uses a hard window $w(x)$, the backward pass uses a smooth surrogate $\tilde{w}(x)$ to extend gradients:
  $$ \tilde{w}(x) = \operatorname{sigmoid}(\beta x) \cdot \left( \frac{\operatorname{softplus}(\beta x)}{\beta} \right)^{\sigma_i} + \gamma \cdot \operatorname{sigmoid}(\beta x) $$
  where $x = (r_i(\theta_j) - \rho_j)/r_i(\theta_j)$ is the unclamped normalized distance, $\beta$ and $\gamma$ are fixed hyperparameters, and $\sigma_i$ is the density [S3].
  - Note: Gradients for exterior pixels ($x < 0$) are restricted to Fourier coefficients $c_{i,k}$, while position and orientation gradients are computed from interior pixels [S3].

**Parameters:**
- $\beta, \gamma$: Hyperparameters for the smooth surrogate window. Values are fixed during training [S3].
- $Q_s$: Quantization step size (used in noise simulation for training, but the STE itself assumes gradient 1) [S2].

**Edge Cases and Pitfalls:**
- **Bias:** The identity surrogate is biased because it ignores the non-linear distortions (quantization, transforms, entropy coding) introduced by the forward operation [S1]. This can cause gradient mismatch and potential training instability, although empirical evidence suggests it remains robust in practice [S1].
- **Zero Gradient Regions:** Without STE, hard boundaries (e.g., primitive cutoffs) result in zero gradients outside the boundary, preventing optimization of exterior parameters [S3].
- **Stability:** While biased, vanilla STE is often more robust than modified variants under strong distortion (e.g., low-bitrate compression) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ste_quantization_forward(v, Q_s):
    # Forward pass: quantization
    quantized_v = round(v / Q_s) * Q_s
    return quantized_v

def ste_quantization_backward(grad_output):
    # Backward pass: identity mapping
    return grad_output

def ste_codec_forward(P):
    # Forward pass: codec round-trip (black-box operation)
    # Implementation depends on specific codec (e.g., JPEG, HEVC) [S1]
    return P

def ste_codec_backward(grad_output):
    # Backward pass: identity mapping
    return grad_output

def ste_hard_window_forward(x, sigma_i):
    # Forward pass: hard windowing
    return x if x > 0 else 0.0

def ste_hard_window_backward(x, sigma_i, grad_output, beta, gamma):
    # Backward pass: smooth surrogate derivative
    sigmoid_x = 1.0 / (1.0 + math.exp(-beta * x))
    softplus_x = math.log(1.0 + math.exp(beta * x))
    ds_dx = beta * sigmoid_x * (1.0 - sigmoid_x)
    dp_dx = beta * sigmoid_x
    term1 = sigmoid_x * ((softplus_x / beta) ** sigma_i)
    dterm1_dx = ds_dx * ((softplus_x / beta) ** sigma_i) + sigmoid_x * sigma_i * ((softplus_x / beta) ** (sigma_i - 1)) * (1.0 / beta) * dp_dx
    term2 = gamma * sigmoid_x
    dterm2_dx = gamma * ds_dx
    dw_dx = dterm1_dx + dterm2_dx
    # Exterior pixels (x < 0) restrict gradient to Fourier coefficients [S3]
    return grad_output * dw_dx
```

## Subtopics

### [Standard-Codec-in-the-Loop (SCL)](17889-standard-codec-in-the-loop-scl.md)
A training framework that inserts standard, non-differentiable codecs directly into the neural radiance field training loop. It uses vanilla STE to bypass the codec during backpropagation, allowing the use of arbitrary off-the-shelf codecs. It builds on STE by applying it specifically to the quantization and packing steps of feature planes and density grids.

### [Modified Straight-Through Estimator (mSTE)](17910-modified-straight-through-estimator-mste.md)
A gradient extension technique that rescales the detached codec-induced perturbation using its standard deviation. Unlike vanilla STE, which uses a simple identity surrogate, mSTE modulates the backward signal based on the observed scale of quantization errors. It aims to provide a more informative gradient signal in high-bitrate regimes but is less robust than vanilla STE under strong codec distortion.

## Operating characteristics
- **Time Complexity:** The forward pass incurs the cost of the non-differentiable operation (e.g., codec encoding/decoding, quantization). The backward pass is $O(1)$ relative to the operation's complexity, as it only involves copying gradients [S1, S2].
- **Memory Complexity:** Not given in the sources.
- **Performance:** In ablation studies, vanilla STE at high-rate achieved PSNR 33.56, SSIM 0.969, LPIPS 0.182, and training time 1h 14m. At low-rate, it achieved PSNR 31.91, SSIM 0.957, LPIPS 0.267, and training time 1h 9m [S1].
- **Strengths:** Simple to implement; enables optimization through black-box, standard codecs; robust under strong distortion (low-bitrate) [S1].
- **Limitations:** Biased gradients due to ignoring non-linear distortions; potential for training instability if the bias is severe [S1].
- **When to use:** When optimizing through standard, non-differentiable codecs or hard thresholds where analytical gradients are intractable [S1, S3].
- **When not to use:** When optimizing under strong codec distortion (e.g., low-bitrate regimes), as modified variants like mSTE degrade in stability compared to vanilla STE [S1].

## Background
The Straight-Through Estimator was introduced as a technique to address zero-gradient regions in differentiable rendering and optimization [S3]. It has been widely adopted in neural network training to handle non-differentiable operations such as quantization [S2] and codec round-trips [S1]. In the context of volume rendering and radiance fields, it enables the integration of standard compression codecs into the training loop, allowing for the optimization of scene representations under realistic compression constraints [S1]. The method is particularly useful in scenarios where the forward pass must use standard, off-the-shelf tools (e.g., JPEG, HEVC) that lack differentiable implementations [S1].

## Sources
[S1] CATRF: Codec-Adaptive TriPlane Radiance Fields for Volumetric Content Delivery, https://doi.org/10.1109/cvprf71909.2026.00048, fetched 2026-10-30
[S2] GSCodec Studio: A Modular Framework for Gaussian Splat Compression, https://doi.org/10.1109/tcsvt.2026.3654794, fetched 2026-10-29
[S3] Fourier Splatting: Generalized Fourier encoded primitives for scalable radiance fields, https://doi.org/10.48550/arXiv.2603.19834, fetched 2026-10-30

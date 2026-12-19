# Denoising in Inverse Rendering

Also called: Learned Denoising, OptiX denoiser, Primal Denoising

## Overview
This method applies a learned denoiser to rendered images in inverse rendering pipelines to reduce Monte Carlo variance [S1, S2]. It operates directly on pixel-space images rather than radiance field parameters [S1, S2]. However, directly denoising the primal rendered image introduces bias that impedes gradient-based optimization and can cause non-convergence, whereas applying the denoiser to a control variate estimator progressively reduces bias and improves reconstruction quality [S1, S2].

## How it works
**Inputs:**
- The noisy primal rendered image $I_{\text{primal}}$ (RGB) [S1].
- A pre-trained learned denoiser network $D(\cdot)$, such as the OptiX denoiser based on Chaitanya et al. [2017] [S1].

**Outputs:**
- The denoised image $I_{\text{denoised}}$ [S1].

**Data Structures:**
- The denoiser $D$ is a convolutional neural network trained on large datasets of rendered images [S1]. Specific architectural parameters are not provided in the sources.

**Steps:**
1. Apply the learned denoiser to the input image: $I_{\text{denoised}} = D(I_{\text{input}})$ [S1].
2. For optimal results, apply the denoiser to the control variate estimator rather than the primal image, as this progressively reduces bias [S1, S2].

**Edge Cases and Pitfalls:**
- **Bias Introduction:** Directly denoising the primal image adds bias that impedes optimization, potentially turning an unbiased optimization into a non-converging one [S1, S2].
- **Artifacts:** The bias can cause unrealistic artifacts, such as the brightening of the tea in a teapot [S1, S2].
- **Denoiser Choice:** The negative effects are observed with the OptiX denoiser, but similar behavior is expected with other learned denoisers [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_denoiser(input_image, denoiser):
    """Applies a learned denoiser to a rendered image."""
    denoised_image = denoiser(input_image)
    return denoised_image
```

## Operating characteristics
Time and memory complexity are not given in the sources. Directly applying the denoiser to the primal image reduces reconstruction quality [S1, S2]. In a challenging indirect illumination scene, L1 error was $1.47 \times 10^{-2}$ and L2 error was $5.17 \times 10^{-4}$ for the baseline with denoising [S2]. Applying the denoiser to the control variate estimator reduces L1 error to $1.44 \times 10^{-2}$ and L2 error to $4.60 \times 10^{-4}$ in the same scene [S2]. The method reduces visual noise but introduces bias that impedes optimization when applied to the primal image [S1, S2]. It is not recommended for direct primal denoising; instead, denoising the control variate estimator is preferred [S1, S2].

## Background
The method originates from "Recursive Control Variates for Inverse Rendering" by Nicolet et al. (2023) [S1, S2]. Learned denoisers are common in forward Monte Carlo rendering pipelines to reduce noise in final images, but their application in inverse rendering is counter-intuitive due to the requirement for differentiable gradients [S1, S2]. The study demonstrates that while denoising reduces variance, the introduced bias is detrimental to the optimization process [S1, S2]. The authors propose denoising the control variate estimator instead to mitigate these issues [S1, S2].

## Sources
[S1] Recursive Control Variates for Inverse Rendering, https://doi.org/10.1145/3592139, fetched 2026-10-27
[S2] Recursive Control Variates for Inverse Rendering, https://research.nvidia.com/labs/rtr/publication/nicolet2023recursive/, fetched 2026-11-08

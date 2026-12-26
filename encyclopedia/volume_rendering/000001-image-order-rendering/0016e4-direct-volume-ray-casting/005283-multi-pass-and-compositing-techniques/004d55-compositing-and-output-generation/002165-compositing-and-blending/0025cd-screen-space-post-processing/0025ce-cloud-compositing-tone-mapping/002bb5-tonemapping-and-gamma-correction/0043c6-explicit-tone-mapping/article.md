# Explicit Tone Mapping

Also called: Camera response modeling, Gamma Correction, Global Tone-Mapping Function, HDR to LDR Conversion, M(E, EV), Reinhard Tone Mapping, Reinhard Tone-Mapping with Exposure Scaling, Soft Clipping

## Overview
Explicit tone mapping is a post-processing step that compresses the high dynamic range (HDR) RGB image output from volume rendering into a perceptible low dynamic range (LDR) image suitable for display [S1, S2, S3]. Implementations vary: some use a fixed global function combining exposure scaling, a Reinhard operator, and gamma correction [S2, S4, S5], while others parameterize the camera response with explicit white balance and a learnable piece-wise linear function [S3].

## How it works
**Inputs and Outputs**
*   **Input:** An HDR image $I_h$ (or pixel radiance $C_h(\mathbf{r})$) with values in linear RGB space, potentially exceeding the $[0, 1]$ range [S3, S5].
*   **Parameters:** Exposure value $EV$ (or exposure time $\Delta t$), white balance coefficients $\theta_w$, scale factor $\Phi$, and soft-clipping threshold $\tau$ [S2][S3][S4][S5].
*   **Output:** An LDR image $I_l$ with values in the range $[0, 1]$, typically in sRGB space [S1, S5].

**Data Structures**
*   **HDR Image:** A 2D array or tensor of floating-point values representing linear radiance per pixel [S3].
*   **White Balance Parameters:** A vector $\theta_w = [w_r, w_g, w_b]^\top \in \mathbb{R}^3$ [S3].
*   **CRF Control Points:** A set of 256 control points defining a piece-wise linear function for the camera response function [S3].

**Steps**
The pipeline combines exposure adjustment, tone compression, and color space conversion. Sources describe two primary variants:
1.  **Exposure Scaling:** Scale the HDR pixel value $E$ by $2^{EV}$ to simulate camera exposure time $\Delta t$ [S2]. Some implementations use a fixed scale factor $\Phi$ instead, computing $E' = \Phi \Delta t_2 E$ [S4].
    $$ E' = 2^{EV} E $$
2.  **White Balance (Optional):** Apply element-wise multiplication with $\theta_w$ to the HDR pixel color $C_h(\mathbf{r})$ [S3]. The parameters are regularized to be positive for physical plausibility [S3].
    $$ I_w = C_h(\mathbf{r}) \odot \theta_w $$
3.  **Tone Mapping Operator:** Apply a global function to compress the dynamic range [S2]. The standard operator is the Reinhard tone mapper [S1, S2, S4]:
    $$ T(E') = \frac{E'}{E' + 1} $$
    Alternative implementations use a soft clipping function $\phi(x)$ with threshold $\tau = 0.95$ for $x > \tau$ [S5]:
    $$ \phi(x) = \tau + \frac{x-\tau}{1-\tau} \left(1 - e^{-\frac{x-\tau}{1-\tau}}\right) $$
4.  **Camera Response Function (CRF) (Optional):** If a learnable CRF $g$ is used, map $I_w$ to $I_l$ via piece-wise linear interpolation over 256 intervals [S3]. The function enforces boundary conditions $g(0)=0$ and $g(1)=1$ [S3]. For differentiable training, leaky thresholding propagates gradients through saturation:
    $$ g_{\text{leaky}}(x) = \begin{cases} \alpha x & \text{if } x < 0 \\ g(x) & \text{if } 0 \leq x \leq 1 \\ -\frac{\alpha}{\sqrt{x}} + \alpha + 1 & \text{if } x > 1 \end{cases} $$
    where $\alpha$ is a thresholding coefficient [S3].
5.  **Gamma Correction:** Apply gamma correction to convert the linear LDR value to sRGB space [S5]. The standard gamma is $\gamma = 2.2$ [S2, S4, S5].
    $$ I_l = (T(E'))^{\frac{1}{2.2}} $$
    Sources disagree on this step: [S1] explicitly omits gamma correction after tone mapping, whereas [S2, S4, S5] include it.

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def soft_clip(x, tau):
    if x <= tau:
        return x
    term = (x - tau) / (1.0 - tau)
    return tau + term * (1.0 - math.exp(-term))

def explicit_tone_mapping(hdr_image, ev=0.0, white_balance=None, gamma=2.2, use_reinhard=True, tau=0.95):
    """
    Converts an HDR image to LDR using explicit tone mapping.
    hdr_image: list of lists of floats, shape (H, W, 3), linear RGB values.
    """
    ldr_image = []
    delta_t = math.pow(2, ev)

    for row in hdr_image:
        ldr_row = []
        for pixel in row:
            # Step 1: Exposure Scaling
            scaled = [v * delta_t for v in pixel]

            # Step 2: White Balance (Optional)
            if white_balance is not None:
                scaled = [s * wb for s, wb in zip(scaled, white_balance)]

            # Step 3: Tone Mapping Operator
            if use_reinhard:
                tone_mapped = [s / (s + 1.0) for s in scaled]
            else:
                tone_mapped = [soft_clip(s, tau) for s in scaled]

            # Step 4: CRF interpolation (optional, uses 256 control points [S3])
            # Step 5: Gamma Correction
            ldr_pixel = [clamp(v ** (1.0 / gamma), 0.0, 1.0) for v in tone_mapped]
            ldr_row.append(ldr_pixel)
        ldr_image.append(ldr_row)

    return ldr_image
```

**Edge Cases and Pitfalls**
*   **Saturation:** Saturated pixels clipped to $[0, 1]$ provide no gradient information during training. Leaky thresholding or masking is required to propagate loss through these regions [S3].
*   **White Balance Regularization:** White balance parameters must be constrained to positive values to maintain physical plausibility [S3].
*   **Gamma Disagreement:** Implementations differ on whether to apply gamma correction after tone mapping; [S1] omits it, while [S2, S4, S5] apply $\gamma=2.2$ [S1, S2, S4, S5].

## Subtopics

### [HDR-GS Tone Mapping via MLP](19698-hdr-gs-tone-mapping-via-mlp.md)
This method models the inverse tone-mapping function for High Dynamic Range Gaussian Splatting (HDR-GS) by transforming the input signal to a logarithmic domain, thereby enhancing Multi-Layer Perceptron (MLP) training stability and avoiding nonlinearity and discontinuity issues inherent in linear domain multiplication. It differs from traditional non-parametric calibration methods by parameterizing the Camera Response Function (CRF) as a learnable MLP, allowing for joint optimization with the scene representation.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of pixels, as it involves per-pixel arithmetic operations [G].
*   **Memory Complexity:** $O(N)$ for storing the output LDR image [G].
*   **Performance:** Evaluated on Intel HD 530 integrated graphics and mobile devices for interactive applications [S1].
*   **Strengths:** Simple to implement, differentiable (when using smooth operators like Reinhard or soft clipping), and physically interpretable via exposure and white balance parameters [S2, S3].
*   **Limitations:** Global tone mapping may not preserve local contrast as well as adaptive methods.
*   **When to use:** When a simple, differentiable, and fast conversion from HDR to LDR is needed, especially in neural rendering pipelines where tone mapping parameters can be learned or optimized [S2, S3].
*   **When not to use:** When high-fidelity local contrast preservation is required, or when the dynamic range is extremely wide and requires adaptive tone mapping [S2].

## Background
The Reinhard tone mapping operator was introduced by Reinhard et al. in 2002 [S1, S2]. It has been widely adopted in neural radiance field (NeRF) and volume rendering pipelines to generate LDR ground truth images for training and evaluation [S2, S3]. The method is often combined with gamma correction to match the sRGB standard [S2, S5].

## Sources
[S1] Real-time interactive platform-agnostic volumetric path tracing in webGL 2.0, https://doi.org/10.1145/3208806.3208814, fetched 2026-10-28
[S2] HDR-NeRF: High Dynamic Range Neural Radiance Fields, https://xhuangcv.github.io/hdr-nerf/, fetched 2026-10-27
[S3] HDR-Plenoxels: Self-Calibrating High Dynamic Range Radiance Fields, https://doi.org/10.1007/978-3-031-19824-3_23, fetched 2026-10-26
[S4] Seeing through Light and Darkness: Sensor-Physics Grounded Deblurring HDR NeRF from Single-Exposure Images and Events, https://arxiv.org/abs/2601.15475v4, fetched 2026-10-26
[S5] Neural Light Field Estimation for Street Scenes with Differentiable Virtual Object Insertion, https://doi.org/10.1007/978-3-031-20086-1_22, fetched 2026-10-30

# Frequency Annealing

Also called: Annealed Positional Encoding, Coarse-to-Fine Optimization via Positional Encoding Windowing, Fourier Frequency Annealing, Frequency Masking for Positional Encoding, Linear Frequency Annealing, Positional Encoding Frequency Annealing

## Overview
Frequency Annealing is a training regularization strategy that progressively exposes high-frequency components of a [Fourier Positional Encoding](1267-fourier-positional-encoding.md) during optimization to stabilize convergence and prevent high-frequency artifacts [S1][S3, unofficial][S4]. Unlike standard Fourier Positional Encoding which activates all frequency bands simultaneously, Frequency Annealing applies a time-dependent mask or window to the encoding frequencies, forcing the network to learn coarse, low-frequency structures before refining fine details [S3, unofficial][S6, unofficial]. This coarse-to-fine approach mitigates the "noise manipulation" problem where high-frequency noise at initialization becomes difficult to converge [S1], and prevents artifacts caused by naive frequency regularization in Gaussian Splatting [S2].

## How it works
Frequency Annealing modifies the input to the neural network by scaling the sinusoidal components of the positional encoding based on the current training iteration [S3, unofficial][S7]. The core mechanism involves a scheduling variable (e.g., $\alpha$, $\rho$, or $t$) that controls the bandwidth of the effective Neural Tangent Kernel (NTK) or the activation of frequency bands [S4, S8].

### Inputs and Outputs
- **Input**: Original coordinate vector $\mathbf{x}$, current training iteration $n$ (or $t$), total annealing iterations $N_{\text{anneal}}$ (or $T$), and hyperparameters defining the frequency schedule [S1][S3, unofficial][S7].
- **Output**: Annealed positional encoding vector $\gamma'(\mathbf{x})$ with reduced high-frequency content in early stages [S3, unofficial][S7].

### Data Structures
The positional encoding is typically represented as a vector of interleaved sine and cosine values [S3, unofficial].
- **Standard Fourier PE**: $\gamma(\mathbf{x}) = [\mathbf{x}, \gamma_0(\mathbf{x}), \dots, \gamma_{L-1}(\mathbf{x})]$ where $\gamma_k(\mathbf{x}) \in \mathbb{R}^6$ for 3D input [S3, unofficial].
- **Annealed PE**: $\gamma'(\mathbf{x}) = \gamma(\mathbf{x}) \odot \mathbf{M}$ or $\gamma'(\mathbf{x}) = [w_0(\alpha)\sin(\mathbf{x}), \dots, w_{m-1}(\alpha)\cos(2^{m-1}\mathbf{x})]^T$ [S7, S8].

### Formulas and Parameters
Different implementations use slightly different windowing functions, but they share the goal of sliding a window from low to high frequencies [S3, unofficial][S4, S7, S8].

**1. Cosine Window (Deformable NeRF / Nerfies style)**
Used in [S1] and [S8]. The weight for frequency band $k$ is modulated by a parameter $\alpha(n)$ that increases with iteration $n$ [S1, S8].
$$ \gamma_k'(\mathbf{x}) = \gamma_k(\mathbf{x}) \beta_k(n) $$
$$ \beta_k(n) = 2^{1/2} \left(1 - \cos\left(\pi \cdot \text{clamp}(\alpha(n) - k + N_{\text{fmin}}, 0, 1)\right)\right) $$
$$ \alpha(n) = (N_{\text{fmax}} - N_{\text{fmin}}) \frac{n}{N_{\text{anneal}}} $$
- $N_{\text{fmax}}$: Total number of PE frequencies (e.g., 12) [S1].
- $N_{\text{fmin}}$: Number of frequencies active at start (e.g., 8) [S1].
- $N_{\text{anneal}}$: Total iterations for annealing (e.g., $3 \cdot 10^4$) [S1].
- $k$: Index of the frequency band.

**2. Linear/Cosine Schedule (BARF/UP-NeRF style)**
Used in [S3, unofficial]. A scheduling variable $\rho$ linearly increases from 0 to $L$ (total bases) over a fraction of training [S3, unofficial].
$$ w_k(\rho) = \begin{cases} 0 & \text{if } \rho < k \\ 1 - \frac{\cos((\rho - k)\pi)}{2} & \text{if } 0 \le \rho - k < 1 \\ 1 & \text{if } \rho - k \ge 1 \end{cases} $$
$$ \gamma_k(\mathbf{x}; \rho) = w_k(\rho) \cdot [\cos(2^k \pi \mathbf{x}), \sin(2^k \pi \mathbf{x})] $$
- $\rho$: Linearly increases from 0 to $L$ over the first 10%-50% of training iterations [S3, unofficial].
- $L$: Number of frequency bases (e.g., 10 for 3D points, 4 for view direction) [S3, unofficial].

**3. Step-wise Mask (SGCNeRF style)**
Used in [S7]. A binary-like mask $M$ is applied element-wise [S7].
$$ \gamma'(t, T, \mathbf{x}) = \gamma(\mathbf{x}) \odot M(t, T, L) $$
$$ M_i(t, T, L) = \begin{cases} 1 & \text{if } i \le \frac{t \cdot L}{T + 3} \\ \frac{t \cdot L}{T} & \text{if } T + 3 < i \le \frac{t \cdot L}{T + 6} \\ 0 & \text{if } i > \frac{t \cdot L}{T + 6} \end{cases} $$
- $t$: Current iteration.
- $T$: Total iteration steps.
- $L$: Dimension of the PE axis.

**4. Dynamic High-Pass Filter (FreGS style)**
Used in [S2] for Gaussian Splatting. This method separates low and high frequencies in Fourier space and applies a dynamic high-pass filter range $D_t$ [S2].
$$ D_0 < D_t < \frac{(t - T_0)(D - D_0)}{T - T_0} + D_0 $$
- $D_0$: Max range of low-pass filter.
- $D$: Max frequency spectrum range.
- $T_0$: Start iteration for high-frequency introduction.
- This is used to compute progressive frequency loss $L_f$ based on amplitude and phase discrepancies [S2].

### Pseudocode
The following pseudocode implements the [S1] cosine window approach. Steps not explicitly detailed in the sources are marked with comments [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def frequency_annealing_pe(x, iteration, anneal_iterations, 
                           num_frequencies, min_frequencies):
    """
    Computes frequency-annealed positional encoding per [S1].
    x: scalar or array-like input coordinate.
    iteration: current training step (int).
    anneal_iterations: total steps for annealing (int).
    num_frequencies: N_fmax (int).
    min_frequencies: N_fmin (int).
    """
    # 1. Compute annealing parameter alpha(n) [S1]
    n = min(iteration, anneal_iterations)
    alpha = (num_frequencies - min_frequencies) * (n / anneal_iterations)

    annealed_pe = []

    # 2. Iterate over frequency bands [S1]
    for k in range(num_frequencies):
        # 3. Compute window weight beta_k(n) [S1]
        shift = alpha - k + min_frequencies
        clamped_shift = max(0.0, min(1.0, shift))
        weight = math.sqrt(2.0) * (1.0 - math.cos(math.pi * clamped_shift))

        # 4. Apply to sine and cosine components [S1]
        freq = 2.0 ** k
        scaled_x = freq * math.pi * x
        annealed_pe.append(weight * math.cos(scaled_x))
        annealed_pe.append(weight * math.sin(scaled_x))

    # 5. Concatenate with original coordinates [S3, unofficial]
    # Note: For batched inputs, use numpy/torch broadcasting instead of list append.
    return [x] + annealed_pe
```

### Edge Cases and Pitfalls
- **High-Frequency Noise**: Without annealing, high-frequency noise at initialization is hard to manipulate and converges to incorrect geometry [S1].
- **Local Minima**: Large motions in dynamic scenes create many local minima; disabling coarse-to-fine regularization causes significant performance drops [S4].
- **Over-Smoothing**: In early stages, truncating high frequencies can lead to over-smoothing if the schedule is too slow [S7].
- **Naive Regularization Artifacts**: Applying frequency regularization without distinguishing low/high frequencies (naive approach) leads to restricted densification and artifacts in Gaussian Splatting [S2].

## Subtopics

### [Positional Encoding with Linear Annealing](10547-positional-encoding-with-linear-annealing.md)
Positional Encoding with Linear Annealing is a frequency scheduling technique that progressively exposes frequency bands of a positional encoding based on a progress parameter, masking lower frequencies at progress=0 and exposing all at progress=1. It differs from standard Fourier Positional Encoding by introducing a progress-dependent mask applied to the sine and cosine components. It is chosen when a simple linear or cosine ramp of frequency bandwidth is sufficient to stabilize training, such as in unconstrained pose-prior-free NeRF.

### Windowed Positional Encoding
A technique to control the bandwidth of an MLP's Neural Tangent Kernel (NTK) by weighting frequency bands of positional encoding with a window function, enabling coarse-to-fine optimization to prevent overfitting and underfitting [S8]. The window function for frequency band index $j$ and parameter $\alpha$ is $w_j(\alpha) = \frac{1 - \cos(\pi \text{clamp}(\alpha - j, 0, 1))}{2}$, where $j \in \{0, \dots, m - 1\}$ and $\alpha \in [0, m]$ [S8]. The windowed positional encoding is computed as $\gamma_\alpha(x) = [w_0(\alpha)\sin(x), \dots, w_{m-1}(\alpha)\cos(2^{m-1}x)]^T$ [S8]. Linearly increasing $\alpha$ slides a truncated Hann window down the frequency bands [S8]. A parameter $\beta$ controls ambient dimensions; setting $\beta=0$ disables identity concatenation, allowing ambient dimensions to be collapsed during initial optimization phases [S8]. Optimization schedules typically fix $\beta=0$ for a set number of iterations (e.g., 1000), then linearly ease in frequencies over a longer phase (e.g., 10k iterations) [S8].

### Multi-Positional Encoding (MPE)
A method that modulates tri-plane features with positional encoding to improve surface reconstruction [S9]. It tests different frequency band (FB) configurations: 2FB ({8}), 4FB ({4,8,16}), and 6FB ({1,2,4,8,16}) [S9]. Four frequency bands (4FB) performed the best in experiments [S9]. SAC+MPE (4FB) is superior to MSA+SAC and MSA+MPE architectures [S9].

## Operating characteristics
- **Time Complexity**: Adds negligible overhead to the forward pass, requiring only the computation of window weights and element-wise multiplication [G].
- **Memory Complexity**: No additional memory is required beyond the standard PE storage [G].
- **Performance**: Significantly improves geometry predictions and reduces noisy normal maps in outdoor scenes [S1]. In few-shot NeRF, it yields higher PSNR and SSIM compared to full PE [S5]. In dynamic scenes, it prevents performance drops associated with large motions [S4].
- **Strengths**: Stabilizes optimization and prevents high-frequency artifacts [S1][S3, unofficial][S4]; handles large motions better by avoiding local minima [S4].
- **Limitations**: Requires careful tuning of annealing schedule parameters ($N_{\text{anneal}}$, $K$, etc.) [S1][S6, unofficial].

## Background
Frequency Annealing originated from the need to stabilize the optimization of Neural Radiance Fields (NeRF) and related implicit neural representations [S4, S8]. It was notably employed in Deformable NeRF (Nerfies) [S4, S8] and BARF (Blending Artificially Realistic NeRF) [S3, unofficial] to enable coarse-to-fine optimization. The technique leverages the property that the number of frequencies in positional encoding controls the bandwidth of the MLP's Neural Tangent Kernel (NTK) [S8]. By gradually increasing the effective bandwidth, the network mitigates high-frequency truncation and over-smoothing in early training stages [S7]. Large motions create many local minima, which coarse-to-fine regularization helps avoid [S4]. It has since been adapted for 3D Gaussian Splatting (FreGS) [S2] and other few-shot rendering tasks [S7].

## Sources
[S1] NeRF for Outdoor Scene Relighting, https://doi.org/10.1007/978-3-031-19787-1_35, fetched 2026-10-26
[S2] FreGS: 3D Gaussian Splatting with Progressive Frequency Regularization, https://doi.org/10.1109/cvpr52733.2024.02024, fetched 2026-10-26
[S3] UP-NeRF: Unconstrained Pose-Prior-Free Neural Radiance Fields, https://arxiv.org/abs/2311.03784v2, fetched 2026-10-26 (unofficial)
[S4] Nerfies: Deformable Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00581, fetched 2026-10-26
[S5] SPARF: Neural Radiance Fields from Sparse and Noisy Poses, https://doi.org/10.1109/cvpr52729.2023.00408, fetched 2026-10-26
[S6] GeCoNeRF: Few-Shot Neural Radiance Fields via Geometric Consistency, https://core.ac.uk/works/309257742, fetched 2026-11-01 (unofficial)
[S7] SGCNeRF: Few-Shot Neural Rendering via Sparse Geometric Consistency Guidance, https://doi.org/10.1109/tcsvt.2025.3610950, fetched 2026-10-30
[S8] HyperNeRF, https://doi.org/10.1145/3478513.3480487, fetched 2026-10-28
[S9] PET-NeuS: Positional Encoding Tri-Planes for Neural Surfaces, http://arxiv.org/abs/2305.05594v1, fetched 2026-10-27

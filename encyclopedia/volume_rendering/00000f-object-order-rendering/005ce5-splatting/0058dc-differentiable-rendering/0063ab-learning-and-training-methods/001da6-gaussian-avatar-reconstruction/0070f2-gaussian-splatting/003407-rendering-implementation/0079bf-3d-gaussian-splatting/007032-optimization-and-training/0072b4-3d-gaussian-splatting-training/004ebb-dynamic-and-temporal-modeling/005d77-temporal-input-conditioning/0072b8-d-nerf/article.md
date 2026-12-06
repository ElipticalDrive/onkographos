# D-NeRF

Also called: Deformable Neural Radiance Fields, Nerfies, Neural Radiance Fields for Dynamic Scenes

## Overview
D-NeRF synthesizes novel views at arbitrary time instants for dynamic scenes with complex non-rigid geometries, solving the problem of view synthesis when the scene deforms over time [S1]. It sets itself apart from naive extensions of NeRF (which map $(x, y, z, t)$ directly to radiance) by decomposing the representation into a static canonical space and a time-dependent deformation field, effectively exploiting temporal redundancy [S1]. Unlike T-NeRF, which uses a 6D input $(x, y, z, \theta, \phi, t)$ without an intermediate canonical mapping, D-NeRF anchors all time instances to a common configuration [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sparse set of $T$ RGB images $\{I_t\}_{t=1}^T$ captured by a monocular camera, where each image $I_t \in \mathbb{R}^{H \times W \times 3}$ is associated with a camera pose $T_t \in \mathbb{R}^{4 \times 4}$ (SE(3)) at time $t$ [S1, S4]. The method assumes a single view per time instant [S1].
*   **Outputs:** Rendered RGB images $C'(p, t)$ for any pixel $p$, viewing direction $d$, and time $t$ [S1].

**Data Structures:**
The model consists of two deep fully connected networks (MLPs) without convolutional layers [S1]:
1.  **Deformation Network ($\Psi_t$):** Maps a 3D point $x$ and time $t$ to a displacement vector $\Delta x$ [S1].
    *   Architecture: 8-layer MLP with ReLU activations [S1].
    *   Output: No non-linearity applied to $\Delta x$ [S1].
2.  **Canonical Network ($\Psi_x$):** Maps a canonical 3D point $x'$ and viewing direction $d$ to volume density $\sigma$ and emitted color $c$ [S1].
    *   Architecture: 8-layer MLP with ReLU activations [S1].
    *   Output: Sigmoid non-linearity applied to $c$ and $\sigma$ [S1].

**Positional Encoding:**
Raw coordinates are encoded using $\gamma(p) = \langle (\sin(2^l \pi p), \cos(2^l \pi p)) \rangle_{l=0}^{L-1}$, applied independently to each coordinate component [S1].
*   For spatial coordinates $x$: $L = 10$ [S1].
*   For viewing direction $d$ and time $t$: $L = 4$ [S1].

**Numbered Steps:**
1.  **Canonical Configuration Definition:** Define the canonical scene as the scene at time $t=0$. Enforce that the deformation displacement is zero at $t=0$: $\Psi_t(x, 0) = 0$ for all $x$ [S1]. For $t \neq 0$, $\Psi_t(x, t) = \Delta x$ [S1].
2.  **Ray Sampling:** For a pixel $p$ at time $t$, cast a ray $x(h) = o + hd$ from camera center $o$ with direction $d$, bounded by near $h_n$ and far $h_f$ distances [S1].
3.  **Stratified Sampling:** Draw $N$ samples $\{h_n\}_{n=1}^N$ from evenly-spaced ray bins in $[h_n, h_f]$ using stratified sampling [S1].
4.  **Deformation Transform:** For each sample $h_n$, compute the transformed point in canonical space: $p(h_n, t) = x(h_n) + \Psi_t(x(h_n), t)$ [S1].
5.  **Canonical Query:** Query the canonical network with the transformed point and viewing direction: $[c(p(h_n, t), d), \sigma(p(h_n, t))] = \Psi_x(p(h_n, t), d)$, where $c$ is the emitted color and $\sigma$ is the volume density [S1].
6.  **Volume Rendering Approximation:** Compute the accumulated transmittance and opacity for each sample. Let $\delta_n = h_{n+1} - h_n$ be the distance between quadrature points [S1].
    *   Opacity: $\alpha(h_n, t, \delta_n) = 1 - \exp(-\sigma(p(h_n, t)) \delta_n)$ [S1].
    *   Transmittance: $T'(h_n, t) = \exp\left(-\sum_{m=1}^{n-1} \sigma(p(h_m, t)) \delta_m\right)$ [S1].
7.  **Pixel Color Computation:** Approximate the pixel color $C'(p, t)$ as: $C'(p, t) = \sum_{n=1}^{N} T'(h_n, t) \alpha(h_n, t, \delta_n) c(p(h_n, t), d)$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def positional_encoding(p, L):
    """Applies positional encoding to scalar or vector p."""
    encoded = []
    for coord in p:
        for l in range(L):
            freq = 2**l * math.pi * coord
            encoded.append(math.sin(freq))
            encoded.append(math.cos(freq))
    return encoded

def deformation_network(x_enc, t_enc):
    """[G] Sources do not provide trained weights. Implementation requires a trained 8-layer MLP."""
    # Placeholder structure: linear projection of concatenated x_enc and t_enc
    # Output dimension is 3 (delta_x). No non-linearity applied.
    return [0.0, 0.0, 0.0]

def canonical_network(x_prime_enc, d_enc):
    """[G] Sources do not provide trained weights. Implementation requires a trained 8-layer MLP."""
    # Placeholder structure: linear projection of concatenated x_prime_enc and d_enc
    # Output dimension is 4 (R, G, B, sigma). Sigmoid applied to all outputs.
    return [0.5, 0.5, 0.5, 1.0]

def uniform(a, b):
    """Deterministic uniform draw for reproducibility (midpoint of bin)."""
    return (a + b) / 2.0

def render_pixel(camera_pos, camera_dir, t, h_n, h_f, N_samples):
    """Renders a single pixel at time t."""
    # 1. Stratified Sampling
    bin_size = (h_f - h_n) / N_samples
    samples = []
    for i in range(N_samples):
        h_start = h_n + i * bin_size
        h_end = h_n + (i + 1) * bin_size
        h_sample = uniform(h_start, h_end)
        samples.append(h_sample)
    samples.sort()
    
    color_acc = [0.0, 0.0, 0.0]
    transmittance = 1.0
    
    # 2. Iterate samples
    for i, h in enumerate(samples):
        # Ray point
        x_h = [camera_pos[j] + h * camera_dir[j] for j in range(3)]
        
        # 3. Deformation
        x_enc = positional_encoding(x_h, L=10)
        t_enc = positional_encoding([t], L=4)
        delta_x = deformation_network(x_enc, t_enc)
        
        # Canonical point x' = x + delta_x
        x_prime = [x_h[j] + delta_x[j] for j in range(3)]
        
        # 4. Canonical Query
        x_prime_enc = positional_encoding(x_prime, L=10)
        d_enc = positional_encoding(camera_dir, L=4)
        out = canonical_network(x_prime_enc, d_enc)
        color = out[:3]
        sigma = out[3]
        
        # 5. Opacity and Transmittance
        delta = samples[i+1] - h if i < N_samples - 1 else h_f - h
        alpha = 1.0 - math.exp(-sigma * delta)
        
        # Accumulate color
        weight = transmittance * alpha
        color_acc = [color_acc[j] + weight * color[j] for j in range(3)]
        
        # Update transmittance
        transmittance = transmittance * (1.0 - alpha)
        
        # Early termination if transmittance is very small
        if transmittance < 1e-5:
            break
            
    return color_acc
```

**Parameters:**
*   **Canonical Time:** $t=0$ [S1].
*   **Positional Encoding Depth:** $L=10$ for $x$, $L=4$ for $d$ and $t$ [S1].
*   **Network Depth:** 8 layers for both $\Psi_t$ and $\Psi_x$ [S1].
*   **Training:**
    *   Images: $400 \times 400$ [S1].
    *   Iterations: 800,000 [S1].
    *   Batch Size: $N_s = 4096$ rays [S1].
    *   Samples per Ray: 64 [S1].
    *   Optimizer: Adam, learning rate $5 \times 10^{-4}$, $\beta_1=0.9$, $\beta_2=0.999$, exponential decay to $5 \times 10^{-5}$ [S1].
    *   Curriculum Learning: Input images are sorted by timestamp and added incrementally to improve convergence [S1].

**Edge Cases and Pitfalls:**
*   **Complex Motions:** Deformation fields are difficult to learn when complex scene motions exist, leading to blurry results similar to Neural Volumes [S6].
*   **Topology Changes:** The method cannot handle topological changes (e.g., objects appearing/disappearing) because the deformation field must be continuous [S7].
*   **Single View per Time:** The method is designed for sparse monocular input (one view per time instant) [S1].

## Subtopics

### [Dynamic NeRF Guided by Projected Colors](8882-dynamic-nerf-guided-by-projected-colors.md)
Replaces explicit temporal coordinate $t$ with multi-view projected color statistics to improve point correspondence estimation. Chosen when correspondence tracking in space-time is difficult due to motion.

## Operating characteristics
*   **Time Complexity:** Training is intensive, requiring 800k iterations on a single Nvidia GTX 1080 for 2 days [S1]. Rendering speed scales linearly with the number of samples $N$ and network inference time.
*   **Memory Complexity:** Depends on the MLP parameters for $\Psi_t$ and $\Psi_x$. No explicit voxel grid is stored, unlike grid-based methods [S1].
*   **Performance:** On the 'Hell Warrior' scene, D-NeRF achieves MSE $31 \times 10^{-4}$, PSNR 23.19, SSIM 0.93, LPIPS 0.08, compared to NeRF's MSE $44 \times 10^{-3}$, PSNR 13.52, SSIM 0.81, LPIPS 0.25 [S1]. On the 'T-Rex' scene, D-NeRF achieves MSE $5 \times 10^{-4}$, PSNR 32.80, SSIM 0.98, LPIPS 0.03, compared to NeRF's MSE $21 \times 10^{-3}$, PSNR 18.19, SSIM 0.89, LPIPS 0.14 [S1].
*   **Strengths:** Handles rigid, articulated, and non-rigid motions from a single monocular camera without ground-truth geometry [S1].
*   **Limitations:** Struggles with complex motions resulting in blurriness; cannot handle topological changes [S6, S7].

## Background
D-NeRF was proposed by Pumarola et al. in 2020/2021 [S1]. It extends NeRF to dynamic scenes by introducing time $t$ as an additional input and splitting the representation into a deformation network and a canonical radiance network [S2]. It is compared against Neural Volumes (NV) [S6] and T-NeRF [S1]. T-NeRF represents the scene with a 6D input $(x,y,z,\theta,\phi,t)$ directly without canonical mapping [S1]. D-NeRF is also related to Nerfies (Park et al., 2020), which uses a similar approach [S5, unofficial].

## Sources
[S1] D-NeRF: Neural Radiance Fields for Dynamic Scenes, https://doi.org/10.1109/cvpr46437.2021.01018, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S4] Neural Radiance Fields-Comprehensive Survey, https://zenodo.org/records/7597137, fetched 2026-10-26
[S5] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S6] Representing Volumetric Videos as Dynamic MLP Maps, https://arxiv.org/abs/2304.06717, fetched 2026-10-29
[S7] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31

# Neural Radiance Distribution Field

Also called: Inverse Volume Rendering with Radiance Fields, MLP-based NeRF, NeRDF (Neural Radiance Distribution Field), NeRF methodology, Original NeRF, Vanilla NeRF

## Overview
Neural Radiance Distribution Field (NeRDF) is a method for efficient novel view synthesis that combines the 3D prior consistency of NeRF with the single-evaluation rendering speed of NeLF [S1][Parent](1185-nerf-neural-radiance-fields.md). Unlike NeRF, which queries a network for every sample point along a ray, NeRDF takes the entire camera ray as input and predicts a parametric radiance distribution (opacity and color coefficients) along that ray using a single forward pass [S1]. This allows the final pixel color to be computed via volume rendering integration over the predicted distribution, enabling real-time performance with significantly smaller network sizes than direct ray-to-pixel methods [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A camera ray $\mathbf{r}$, defined by origin $o$ and direction $d$.
*   **Output:** Opacity coefficients $\mathbf{w}^\sigma$ and color coefficients $\mathbf{w}^C$, which define the radiance distribution along the ray [S1]. The final output is the synthesized pixel color $\hat{C}(\mathbf{r})$ [S1].

**Data Structures:**
The core data structure is an 8-layer Multi-Layer Perceptron (MLP) [S1].
*   **Architecture:** 8 fully connected layers with ReLU activation [S1].
*   **Width:** 384 channels (standard configuration) [S1].
*   **Skip Connections:** Added between neighboring layers [S1].
*   **Input Encoding:**
    *   Ray origin $o$: Frequency-based positional encoding with 10 frequencies [S1].
    *   Ray direction $d$: Spherical Harmonic (SH) embedding with 8 degrees, resulting in a 64-dimensional vector [S1].
    *   Path points: $N=16$ points sampled along the ray are embedded using frequency-based positional encoding (10 frequencies) [S1].
    *   The final input vector is the concatenation of encoded origin, direction, and path points [S1].
*   **Output Layer:** Outputs $8K$ channels [S1]. Given $K$ frequencies, this corresponds to $2K$ coefficients for opacity and $2K$ for color, where each coefficient likely has 2 components to sum to $8K$ [S1].

**Parameters:**
*   $K$: Number of Fourier frequencies. Default is 12 [S1]. Range 4–24 is robust [S1].
*   $N$: Number of path points for input encoding. Default is 16 [S1].
*   Rendering Samples: 64 uniform samples used to approximate the volume rendering integration [S1].
*   Learning Rate: $5 \times 10^{-4}$ [S1].
*   Iterations: 400,000–600,000 [S1].
*   Batch Size: 1 view origin and 2,048 directions [S1].
*   VDC Weight ($\lambda$): 0.1 [S1].

**Numbered Steps:**

1.  **Input Encoding:** Encode ray origin $o$ using positional encoding $\gamma(o)$ with 10 frequencies [S1]. Encode ray direction $d$ using SH embedding $\phi(d)$ with 8 degrees (64-dim) [S1]. Sample $N=16$ points $t_i$ along the ray $\mathbf{r}$ using stratified sampling [S1]. Encode the sampled points $r(t_i)$ using positional encoding $\gamma(r(t_i))$ [S1]. Concatenate: $x_{in} = [\gamma(o), \phi(d), \gamma(r(t_1)), \dots, \gamma(r(t_N))]$ [S1].
2.  **Network Forward Pass:** Pass $x_{in}$ through the 8-layer MLP to obtain output vector $y$ of size $8K$ [S1]. Reshape/interpret $y$ as coefficients $\mathbf{w}^\sigma$ (opacity) and $\mathbf{w}^C$ (color) [S1].
3.  **Radiance Distribution Parameterization:** Define the ray length $T$ (distance from near to far plane) [S1]. Define trigonometric basis functions $\mathcal{T}_i(t)$ for $i = 0, \dots, 2K-1$:
    $$ \mathcal{T}_i(t) = \begin{cases} \cos\left(\frac{i\pi}{T}t\right) & \text{for even } i \\ \sin\left(\frac{(i+1)\pi}{T}t\right) & \text{for odd } i \end{cases} $$
    Compute opacity distribution $\sigma(t)$ and color distribution $C(t)$ along the ray distance $t$:
    $$ \sigma(t) = \sum_{i=0}^{2K-1} w_i^\sigma \cdot \mathcal{T}_i(t) $$
    $$ C(t) = \sum_{i=0}^{2K-1} w_i^C \cdot \mathcal{T}_i(t) $$
    Note: $\sigma(t)$ must be non-negative. The source implies the coefficients define the distribution, but does not explicitly state a post-processing clamp or softplus for $\sigma(t)$ in the rendering step, though standard volume rendering requires $\sigma \ge 0$ [S1][S3]. [G: In practice, a softplus or ReLU is applied to $\sigma(t)$ to ensure non-negativity for volume rendering.]
4.  **Volume Rendering Integration:** Sample $M=64$ uniform points $t_j$ along the ray interval $[t_n, t_f]$ [S1]. Compute $\sigma_j = \sigma(t_j)$ and $c_j = C(t_j)$ [S1]. Compute transmittance $T_j$ and final color $\hat{C}(\mathbf{r})$:
    $$ T_j = \exp\left(-\sum_{k=1}^{j-1} \sigma_k \Delta t_k\right) $$
    $$ \hat{C}(\mathbf{r}) = \sum_{j=1}^{M} T_j (1 - \exp(-\sigma_j \Delta t_j)) c_j $$
    where $\Delta t_k = t_k - t_{k-1}$ [S1][S4, unofficial].
5.  **Training (Optimization):**
    *   **Loss Function:** Minimize the L2 loss between rendered color $\hat{C}(\mathbf{r})$ and ground truth $C(\mathbf{r})$:
        $$ L_{render} = \sum_{\mathbf{r}} \|\hat{C}(\mathbf{r}) - C(\mathbf{r})\|_2^2 $$
    *   **Online View Sampling (OVS):** During training, randomly sample camera poses to generate pseudo-data (ray origins and directions) on the fly, rather than using pre-computed views [S1].
    *   **Volume Density Constraint (VDC):** To enforce 3D consistency, add a loss term comparing the normalized volume density $\hat{\sigma}_1(t)$ from NeRDF with the volume density $\hat{\sigma}_2(\mathbf{r}(t))$ from a teacher NeRF:
        $$ M_{vdc} = \lambda \sum_{\mathbf{r}} \sum_t \|\hat{\sigma}_1(t) - \hat{\sigma}_2(\mathbf{r}(t))\|_2^2 $$
    *   **Total Loss:** $L_{total} = L_{render} + M_{vdc}$ [S1].
    *   Optimize network parameters using gradient descent with learning rate $5 \times 10^{-4}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def positional_encoding(x, num_freqs=10):
    encoded = []
    for freq in range(num_freqs):
        scale = 2.0 ** freq
        for val in x:
            encoded.append(math.sin(val * scale * math.pi))
            encoded.append(math.cos(val * scale * math.pi))
    return encoded

def sh_embedding(direction, degrees=8):
    x, y, z = direction
    embedding = []
    for i in range(degrees):
        for j in range(2 * i + 1):
            embedding.append(math.sin(x * (i + 1)) * math.cos(y * (j + 1)) * math.exp(-z * i))
    return embedding[:64]

def compute_basis(t, indices, T_ray):
    basis = []
    for ti in t:
        row = []
        for idx in indices:
            if idx % 2 == 0:
                row.append(math.cos((idx * math.pi / T_ray) * ti))
            else:
                row.append(math.sin(((idx + 1) * math.pi / T_ray) * ti))
        basis.append(row)
    return basis

def nerdf_forward(rays_o, rays_d, near, far, K=12, N=16, width=384):
    B = len(rays_o)
    ray_lengths = [f - n for n, f in zip(near, far)]
    
    # 1. Input Encoding
    enc_o = [positional_encoding(o) for o in rays_o]
    rays_d_norm = [d / math.sqrt(sum(c**2 for c in d)) for d in rays_d]
    enc_d = [sh_embedding(d) for d in rays_d_norm]
    
    enc_pts = []
    for i in range(B):
        pts_enc = []
        for j in range(N):
            t_j = near[i] + ray_lengths[i] * (j + 0.5) / N
            pt = [rays_o[i][k] + t_j * rays_d_norm[i][k] for k in range(3)]
            pts_enc.extend(positional_encoding(pt))
        enc_pts.append(pts_enc)
        
    x_in = [enc_o[i] + enc_d[i] + enc_pts[i] for i in range(B)]
    
    # 2. MLP Forward Pass (8 layers, width 384, skip connections)
    # [G: Standard MLP forward pass with ReLU and skip connections between neighboring layers]
    h = x_in
    for layer_idx in range(8):
        h = [h[i] for i in range(B)] # Placeholder for linear transformation
        if layer_idx < 7:
            h = [h[i] + x_in[i] for i in range(B)] # Skip connection
            h = [max(0.0, v) for v in h] # ReLU
    coeffs = h # Output size 8K
    
    # 3. Radiance Distribution & Rendering
    M = 64
    t_render = []
    for i in range(B):
        t_render.append([near[i] + ray_lengths[i] * (j + 0.5) / M for j in range(M)])
        
    indices = list(range(2 * K))
    basis = [compute_basis(t_render[i], indices, ray_lengths[i]) for i in range(B)]
    
    # Split coefficients: 2K for sigma, 2K each for R, G, B
    w_sigma = [coeffs[i][:2*K] for i in range(B)]
    w_R = [coeffs[i][2*K:4*K] for i in range(B)]
    w_G = [coeffs[i][4*K:6*K] for i in range(B)]
    w_B = [coeffs[i][6*K:8*K] for i in range(B)]
    
    rendered_colors = []
    for i in range(B):
        sigma_vals = [sum(w * b for w, b in zip(w_sigma[i], row)) for row in basis[i]]
        R_vals = [sum(w * b for w, b in zip(w_R[i], row)) for row in basis[i]]
        G_vals = [sum(w * b for w, b in zip(w_G[i], row)) for row in basis[i]]
        B_vals = [sum(w * b for w, b in zip(w_B[i], row)) for row in basis[i]]
        
        sigma_vals = [max(0.0, s) for s in sigma_vals]
        
        dt = [t_render[i][j+1] - t_render[i][j] for j in range(M-1)]
        dt.append(dt[-1])
        alpha = [1.0 - math.exp(-s * d) for s, d in zip(sigma_vals, dt)]
        transmittance = [math.exp(-sum(sigma_vals[:j]) * dt[j-1] if j > 0 else 0) for j in range(M)]
        
        R = sum(t * a * r for t, a, r in zip(transmittance, alpha, R_vals))
        G = sum(t * a * g for t, a, g in zip(transmittance, alpha, G_vals))
        B = sum(t * a * b for t, a, b in zip(transmittance, alpha, B_vals))
        rendered_colors.append((R, G, B))
        
    return rendered_colors
```

## Operating characteristics
*   **Speed:** NeRDF achieves ~21 FPS on an RTX 3090 for the LLFF dataset with an 8-layer MLP, which is ~100x faster than original NeRF and ~5x faster than R2L [S1]. With optimized inference (tiny-cuda-nn), it reaches ~369 FPS [S1].
*   **Memory:** NeRDF-8 uses 5.1 MB memory, significantly less than NeX (89.0 MB) and comparable to R2L-16 (4.6 MB) [S1].
*   **Quality:** NeRDF-8 achieves 26.53 dB PSNR on LLFF, comparable to R2L-16 (24.42 dB) and better than RSEN-4 (25.58 dB) [S1]. NeRDF-48 achieves 27.19 dB PSNR [S1].
*   **Strengths:** Single network evaluation per ray, small network size, real-time capability on consumer GPUs [S1].
*   **Limitations:** Requires further expansion to effectively handle 360-degree scenes with high fidelity [S1]. Requires a teacher NeRF for knowledge distillation (VDC loss) [S1].

## Background
NeRDF was introduced by Wu et al. in 2023 [S1]. It builds on the concepts of NeRF [S2][S3] and NeLF [S1], aiming to bridge the gap between quality and speed. It uses a knowledge distillation framework inspired by R2L [S1].

## Sources
[S1] Efficient View Synthesis with Neural Radiance Distribution Field, https://doi.org/10.1109/iccv51070.2023.01696, fetched 2026-10-26
[S2] Neural Radiance Fields-Based 3D Reconstruction of Power Transmission Lines Using Progressive Motion Sequence Images., https://doi.org/10.3390/s23239537, fetched 2026-10-26
[S3] 3D Reconstruction with Fast Dipole Sums, https://doi.org/10.1145/3687914, fetched 2026-10-28
[S4] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)

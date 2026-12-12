# Neural Volume Rendering Training (MSE)

Also called: Hierarchical Geometric Guidance (HGG), Joint Training of Fourier Feature Volume and MLP, Training and Encoding Pipeline

## Overview
Neural Volume Rendering Training (MSE) refers to the core optimization loop for training Implicit Neural Representations (INRs) of radiance fields, specifically focusing on minimizing the discrepancy between rendered and observed pixel colors using robust loss functions like Huber loss [S1][S2, unofficial]. It solves the problem of reconstructing continuous volumetric scenes from sparse 2D images by jointly optimizing scene geometry (density) and appearance (color) [S1][S2, unofficial]. What sets this method apart from standard NeRF training is the specific integration of hierarchical geometric guidance (HGG) for sampling initialization and the use of compact Fourier feature volumes with run-length encoded density caching for efficient implementation [S1][S2, unofficial]. It builds on [Optimization Loops and Training Procedures](5622-optimization-loops-and-training-procedures.md) [S1][S2, unofficial].

## How it works
**Inputs:**
- A set of posed images $I_k$ with known camera extrinsics and intrinsics [S1][S2, unofficial].
- Sparse depth priors $t_{depth}$ derived from Structure-from-Motion (SfM) [S2, unofficial].
- Hyperparameters: learning rate, optimizer settings, number of iterations $N_{total}$, hierarchical iterations $N_{hgg}$, volume quantization size $Q$, factorized components $R$, frequency levels $L$, feature dimension $D$ [S1][S2, unofficial].

**Outputs:**
- Optimized Fourier feature volume $V$ [S1].
- Optimized shallow MLP weights $\theta$ for the color network $g_\theta$ [S1].
- Voxel-based density cache encoded with Run-Length Encoding (RLE) [S1].

**Data Structures:**
1.  **Fourier Feature Volume $V$:** A 3D grid storing frequency parameters. Size depends on scene bounds and quantization $Q$ [S1].
2.  **Shallow MLP $g_\theta$:**
    -   Input: Feature vector of size $F = 32$ (derived from $2 \times L \times C$) [S1].
    -   Layer 1: Linear layer producing a scalar density value and a 15-length feature vector [S1].
    -   Layer 2: 2-layer MLP with a size 16 hidden layer, taking the 15-length feature vector and degree three spherical harmonics (length 16) of the viewing direction, outputting RGB color [S1].
    -   Total parameters: 1,072 [S1].
3.  **Density Cache:** Voxel-based cache for accelerated ray integration, encoded using Run-Length Encoding (RLE) [S1].

**Numbered Steps:**

1.  **Initialization:**
    -   Initialize the Fourier feature volume $V$ and MLP weights $\theta$ [S1].
    -   Set initial near plane $t_n$ and far plane $t_f$ close to the sparse depth prior $t_{depth}$ to define a local sampling region [S2, unofficial].
    -   Set $\epsilon_{hgg} = 0.2$ and $N_{hgg} = 0.1 \times N_{total}$ [S2, unofficial].

2.  **Hierarchical Geometric Guidance (Sampling Region Adjustment):**
    -   For iteration $i$ from 1 to $N_{hgg}$:
        -   Compute region adjustment rate $\gamma(i)$:
            $$ \gamma(i) = \frac{1 - \cos \left( \left( \min \left( \max \left( \frac{i}{N_{hgg}}, \epsilon_{hgg} \right), 1 \right) \right) \pi \right)}{2} $$
        -   Update near and far planes:
            $$ t_n(i) = t_{depth} + (t_n - t_{depth}) \gamma(i) $$
            $$ t_f(i) = t_{depth} + (t_f - t_{depth}) \gamma(i) $$
        -   This gradually extends the sampling region from local (near depth prior) to global (full scene bounds) [S2, unofficial].

3.  **Forward Pass (Rendering):**
    -   For each ray $r$ in the training images:
        -   Sample $N$ points $t_i$ within $[t_n, t_f]$ [S2, unofficial].
        -   Query the Fourier feature volume and MLP to obtain density $\sigma_i$ and color $c_i$ at each sample [S1][S2, unofficial].
        -   Compute transmittance $T_i = \exp \left( -\sum_{j=1}^{i-1} \sigma_j \delta_j \right)$ where $\delta_i = t_{i+1} - t_i$ [S2, unofficial].
        -   Compute rendered color $\hat{C}_{recon}(r)$:
            $$ \hat{C}_{recon}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) c_i $$
        -   Utilize voxel-based density caching for accelerated integration [S1].

4.  **Loss Computation:**
    -   Compute Huber loss between rendered color $\hat{C}_{recon}$ and ground truth color $C_{gt}$ [S1].
    -   Huber loss is chosen for its robustness to outliers compared to standard MSE [S1].

5.  **Backward Pass and Update:**
    -   Compute gradients $\nabla_\theta \mathcal{L}$ via automatic differentiation [S1][S2, unofficial].
    -   Update parameters using Adam optimizer with learning rate decaying from $1 \times 10^{-3}$ to $1 \times 10^{-5}$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def compute_gamma(i, N_hgg, epsilon_hgg):
    ratio = max(i / N_hgg, epsilon_hgg)
    ratio = min(ratio, 1.0)
    return (1.0 - math.cos(ratio * math.pi)) / 2.0

def huber_loss(rendered, ground_truth, delta=1.0):
    diff = rendered - ground_truth
    abs_diff = np.abs(diff)
    quadratic = np.minimum(abs_diff, delta)
    return np.mean(quadratic * (abs_diff - 0.5 * quadratic))

def Adam(params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    state = {id(p): {'m': np.zeros_like(p), 'v': np.zeros_like(p)} for p in params}
    step_count = 0
    def step():
        nonlocal step_count
        step_count += 1
        for p in params:
            if p.grad is None: continue
            g = p.grad
            m, v = state[id(p)]['m'], state[id(p)]['v']
            m[:] = beta1 * m + (1 - beta1) * g
            v[:] = beta2 * v + (1 - beta2) * g**2
            m_hat = m / (1 - beta1**step_count)
            v_hat = v / (1 - beta2**step_count)
            p[:] -= lr * m_hat / (np.sqrt(v_hat) + eps)
    def zero_grad():
        for p in params:
            if p.grad is not None: p.grad[:] = 0
    return type('Optimizer', (), {'step': step, 'zero_grad': zero_grad})

def ExponentialDecayLR(optimizer, target_lr, total_iters):
    initial_lr = optimizer.param_groups[0]['lr']
    def step():
        progress = optimizer.step_count / total_iters
        current_lr = initial_lr * (target_lr / initial_lr) ** progress
        optimizer.param_groups[0]['lr'] = current_lr
    return type('Scheduler', (), {'step': step})

def initialize_fourier_feature_volume():
    return np.random.randn(80, 80, 80, 4)

def initialize_mlp_weights():
    return np.random.randn(1072)

def initialize_near_far_planes(depth_priors):
    t_depth = np.mean(depth_priors)
    t_n = t_depth - 0.1
    t_f = t_depth + 0.1
    return t_n, t_f

def compute_mean_depth(depth_priors):
    return np.mean(depth_priors)

def sample_rays_from_images(images):
    return [ray for ray in images.rays]

def sample_points(ray, t_n, t_f, num_samples=64):
    return np.linspace(t_n, t_f, num_samples)

def query_network(V, theta, samples):
    densities = np.zeros_like(samples)
    colors = np.zeros((len(samples), 3))
    return densities, colors

def volume_render(ray, samples, densities, colors):
    N = len(samples)
    transmittance = 1.0
    rendered = np.zeros(3)
    for i in range(N):
        delta = samples[i+1] - samples[i] if i < N-1 else 0.01
        alpha = 1.0 - np.exp(-densities[i] * delta)
        rendered += transmittance * alpha * colors[i]
        transmittance *= (1.0 - alpha)
    return rendered

def get_ground_truth_color(ray):
    return ray.gt_color

def extract_density_cache(V):
    return V

def run_length_encode(data):
    return data

def cbor_encode(V, theta, rle_cache):
    return b"serialized_data"

def train_neural_volume_rendering(images, depth_priors, N_total, N_hgg, epsilon_hgg=0.2):
    V = initialize_fourier_feature_volume()
    theta = initialize_mlp_weights()
    t_n, t_f = initialize_near_far_planes(depth_priors)
    t_depth = compute_mean_depth(depth_priors)
    
    optimizer = Adam([V, theta], lr=1e-3)
    scheduler = ExponentialDecayLR(optimizer, target_lr=1e-5, total_iters=N_total)
    
    for i in range(1, N_total + 1):
        if i <= N_hgg:
            gamma_i = compute_gamma(i, N_hgg, epsilon_hgg)
            t_n = t_depth + (t_n - t_depth) * gamma_i
            t_f = t_depth + (t_f - t_depth) * gamma_i
            
        total_loss = 0.0
        for ray in sample_rays_from_images(images):
            samples = sample_points(ray, t_n, t_f, num_samples=64)
            densities, colors = query_network(V, theta, samples)
            rendered_color = volume_render(ray, samples, densities, colors)
            gt_color = get_ground_truth_color(ray)
            loss = huber_loss(rendered_color, gt_color)
            total_loss += loss
            
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        scheduler.step()
        
    density_cache = extract_density_cache(V)
    rle_cache = run_length_encode(density_cache)
    model_data = cbor_encode(V, theta, rle_cache)
    return model_data
```

**Parameters:**
-   $N_{hgg}$: Number of iterations for hierarchical geometric guidance. Typical value: 10% of total training iterations [S2, unofficial].
-   $\epsilon_{hgg}$: Minimum adjusting rate for $\gamma(i)$. Typical value: 0.2 [S2, unofficial].
-   $Q$: Volume quantization size. Typical value: 80 [S1].
-   $R$: Number of factorized components. Typical values: 8 for PPNG-1, 2 for PPNG-2 [S1].
-   $L$: Frequency levels. Typical value: 4 [S1].
-   $D$: Feature dimension. Typical value: 4 [S1].
-   Learning Rate: Starts at $1 \times 10^{-3}$, decays to $1 \times 10^{-5}$ [S2, unofficial].

**Edge Cases and Pitfalls:**
-   **Depth Bias:** Direct supervision of sparse depth priors introduces bias $\Delta P$ due to keypoint mismatching ($\Delta d$) and small translations between frames, causing geometric misalignment [S2, unofficial]. HGG avoids this by using depth only for sampling region initialization [S2, unofficial].
-   **Precision:** Half-precision floating points are used for storage, resulting in compact sizes (125KB to 32.7MB depending on variant) [S1].
-   **Decoding Time:** RLE and CBOR decoding takes less than 20 ms combined [S1].

## Subtopics

### Hierarchical Photometric Guidance
Trains a coarse model and a fine model to improve novel view synthesis performance by combining their predicted colors in the loss function [S2, unofficial]. It differs from standard single-model training by explicitly supervising both coarse and fine predictions against ground truth, using stratified samples for the coarse model and inverse transform sampling for the fine model [S2, unofficial]. Choose this when higher fidelity is needed at the cost of increased memory and compute for two models [S2, unofficial]. The loss is defined as:
$$ L_{hpg} = \frac{1}{2} \sum_{r \in R} \left( C_{gt}(r) - \hat{C}_{crecon}(r; t_c) \right)^2 + \left( C_{gt}(r) - \hat{C}_{frecon}(r; t_c \cup t_f) \right)^2 $$
where $R$ is the set of all rays, $t_c$ are coarse stratified samples, and $t_f$ are fine samples produced by inverse transform sampling [S2, unofficial].

## Operating characteristics
-   **Time Complexity:** The forward pass involves ray marching and network queries. With voxel-based density caching and RLE, decoding is efficient (<20 ms) [S1].
-   **Memory Complexity:** The Fourier feature volume and MLP weights are compact. PPNG-1 is 125KB, PPNG-2 is 2.45MB, and PPNG-3 is 32.7MB (half-precision) [S1]. The RLE density cache adds 50KB to 150KB depending on scene complexity [S1].
-   **Performance:** Evaluated on NVIDIA V100 GPUs [S2, unofficial]. Achieves real-time, interactive viewing speeds due to compact representation and efficient encoding [S1].
-   **Strengths:** Robust to outliers via Huber loss [S1]. Avoids depth bias from sparse priors [S2, unofficial]. Highly compact storage [S1].
-   **Limitations:** Requires careful tuning of $N_{hgg}$ and $\epsilon_{hgg}$ [S2, unofficial]. Performance may degrade with very sparse views if depth priors are inaccurate [S2, unofficial].
-   **When to use:** When memory footprint is critical and real-time rendering is required [S1]. When sparse depth priors are available but direct supervision is unreliable [S2, unofficial].

## Background
The method combines techniques from Plenoptic PNG (PPNG) [S1] and Hierarchical Geometric Guidance (HGG) [S2, unofficial]. PPNG introduced the use of Fourier feature volumes with run-length encoded density caching for real-time neural radiance fields [S1]. HGG introduced hierarchical geometric guidance to utilize sparse depth priors for sampling initialization without introducing bias [S2, unofficial]. The approach is used in applications requiring compact, real-time neural radiance fields, such as portable viewing [S1].

## Sources
[S1] Plenoptic PNG: Real-Time Neural Radiance Fields in 150 KB, https://doi.org/10.1109/3dv66043.2025.00051, fetched 2026-10-26
[S2] HG3-NeRF: Hierarchical Geometric, Semantic, and Photometric Guided Neural Radiance Fields for Sparse View Inputs, https://doi.org/10.48550/arXiv.2401.11711, fetched 2026-10-29 (unofficial)

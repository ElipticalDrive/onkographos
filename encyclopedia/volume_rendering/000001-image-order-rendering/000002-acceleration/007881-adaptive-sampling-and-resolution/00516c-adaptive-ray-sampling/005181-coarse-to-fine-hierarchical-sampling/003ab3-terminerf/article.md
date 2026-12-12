# TermiNeRF

Also called: Ray Termination Prediction, TermiNeRF Sampling Distribution Learning

## Overview
TermiNeRF is a method for efficient neural rendering that jointly trains a lightweight sampling network alongside a color (shading) network to predict the distribution of ideal sampling locations along a viewing ray [S1]. By concentrating samples where opacity is high and skipping free space, it significantly reduces the number of color network evaluations required per pixel [S1]. It sets itself apart from sibling methods like [Coarse-to-Fine NeRF](3406-coarse-to-fine-hierarchical-sampling.md) by learning a direct probability distribution for sample placement rather than relying on hierarchical coarse-to-fine refinement or occupancy grids, achieving speedups of up to 14x relative to standard NeRF while maintaining comparable image quality [S1].

## How it works
TermiNeRF splits the traditional NeRF architecture into two components: a **Sampling Network** that predicts sample weights for a discretized ray, and a **Shading Network** (the original color network) that evaluates color and density only at the predicted significant locations [S1, S2].

### Inputs and Outputs
*   **Input:** A camera ray defined by origin $\mathbf{O}$ and direction $\mathbf{d}$.
*   **Output:** A set of $N$ sample positions along the ray and their associated weights $w_i$, which are used to query the Shading Network and aggregate the final pixel color via volumetric rendering [S1].

### Data Structures and Ray Parameterization
To avoid ambiguity in ray parameterization and uneven segment lengths, TermiNeRF uses a specific ray representation [S1]:
1.  **Constant Length Segment:** The ray is represented by a line segment defined by two points $A$ and $B$ such that $|B - A| = \ell$ (typically $\ell = 4.0$) [S1].
2.  **Direction:** The ray direction is given by $\vec{d} = B - A$ [S1].
3.  **Origin Projection:** The midpoint of the segment is constrained to be the closest point on the segment to the scene origin: $\mathbf{O}_{proj} = \frac{A+B}{2}$ [S1].
4.  **Sample Positions:** $N$ sample points are placed within this segment using **centered-logarithmic sampling** [S1]. The points are defined as:
    $$ \{A, A + s_2 \cdot \vec{d}, \dots, A + s_{N-1} \cdot \vec{d}, B\} $$
    where the scalar positions $s_i$ are formed by concatenating two sequences $l$ and $u$:
    $$ l_i = 1 - 2^{\frac{1-i}{N/2-1}}, \quad i \in \{1, \dots, N/2 - 1\} $$
    $$ u_j = 2^{\frac{j-N/2}{N/2-1}}, \quad j \in \{1, \dots, N/2\} $$
    The full sequence is $s = [l_1, \dots, l_{N/2-1}, u_1, \dots, u_{N/2}]$ [S1].

### Network Architecture
*   **Sampling Network:** An MLP with 8 hidden layers, 256 units per layer, and a skip connection to the fifth layer [S1]. It takes the ray parameters (derived from $A$ and $B$) as input and outputs $N$ raw weights [S1].
*   **Shading Network:** The standard NeRF MLP (coarse and fine networks) [S1].

### Training Procedure
The training occurs in three phases to ensure stability [S1]:

1.  **Pre-training:** The Shading Network is trained independently using standard NeRF optimization until convergence [S1].
2.  **Sampling Network Training:** The Sampling Network is trained to predict weights that match the "ground truth" importance weights derived from the pre-trained Shading Network [S1].
    *   **Ground Truth Generation:** The Shading Network is evaluated at $64 + 128 = 196$ equidistant points along the ray to obtain tuples $(z_i, \sigma_i)$ [S1]. The ground truth weight for the $i$-th sample is calculated as:
        $$ w_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) (1 - \exp(-\sigma_i \delta_i)) $$
        where $\delta_i = z_{i+1} - z_i$ [S1].
    *   **Label Smoothing (Blurring):** To reduce noise, the ground truth weights are smoothed using a Gaussian blur with window size $K=9$ and $\sigma=3.0$ [S1].
    *   **Distribution Matching (Max-Resampling):** Since the blur window covers a fixed Euclidean distance $d = \frac{K}{N_{samples}} \cdot \ell$, the number of samples within the window varies with local density [S1]. To ensure correct label placement, **max-resampling** is performed before blurring [S1]. For a new bin $b_j$ delimited by $[\hat{z}_j, \hat{z}_{j+1}]$, the weight is assigned as:
        $$ \hat{w}_j = \max \{ w_i \mid \hat{z}_j \le z_i \le \hat{z}_{j+1} \} \cup \{ w'_j, w'_{j+1} \} $$
        where $w'_j$ is the linear interpolation of weights from the old distribution at $\hat{z}_j$ [S1].
    *   **Normalization:** The resulting weights are normalized: $\hat{w}_i = \frac{w_i}{\sum_{j=0}^{N} w_j}$ [S1].
    *   **Loss:** The Sampling Network is trained using Mean Squared Error (MSE) loss against these normalized, blurred, and resampled weights [S1].
3.  **Joint Fine-Tuning:** Both networks are fine-tuned jointly [S1]. To prevent the Sampling Network from learning to ignore unsampled regions (which would prevent it from learning geometry in those areas), 128 points are sampled from the predicted distribution, and an additional 64 equidistant points are sampled along the entire ray segment [S1]. Updates alternate between the networks [S1].

### Rendering Pipeline
1.  **Ray Discretization:** For each pixel, define the ray segment $[A, B]$ based on the camera parameters and the constant length $\ell$ [S1].
2.  **Sampling Network Evaluation:** Evaluate the Sampling Network once per ray to obtain $N$ predicted weights [S1].
3.  **Sample Selection:** Draw $N$ sample positions stochastically according to the predicted probability distribution [S1].
4.  **Shading Network Evaluation:** Evaluate the Shading Network only at these $N$ selected positions to obtain color and density [S1, S2].
5.  **Volumetric Rendering:** Aggregate the results using standard volumetric rendering equations to produce the final pixel color [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_ray_segment(ray_origin, ray_direction, length):
    """Computes A and B such that |B-A|=length and midpoint is closest point to origin [G]."""
    # Project origin onto line: t = -dot(O, d) / |d|^2
    d_norm_sq = sum(c*c for c in ray_direction)
    t = -sum(o*d for o, d in zip(ray_origin, ray_direction)) / d_norm_sq
    midpoint = [o + t*d for o, d in zip(ray_origin, ray_direction)]
    half_len = length / 2.0
    d_unit = [d / math.sqrt(d_norm_sq) for d in ray_direction]
    A = [m - h*u for m, h, u in zip(midpoint, [half_len, half_len, half_len], d_unit)]
    B = [m + h*u for m, h, u in zip(midpoint, [half_len, half_len, half_len], d_unit)]
    return A, B, [b-a for a, b in zip(A, B)]

def generate_centered_logarithmic_samples(N):
    """Returns scalar positions s for centered-logarithmic sampling [S1]."""
    half = N // 2
    l = [1 - 2**((1 - i) / (half - 1)) for i in range(1, half)]
    u = [2**((j - half) / (half - 1)) for j in range(1, half + 1)]
    return l + u

def compute_nerf_weights(z_vals, sigma_vals):
    """Computes ground truth weights w_i from density values [S1]."""
    N = len(z_vals)
    deltas = [z_vals[i+1] - z_vals[i] for i in range(N-1)]
    weights = []
    for i in range(N):
        transmittance = math.exp(-sum(sigma_vals[j] * deltas[j] for j in range(i)))
        opacity = 1 - math.exp(-sigma_vals[i] * deltas[i] if i < N-1 else 0)
        weights.append(transmittance * opacity)
    return weights

def max_resample_and_blur(old_z, old_w, new_z, K, sigma):
    """Performs max-resampling and Gaussian blurring on ground truth weights [S1]."""
    new_w = []
    for j in range(len(new_z) - 1):
        z_start, z_end = new_z[j], new_z[j+1]
        # Max weight in bin
        candidates = [w for z, w in zip(old_z, old_w) if z_start <= z <= z_end]
        max_w = max(candidates) if candidates else 0.0
        # Linear interpolation at boundaries
        w_interp_start = interpolate_weight(old_z, old_w, z_start)
        w_interp_end = interpolate_weight(old_z, old_w, z_end)
        new_w.append(max(max_w, w_interp_start, w_interp_end))
    
    # Gaussian Blur (kernel size K, sigma)
    kernel = [math.exp(-k**2 / (2 * sigma**2)) for k in range(-(K//2), K//2 + 1)]
    kernel_sum = sum(kernel)
    kernel = [k / kernel_sum for k in kernel]
    
    blurred_w = []
    for i in range(len(new_w)):
        val = 0.0
        for k_idx, k_val in enumerate(kernel):
            idx = i - (K//2) + k_idx
            if 0 <= idx < len(new_w):
                val += new_w[idx] * k_val
        blurred_w.append(val)
    
    # Normalize
    total = sum(blurred_w)
    return [w / total for w in blurred_w]

def interpolate_weight(z_vals, w_vals, z_target):
    """Linear interpolation of weight at z_target [S1]."""
    idx = 0
    while idx < len(z_vals) - 1 and z_vals[idx] < z_target:
        idx += 1
    if idx == 0: return w_vals[0]
    if idx >= len(z_vals): return w_vals[-1]
    z0, z1 = z_vals[idx-1], z_vals[idx]
    w0, w1 = w_vals[idx-1], w_vals[idx]
    if z1 == z0: return w0
    t = (z_target - z0) / (z1 - z0)
    return w0 * (1 - t) + w1 * t

def train_sampling_network(shading_net, sampling_net, dataloader, epochs=100):
    """Phase 2: Train Sampling Network against Ground Truth from Shading Network [S1]."""
    optimizer = torch.optim.Adam(sampling_net.parameters(), lr=5e-4)
    sampling_net.train()
    shading_net.eval()
    
    for epoch in range(epochs):
        for ray_batch in dataloader:
            # 1. Get Ground Truth from Shading Network
            z_gt, sigma_gt = get_neurf_weights(shading_net, ray_batch, num_samples=196)
            w_gt = compute_nerf_weights(z_gt, sigma_gt)
            
            # 2. Prepare Labels for Sampling Network
            s_scalars = generate_centered_logarithmic_samples(32)
            A, B = ray_batch['A'], ray_batch['B']
            d = [b-a for a, b in zip(A, B)]
            z_new = [A[i] + s*d[i] for i in range(3) for s in s_scalars] # Simplified for 3D
            z_new = [A[i] for i in range(3)] + z_new + [B[i] for i in range(3)]
            
            w_labels = max_resample_and_blur(z_gt, w_gt, z_new, 9, 3.0)
            
            # 3. Forward Sampling Network
            ray_params = [A[i] + B[i] for i in range(3)] # Midpoint + direction proxy
            pred_w = sampling_net(ray_params)
            pred_w = [w / sum(pred_w) for w in pred_w]
            
            # 4. Loss
            loss = sum((p - l)**2 for p, l in zip(pred_w, w_labels))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

def render_ray(shading_net, sampling_net, ray):
    """Phase 3: Render using trained networks [S1]."""
    A, B, d = compute_ray_segment(ray.origin, ray.direction, 4.0)
    
    # 1. Sample Network Evaluation
    ray_params = [A[i] + B[i] for i in range(3)]
    raw_weights = sampling_net(ray_params)
    weights = [w / sum(raw_weights) for w in raw_weights]
    
    # 2. Stochastic Sampling
    indices = torch.multinomial(torch.tensor(weights), 32, replacement=True)
    s_scalars = generate_centered_logarithmic_samples(32)
    sample_positions = []
    for idx in indices:
        s = s_scalars[idx]
        sample_positions.append([A[i] + s*d[i] for i in range(3)])
    
    # 3. Shading Network Evaluation
    colors, sigmas = shading_net(sample_positions, ray.direction)
    
    # 4. Volumetric Rendering (Alpha Compositing)
    deltas = [math.sqrt(sum((sample_positions[i+1][k] - sample_positions[i][k])**2 for k in range(3))) for i in range(len(sample_positions)-1)]
    T = 1.0
    final_color = [0.0, 0.0, 0.0]
    for i in range(len(colors)):
        alpha = 1 - math.exp(-sigmas[i] * deltas[i])
        final_color = [c + T * alpha * col for c, col in zip(final_color, colors[i])]
        T *= (1 - alpha)
    return final_color
```

## Subtopics

### Robust Sampling Strategy
A variant strategy for the learned sampler that produces stable neural rendering using significantly fewer depth samples [S3]. It enables rendering with as few as 20 samples per ray while maintaining image quality comparable to baselines that rely on post-processing super-resolution [S3].

## Operating characteristics
*   **Speed:** TermiNeRF achieves a 14x speedup relative to standard NeRF [S1]. In comparisons, it offers a 7.32x speedup over NeRF (8+16 samples) while maintaining similar PSNR/LPIPS [S1]. It is slower than KiloNeRF (600x) and PlenOctrees (3000x) but faster than DeRF (3x) and AutoInt (10x) [S1].
*   **Rendering Time:** Rendering time is reduced to $\le 1$ second per image [S1].
*   **Training Time:** Fine-tuning a scene can be completed in approximately 3 minutes on a GTX 1080 [S1].
*   **Memory:** The method requires storing the Sampling Network and Shading Network. The Sampling Network is lightweight (8 layers, 256 units) [S1].
*   **Strengths:** End-to-end trainable (after pre-training), no depth map required, handles geometrically ambiguous regions well by using the whole range of samples [S1, S2].
*   **Limitations:** Requires a pre-trained NeRF to initialize the color network for best results [S2]. Joint training requires careful handling to avoid arbitrary signals for the sampling network [S1].

## Background
TermiNeRF was introduced by Martin Piala and Ronald Clark from Imperial College London in 2021 [S1]. It addresses the slow rendering times of neural radiance fields (NeRF) by learning a direct mapping from camera rays to locations along the ray that are most likely to influence the pixel's final appearance [S1]. The method builds on the principles of adaptive ray sampling, specifically focusing on predicting ray termination weights to skip free space [S1].

## Sources
[S1] TermiNeRF: Ray Termination Prediction for Efficient Neural Rendering, https://doi.org/10.1109/3dv53792.2021.00118, fetched 2026-10-26
[S2] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S3] What You See is What You GAN: Rendering Every Pixel for High-Fidelity Geometry in 3D GANs, https://doi.org/10.1109/cvpr52733.2024.02148, fetched 2026-10-26

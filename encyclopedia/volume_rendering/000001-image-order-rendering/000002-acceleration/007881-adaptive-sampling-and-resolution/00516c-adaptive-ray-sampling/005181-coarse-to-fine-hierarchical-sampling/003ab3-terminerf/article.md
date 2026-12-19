# TermiNeRF

Also called: Ray Termination Prediction, TermiNeRF Sampling Distribution Learning

## Overview
TermiNeRF is a method for efficient neural rendering that jointly trains a sampling network and a color network to predict ray termination weights, allowing the color network to be evaluated fewer times by concentrating samples where opacity is high [S1]. It sets itself apart from its siblings by conditioning the sampling network on the density of a pretrained NeRF to localize surfaces without requiring explicit depth maps, thereby improving quality in geometrically ambiguous regions [S2]. Unlike [Coarse-to-Fine NeRF](3406-coarse-to-fine-nerf.md) which uses hierarchical coarse-to-fine sampling, TermiNeRF learns a direct mapping from camera rays to a distribution of ideal sampling locations [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A viewing ray defined by origin $O$ and direction $d$ [S1].
*   **Output:** A set of sample positions along the ray and their associated weights, used to query the color network and aggregate final pixel color via volumetric rendering [S1].

**Data Structures:**
*   **Ray Representation:** Rays are discretized into bins defined by boundary points [S1]. To ensure a bijection between rays and representations and avoid uneven segment lengths, a constant length segment $\ell$ is enforced [S1].
    *   Segment defined by points $A$ and $B$ such that $|B - A| = \ell$ [S1].
    *   Ray direction $d = B - A$ [S1].
    *   Midpoint of the segment is the closest point to the scene origin: $O_{proj} = \frac{A+B}{2}$ [S1].
    *   Typical value for $\ell$: 4.0 [S1].
*   **Sampling Network:** An MLP with 8 hidden layers, 256 units per layer, and a skip connection to the fifth layer [S1].
*   **Color Network:** The pretrained NeRF network (coarse and fine) [S1].

**Algorithm Steps:**

1.  **Ray Parameterization:**
    Define the ray segment boundaries $A$ and $B$ with length $\ell$ [S1]. Generate $N$ sample points within this segment using centered-logarithmic sampling to concentrate points in the middle [S1]. The sample positions $s_i$ are formed by concatenating $l$ and $u$:
    $$ l_i = 1 - 2^{\frac{1-i}{N/2-1}} \quad \text{for } i \in \{1, ..., N/2 - 1\} $$
    $$ u_j = 2^{\frac{j-N/2}{N/2-1}} \quad \text{for } j \in \{1, ..., N/2\} $$
    The points are placed at:
    $$ \{A, A + s_2 \cdot d, \dots, A + s_{N-1} \cdot d, B\} $$
    where $d = B - A$ [S1].

2.  **Ground Truth Weight Generation (Supervision):**
    Evaluate the fine NeRF network for each ray 64+128 times to obtain 196 tuples of $(z_i, w_i)$, where $z_i$ is the distance from the ray origin and $w_i$ is the weight [S1]. The ground truth weight for the $i$-th sample is calculated as:
    $$ w_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) (1 - \exp(-\sigma_i \delta_i)) $$
    where $\delta_i = z_{i+1} - z_i$ is the distance between neighboring samples [S1].

3.  **Weight Preprocessing (Blurring and Distribution Matching):**
    *   **Max-Resampling:** To handle varying local densities, perform distribution matching before blurring [S1]. For a new bin $b_j$ delimited by $[\hat{z}_j, \hat{z}_{j+1}]$, assign weight $\hat{w}_j$:
        $$ \hat{w}_j = \max \{ w_i | \hat{z}_j \le z_i \le \hat{z}_{j+1} \} \cup \{ w'_j, w'_{j+1} \} $$
        where $w'_j$ is the linear interpolation of weights from the old distribution for $\hat{z}_j$ [S1].
    *   **Gaussian Blur:** Smooth the resampled weights using a Gaussian blur window of size $K=9$ and $\sigma=3.0$ [S1]. The Euclidean distance covered by the window is $d = \frac{K}{N_{samples}} * \ell$ [S1].
    *   **Normalization:** Normalize the weights so they sum to 1:
        $$ \hat{w}_i = \frac{w_i}{\sum_{j=0}^{N} w_j} $$
        [S1].

4.  **Sampling Network Training:**
    *   **Pre-training:** Pre-train the color network first [S1]. Then train the sampling network using MSE loss against the normalized, blurred, and distribution-matched weights [S1].
    *   **Joint Fine-tuning:** Alternate updates of the color and sampling networks [S1]. Sample 128 points from the predicted distribution and add 64 equidistantly sampled points along the whole ray between near and far $z$-values to ensure density values are acquired for unsampled regions [S1].
    *   **Optimization:** Use Adam optimizer with initial learning rate $5 \cdot 10^{-4}$ for the sampling network and $5 \cdot 10^{-5}$ for the color network [S1].

5.  **Rendering:**
    *   Evaluate the sampling network once per ray to predict the distribution of ideal sampling locations [S1].
    *   Draw ray points stochastically according to the predicted distribution [S1].
    *   Evaluate the color network at these points [S1].
    *   Aggregate the final color via volumetric rendering [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
import torch.nn as nn
import torch.optim as optim

class SamplingNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # 8 hidden layers, 256 units, skip connection to 5th layer
        self.layers = nn.ModuleList([nn.Linear(2, 256) for _ in range(8)])
        self.skip_layer_idx = 4 # 0-indexed, so 5th layer
        
    def forward(self, x):
        # x shape: (N, 2) representing coordinates along ray segment
        h = x
        for i, layer in enumerate(self.layers):
            h = torch.relu(layer(h))
            if i == self.skip_layer_idx:
                h = h + x # Skip connection
        return h

def get_ray_segment_bounds(ray_origin, ray_direction, length=4.0):
    """Compute segment bounds A and B given ray origin, direction, and constant length."""
    # Project origin onto ray line to find midpoint
    ray_dir_norm = ray_direction / ray_direction.norm()
    t = -torch.dot(ray_origin, ray_dir_norm)
    midpoint = ray_origin + t * ray_dir_norm
    # A and B are length/2 away from midpoint along ray direction
    A = midpoint - 0.5 * length * ray_dir_norm
    B = midpoint + 0.5 * length * ray_dir_norm
    return A, B

def generate_centered_logarithmic_samples(N, A, B):
    """Generate N sample points between A and B using centered-logarithmic sampling."""
    d = B - A
    n_half = N // 2
    coeffs = []
    # l_i for i in 1..N/2-1
    for i in range(1, n_half):
        val = 1 - 2**((1 - i) / (n_half - 1))
        coeffs.append(val)
    # u_j for j in 1..N/2
    for j in range(1, n_half + 1):
        val = 2**((j - n_half) / (n_half - 1))
        coeffs.append(val)
    # Ensure exactly N points by including boundaries if needed
    if len(coeffs) < N:
        coeffs = [0.0] + coeffs + [1.0]
    coeffs = torch.tensor(coeffs[:N])
    return A + coeffs.unsqueeze(1) * d

def compute_ground_truth_weights(z_values, sigma_values):
    """Compute ground truth weights w_i for volumetric rendering."""
    M = len(z_values)
    deltas = z_values[1:] - z_values[:-1]
    # Pad last delta to match M
    deltas = torch.cat([deltas, torch.tensor([1e-6])])
    
    # Transmittance T_i = exp(-sum_{j=1}^{i-1} sigma_j * delta_j)
    transmittances = torch.ones(M)
    current_T = 1.0
    for i in range(1, M):
        current_T = current_T * torch.exp(-sigma_values[i-1] * deltas[i-1])
        transmittances[i] = current_T
        
    # Alpha_i = 1 - exp(-sigma_i * delta_i)
    alphas = 1.0 - torch.exp(-sigma_values * deltas)
    
    return transmittances * alphas

def max_resampling(old_z, old_w, new_z):
    """Perform max-resampling to map old weights to new bins."""
    M = len(new_z)
    new_w = torch.zeros(M - 1)
    
    for j in range(M - 1):
        z_min, z_max = new_z[j], new_z[j+1]
        mask = (old_z >= z_min) & (old_z <= z_max)
        candidates = old_w[mask]
        
        def interp(z_val, z_arr, w_arr):
            idx = torch.searchsorted(z_arr, z_val)
            if idx == 0: return w_arr[0]
            if idx >= len(z_arr): return w_arr[-1]
            z0, z1 = z_arr[idx-1], z_arr[idx]
            w0, w1 = w_arr[idx-1], w_arr[idx]
            if z1 == z0: return w0
            t = (z_val - z0) / (z1 - z0)
            return w0 * (1 - t) + w1 * t
            
        w_prime_j = interp(z_min, old_z, old_w)
        w_prime_jp1 = interp(z_max, old_z, old_w)
        
        if len(candidates) > 0:
            max_val = torch.max(torch.cat([candidates, torch.tensor([w_prime_j, w_prime_jp1])]))
        else:
            max_val = max(w_prime_j, w_prime_jp1)
        new_w[j] = max_val
        
    return new_w

def gaussian_blur_1d(weights, kernel_size=9, sigma=3.0):
    """Apply 1D Gaussian blur to weights."""
    kernel = torch.exp(-torch.arange(kernel_size).float()**2 / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    # Pad and convolve
    padded = torch.nn.functional.pad(weights, (kernel_size//2, kernel_size//2), mode='reflect')
    blurred = torch.nn.functional.conv1d(padded.unsqueeze(0).unsqueeze(0), kernel.unsqueeze(0).unsqueeze(0)).squeeze()
    return blurred

def train_step(color_network, sampling_network, ray_origins, ray_directions, num_samples=128):
    """One step of joint training."""
    # 1. Generate Ground Truth via standard NeRF raymarching
    # Evaluate fine NeRF for 64+128 samples
    z_gt, sigma_gt = color_network.raymarch(ray_origins, ray_directions, num_samples=192)
    w_gt = compute_ground_truth_weights(z_gt, sigma_gt)
    
    # 2. Preprocess Weights
    # Define new bins using centered-logarithmic sampling
    A, B = get_ray_segment_bounds(ray_origins, ray_directions)
    new_z = generate_centered_logarithmic_samples(num_samples, A, B)
    
    # Max-resampling
    w_resampled = max_resampling(z_gt, w_gt, new_z)
    
    # Blur
    w_blurred = gaussian_blur_1d(w_resampled, kernel_size=9, sigma=3.0)
    
    # Normalize
    w_normalized = w_blurred / w_blurred.sum()
    
    # 3. Train Sampling Network
    # Input to sampling network: ray parameters (coordinates along segment)
    ray_params = generate_centered_logarithmic_samples(num_samples, A, B)
    pred_weights = sampling_network(ray_params)
    
    loss = nn.MSELoss()(pred_weights, w_normalized)
    loss.backward()
    
    # 4. Joint Fine-tuning
    # Sample 128 points from predicted distribution
    # Add 64 equidistant points
    # Evaluate color network
    # Update both networks
    optimizer = optim.Adam(list(color_network.parameters()) + list(sampling_network.parameters()), lr=5e-4)
    optimizer.step()
```

## Subtopics

### Robust Sampling Strategy
A robust sampling strategy for the learned sampler that produces stable neural rendering using significantly fewer depth samples [S3]. It enables rendering with 20 samples per ray while maintaining image quality on par with baselines relying on post-processing super resolution [S3].

## Operating characteristics
*   **Time Complexity:** Rendering time is reduced to $\le 1$ second per image, compared to $\sim 30$ seconds for standard NeRF on an 800x800 image [S1].
*   **Speedup:** TermiNeRF achieves a 14x speedup relative to standard NeRF [S1]. It achieves similar or higher PSNR/LPIPS than NeRF with significantly fewer forward passes (e.g., 7.32x speedup for TermiNeRF 32 vs NeRF 8+16) [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** On a GTX1080, a scene can be fine-tuned up to the penultimate step in only three minutes [S1].
*   **Strengths:** Efficiently predicts important samples, reducing color network evaluations. Can be trained end-to-end but benefits from pre-training [S2]. Improves quality in geometrically ambiguous regions by using the whole range of samples without depth maps [S2].
*   **Limitations:** Requires a pre-trained NeRF to initialize the color network to achieve the best results [S2]. Uneven segment lengths in sphere intersection representations create computational pressure, necessitating constant length segments [S1].

## Background
TermiNeRF was proposed by Martin Piala and Ronald Clark from Imperial College London [S1]. The method was published in 2021 [S1]. It addresses the slow rendering times of neural fields by learning a direct mapping from camera rays to locations along the ray that are most likely to influence the pixel's final appearance [S1].

## Sources
[S1] TermiNeRF: Ray Termination Prediction for Efficient Neural Rendering, https://doi.org/10.1109/3dv53792.2021.00118, fetched 2026-10-26
[S2] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S3] What You See is What You GAN: Rendering Every Pixel for High-Fidelity Geometry in 3D GANs, https://doi.org/10.1109/cvpr52733.2024.02148, fetched 2026-10-26

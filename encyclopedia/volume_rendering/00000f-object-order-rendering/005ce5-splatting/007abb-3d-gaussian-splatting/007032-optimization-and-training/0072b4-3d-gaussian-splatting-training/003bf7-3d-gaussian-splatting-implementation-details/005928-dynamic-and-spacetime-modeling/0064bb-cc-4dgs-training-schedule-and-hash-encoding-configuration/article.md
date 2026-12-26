# CC-4DGS Training Schedule and Hash Encoding Configuration

Also called: CC-4DGS implementation details, Canonical Deformation Field (CDF) with Compression (CCA) setup

## Overview
CC-4DGS is a training and encoding configuration for dynamic Gaussian splatting that replaces learnable XOR-based hash tables with modulation-based universal hash functions, dense hash encoding, and lightweight neural decoders, combined with a three-stage optimization schedule and dynamic-score gating [S1]. It distinguishes itself from sibling methods like Swift4D by eliminating large XOR-based hash tables to reduce storage, instead mapping hash-encoded integers to continuous features via neural decoders [S1]. This approach achieves a superior trade-off among storage efficiency, reconstruction quality, and rendering speed compared to grid-based hash table approaches [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Multi-view video sequences (e.g., N3DV or Technicolor datasets), an initial COLMAP point cloud prior, and hyperparameters for hash encoding and the optimization schedule [S1].
*   **Outputs:** Optimized Gaussian parameters (position, rotation, scale, opacity, color) in canonical space, deformation field parameters, per-Gaussian dynamic scores, and neural decoder weights [S1].

**Data Structures:**
*   **Multi-resolution Grids:** A set of 4 or 5 hash grids [S1].
*   **Hash Function Parameters:**
    *   `m`: Bucket size (integer). Must be sufficiently large to limit collisions [S1].
    *   `P`: Prime number (integer). Used alongside `m` to limit hash collisions [S1].
*   **Neural Decoders:** Lightweight neural networks, one per grid level, mapping hash-encoded integers to continuous features [S1].
*   **Dynamic Score:** A learned scalar `d` per Gaussian [S1].
*   **Threshold:** Scalar `ζ` for dynamic-score gating [S1].

**Numbered Steps:**
1.  **Stage 1 (Coarse initialization):** Run 5K iterations to establish the initial canonical point cloud and base Gaussian parameters [S1].
2.  **Stage 2 (Dynamic score fitting):** Run 3K iterations to fit the per-Gaussian dynamic score `d` [S1].
3.  **Stage 3 (Main optimization):** Run 20K iterations to jointly optimize the deformation field and the Gaussian set (28K total iterations per N3DV scene) [S1].
4.  **Dynamic-Score Gating:** During rendering and optimization, deformation is applied only to Gaussians whose learned dynamic score `d` exceeds the threshold `ζ` [S1]. This avoids unnecessary computation in static regions [S1].

**Formulas:**
*   **Hash Encoding:** Modulation-based universal hash functions map 3D positions to grid indices using parameters $m$ (bucket size) and $P$ (prime) to limit collisions, followed by dense encoding [S1].
*   **Dynamic-Score Gating:** Deformation is applied only when the learned per-Gaussian dynamic score $d$ exceeds a threshold $\zeta$ [S1].

**Parameters with Typical Values:**
*   `m` (Bucket size): Not given in the sources, but must be sufficiently large [S1].
*   `P` (Prime): Not given in the sources, but used alongside `m` [S1].
*   `ζ` (Threshold): Not given in the sources, but used for dynamic-score gating [S1].
*   Number of multi-resolution grids: 4 or 5 [S1].
*   Stage 1 iterations: 5K [S1].
*   Stage 2 iterations: 3K [S1].
*   Stage 3 iterations: 20K [S1].
*   Total iterations per N3DV scene: 28K [S1].

**Edge Cases and Pitfalls:**
*   **Hash Collisions:** Smaller `m` values noticeably degrade PSNR [S1].
*   **GPU Memory:** The number of multi-resolution grids is restricted to 4 or 5 due to GPU memory constraints [S1].
*   **Static Regions:** Without dynamic-score gating, unnecessary computation occurs in static regions [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

class LightweightNeuralDecoder:
    """Lightweight neural decoder mapping hash indices to continuous features [S1]."""
    def __init__(self, input_dim=1, output_dim=64):
        self.weights = [[random.random() for _ in range(input_dim)] for _ in range(output_dim)]
    def forward(self, x):
        return [sum(w * x for w in row) for row in self.weights]

def hash_encode(position, grids):
    """Encode a 3D position using dense hash encoding and neural decoders [S1]."""
    features = []
    for grid in grids:
        x, y, z = position
        w = grid['mod_weights']
        # Modulation-based universal hash function using bucket size m and prime P [S1]
        hash_index = ((w[0]*x + w[1]*y + w[2]*z) % grid['prime']) % grid['bucket_size']
        feature = grid['decoder'].forward(hash_index)
        features.append(feature)
    return [val for sublist in features for val in sublist]

def dynamic_score_gate(gaussian, threshold_zeta):
    """Determine if deformation should be applied based on dynamic score [S1]."""
    return gaussian['dynamic_score'] > threshold_zeta

def compute_loss(rendered, ground_truth):
    """Compute L1 reconstruction loss."""
    return sum(abs(r - g) for r, g in zip(rendered, ground_truth))

def gradient_descent_step(parameters, gradients, learning_rate):
    """Standard gradient descent update step [G]."""
    for p, g in zip(parameters, gradients):
        p -= learning_rate * g

def compute_gradients(loss, parameters):
    """Compute gradients of loss with respect to parameters via backpropagation [G]."""
    # Standard automatic differentiation step [G]
    return [0.0] * len(parameters)

def rasterize(gaussians, width, height, channels):
    """Standard differentiable 2D Gaussian rasterization accumulates splats to screen space [G]."""
    # Projects 3D Gaussians to 2D, computes covariance, and accumulates color/opacity to image buffer [G]
    return [0.0] * (width * height * channels)

def train_cc_4dgs(dataset, initial_point_cloud, num_iterations_stage1=5000,
                  num_iterations_stage2=3000, num_iterations_stage3=20000,
                  threshold_zeta=0.5, bucket_size_m=1000000, prime_P=1000000007):
    """Main training loop for CC-4DGS [S1]."""
    grids = []
    for i in range(4):
        decoder = LightweightNeuralDecoder()
        grids.append({
            'level': i, 'decoder': decoder,
            'bucket_size': bucket_size_m, 'prime': prime_P,
            'mod_weights': [random.random(), random.random(), random.random()]
        })

    gaussians = [{'position': p, 'rotation': r, 'scale': s, 'opacity': o, 'color': c, 'dynamic_score': 0.0}
                 for p, r, s, o, c in initial_point_cloud]

    deformation_field = LightweightNeuralDecoder(input_dim=64, output_dim=3)
    all_params = gaussians + [deformation_field] + grids
    learning_rate = 1e-3

    # Stage 1: Coarse Initialization (5K iterations) [S1]
    for i in range(num_iterations_stage1):
        rendered_image = render(gaussians, grids, deformation_field, time=0.0, threshold_zeta=threshold_zeta)
        loss = compute_loss(rendered_image, dataset[i % len(dataset)])
        gradients = compute_gradients(loss, all_params)
        gradient_descent_step(all_params, gradients, learning_rate)

    # Stage 2: Dynamic Score Fitting (3K iterations) [S1]
    for i in range(num_iterations_stage2):
        rendered_image = render(gaussians, grids, deformation_field, time=0.0, threshold_zeta=threshold_zeta)
        loss = compute_loss(rendered_image, dataset[i % len(dataset)])
        gradients = compute_gradients(loss, all_params)
        gradient_descent_step(all_params, gradients, learning_rate)

    # Stage 3: Main Optimization (20K iterations) [S1]
    for i in range(num_iterations_stage3):
        rendered_image = render(gaussians, grids, deformation_field, time=dataset[i % len(dataset)]['time'], threshold_zeta=threshold_zeta)
        loss = compute_loss(rendered_image, dataset[i % len(dataset)]['image'])
        gradients = compute_gradients(loss, all_params)
        gradient_descent_step(all_params, gradients, learning_rate)

    return gaussians, deformation_field, grids

def render(gaussians, grids, deformation_field, time, threshold_zeta):
    """Render image using differentiable Gaussian rasterization [G]."""
    for g in gaussians:
        if dynamic_score_gate(g, threshold_zeta):
            features = hash_encode(g['position'], grids)
            offset = deformation_field.forward(features)
            g['position'] = [g['position'][j] + offset[j] for j in range(3)]
    image = rasterize(gaussians, width=1352, height=1014, channels=3)
    return image
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Storage cost is significantly reduced compared to Swift4D [S1]. The CDF component alone reduces model size to a few tens of megabytes [S1]. When combined with CCA, the total storage further decreases to approximately 30 MB [S1].
*   **Measured Performance:**
    *   **N3DV Dataset:** PSNR in the low 32 dB range, SSIM approximately 0.94 [S1].
    *   **Technicolor Dataset (CDF):** PSNR 33.29 dB, SSIM 0.912, rendering speed 64.7 FPS [S1].
    *   **Technicolor Dataset (CDF+CCA):** PSNR 33.30 dB, SSIM 0.912, rendering speed 64.6 FPS, storage ~32 MB [S1].
    *   **Hardware:** Single NVIDIA RTX 4090 GPU [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:** Superior trade-off among storage efficiency, reconstruction quality, and rendering speed [S1]. Eliminates large XOR-based hash tables to reduce storage [S1].
*   **Limitations:** Requires careful tuning of `m` to avoid hash collisions [S1]. Limited by GPU memory constraints on the number of multi-resolution grids [S1].
*   **When to Use:** When storage efficiency is a priority and computational efficiency in static regions is needed, as the dynamic-score gating avoids unnecessary deformation computation [S1].

## Background
CC-4DGS was introduced in the paper "CC-4DGS: Computational Deformation and Point-Cloud Compression for Storage-Efficient Dynamic Gaussian Splatting" [S1]. It builds on prior work such as 4DGS [S1] and Swift4D [S1]. The method is evaluated on the N3DV dataset [S1] and the Technicolor Light Field dataset [S1].

## Sources
[S1] CC-4DGS: Computational Deformation and Point-Cloud Compression for Storage-Efficient Dynamic Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3721136, fetched 2026-10-27

# AligNeRF


## Overview
AligNeRF is a training strategy and architectural modification for Neural Radiance Fields (NeRF) designed to address misalignment artifacts caused by moving objects or camera calibration errors, while improving high-frequency detail recovery in high-resolution settings [S1, S2]. It distinguishes itself from standard NeRF variants by combining a convolution-augmented architecture with a staged, alignment-aware fine-tuning procedure that uses patch-based sampling and optimal subpatch matching [S1, S2]. Unlike methods that rely solely on positional encoding or larger MLPs, AligNeRF explicitly models local neighborhood information and alignment uncertainty during the optimization loop [S1, S2].

## How it works
AligNeRF builds on [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) by modifying the baseline mip-NeRF 360 architecture and training procedure [S1].

### Inputs and Outputs
**Inputs:**
- A set of calibrated images with known camera poses [G].
- Near and far plane distances for ray sampling [G].
- Ground truth images for supervision [S1].

**Outputs:**
- A trained neural radiance field model [S1].
- Rendered images with improved high-frequency details and reduced misalignment artifacts [S1].

### Data Structures
The method modifies the standard NeRF output structure.
1.  **Feature Space Output:** The final layer of the coordinate-to-value MLP outputs $N$ channels (feature space) instead of 3 (RGB) [S1].
2.  **Patch Data:**
    -   Rendered patch $R$: Size $32 \times 32$ pixels [S1].
    -   Ground truth patch $G$: Size $48 \times 48$ pixels [S1].
    -   Subpatches $G_i$: All possible $32 \times 32$ subpatches extracted from $G$ [S1].

### Numbered Steps

**Stage 1: Pre-training (Normal)**
1.  **Architecture Setup:** Initialize the MLP with positional encoding. Change the output channels of the final MLP layer from 3 to $N$ [S1].
2.  **Ray Sampling:** Use standard random ray sampling (or mip-NeRF frustum sampling) to sample points along rays [S1].
3.  **Volumetric Rendering in Feature Space:** Compute the accumulated feature vector $F$ along the ray using numerical integration in the $N$-dimensional feature space, rather than RGB space [S1]:
    $$ F = \sum_{k=1}^{K} T_k (1 - e^{-\sigma_k \delta_k}) f_\Theta(x_k, d_k) $$
    where $T_k$ is the accumulated transmittance, $\sigma_k$ is volume density, $\delta_k$ is the distance between samples, and $f_\Theta$ is the MLP outputting $N$-dimensional features [S1].
4.  **Initial RGB Conversion:** Convert $F$ to RGB using a simple feed-forward perceptron layer [S1].
5.  **Loss Optimization:** Optimize the model using standard photometric loss (MSE) between rendered RGB and ground truth RGB [S1].

**Stage 2: Alignment-Aware Fine-Tuning**
1.  **Patch-Based Sampling:** Switch from random ray sampling to patch-based sampling. Gather a local image region (patch) during each iteration [S1].
2.  **Convolution-Augmented Rendering:**
    -   After volumetric rendering in feature space, apply a 3-layer convolutional network to the rendered feature map [S1].
    -   The CNN uses ReLU activations and $3 \times 3$ kernels [S1].
    -   Use "reflectance" padding for CNN inputs to prevent checkerboard artifacts [S1].
    -   Remove padding values in the outputs [S1].
    -   The CNN output is an enhanced feature representation that incorporates neighborhood information [S1].
3.  **RGB Conversion:** Pass the CNN-enhanced features through a feed-forward perceptron layer to convert from feature space to RGB space [S1].
4.  **Alignment-Aware Loss Calculation:**
    -   Render a patch $R$ of size $32 \times 32$ [S1].
    -   Sample a larger ground truth patch $G$ of size $48 \times 48$ [S1].
    -   Search over every possible subpatch $G_i$ of $G$ to find the best match with $R$ [S1].
    -   Compute the loss $L_{PM}$ as:
        $$ L_{PM}(G, R) = \min_{i=1,\dots,N} \left( \| G_i - R \|_2 + \lambda \sqrt{\Delta x^2 + \Delta y^2} \right) $$
        where:
        -   $\| G_i - R \|_2$ is the Euclidean distance between the subpatch and rendered patch [S1].
        -   $\Delta x$ and $\Delta y$ are the horizontal and vertical offsets between the center of $G_i$ and $R$ [S1].
        -   $\lambda$ is a regularization parameter, empirically set to $0.01$ [S1].
    -   This loss penalizes blurry renderings that match multiple subpatches equally well by favoring the subpatch with the smallest spatial offset [S1].
5.  **Optimization:** Optimize the model parameters using $L_{PM}$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Hyperparameters
N = 64  # Feature space channels, N > 3 [S1]
K = 48  # Number of samples per ray [G]
pretrain_epochs = 100000  # [G]
finetune_epochs = 50000   # [G]
lr = 1e-4                 # [G]

class Optimizer:
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr
    def zero_grad(self):
        for p in self.params:
            p.grad = 0.0
    def step(self):
        for p in self.params:
            if p.grad is not None:
                p -= self.lr * p.grad

def mlp_forward(points, directions, weights, biases, N):
    # Concatenate positional encodings of 3D points and 2D viewing directions
    # Apply linear transformations with ReLU activations
    # Return N-dimensional feature vectors
    return features

def compute_sigma_alpha(features, deltas):
    sigma = features[:, 0]
    alpha = 1.0 - math.exp(-sigma * deltas)
    return sigma, alpha

def render_feature_space(rays, model, near, far, K):
    features_list = []
    for origin, direction in rays:
        points = [origin + direction * t for t in linspace(near, far, K)]
        deltas = [points[i+1] - points[i] for i in range(K-1)] + [0]
        raw_features = mlp_forward(points, direction, model.weights, model.biases, N)
        sigma, alpha = compute_sigma_alpha(raw_features, deltas)
        T = 1.0
        accumulated = [0.0] * N
        for k in range(K):
            weight = alpha[k] * T
            for c in range(N):
                accumulated[c] += weight * raw_features[k][c]
            T *= (1.0 - alpha[k])
        features_list.append(accumulated)
    return features_list

def reflect_pad(data, padding):
    # Mirror values at boundaries
    return padded_data

def conv2d(data, kernel_size, channels):
    # Standard 2D convolution with given kernel size and channel count
    return convolved_data

def relu(data):
    return [max(0, x) for x in data]

def remove_padding(data, padding):
    # Crop inner region
    return cropped_data

def apply_cnn(feature_map):
    out = reflect_pad(feature_map, 1)
    for _ in range(3):
        out = conv2d(out, kernel_size=3, channels=N)
        out = relu(out)
    out = remove_padding(out, 1)
    return out

def perceptron_forward(features):
    # Linear projection from N features to 3 RGB channels
    return linear(features, weight=perceptron_W, bias=perceptron_b)

def alignment_loss(R, G):
    best_loss = float('inf')
    for i in range(17):
        for j in range(17):
            Gi = crop(G, i, j, 32, 32)
            D = l2_norm(Gi, R)
            dx = (i + 16) - 16
            dy = (j + 16) - 16
            D_coord = math.sqrt(dx**2 + dy**2)
            loss = D + 0.01 * D_coord
            if loss < best_loss:
                best_loss = loss
    return best_loss

def train_alignerf(images, poses, near, far):
    # Stage 1: Pre-training
    model = MLP(output_channels=N)
    optimizer = Optimizer(model.parameters(), lr)
    for epoch in range(pretrain_epochs):
        rays = get_random_rays(images, poses, near, far)
        features = render_feature_space(rays, model, near, far, K)
        rgb = perceptron_forward(features)
        gt_rgb = get_gt_rgb(rays)
        loss = mse(rgb, gt_rgb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Stage 2: Alignment-Aware Fine-Tuning
    cnn = CNN3x3()
    for epoch in range(finetune_epochs):
        patch_rays = get_patch_rays(images, poses, near, far, patch_size=32)
        feature_map = render_feature_map_grid(patch_rays, model, near, far, K)
        enhanced_map = apply_cnn(feature_map)
        rgb_patch = perceptron_forward(enhanced_map)
        R = rgb_patch
        G = get_gt_patch(patch_rays.center, size=48)
        loss = alignment_loss(R, G)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Parameters
-   **Patch Size (Rendered):** $32 \times 32$ pixels [S1].
-   **Patch Size (Ground Truth):** $48 \times 48$ pixels [S1].
-   **Regularization Weight ($\lambda$):** $0.01$ [S1].
-   **CNN Kernels:** $3 \times 3$ [S1].
-   **CNN Layers:** 3 layers with ReLU activations [S1].
-   **Output Channels (Feature Space):** $N$ (value not given, $N > 3$) [S1].

### Edge Cases and Pitfalls
-   **Checkerboard Artifacts:** Mitigated by using "reflectance" padding in the CNN and removing padding values in the output [S1].
-   **Multiview Inconsistency:** The shallow CNN does not perform upsampling, which helps avoid multiview inconsistency [S1].
-   **Blurry Renderings:** The alignment-aware loss includes a coordinate penalty to prevent the model from rendering blurry patches that match multiple subpatches equally well [S1].

## Operating characteristics
-   **Time Complexity:** Not given in the sources. The authors note that the method does not significantly increase training time [S2].
-   **Memory Complexity:** Not given in the sources.
-   **Performance:** On outdoor datasets, PSNR is more than 3 points higher than standard NeRF and better than the best mip-NeRF result [S2].
-   **Strengths:** Improves high-frequency detail recovery; addresses misalignment from moving objects; easy to plug into existing NeRF-like models (point-sampling or frustum-based) [S1, S2].
-   **Limitations:** Requires staged training; patch-based sampling may complicate implementation compared to random ray sampling [S1].
-   **When to Use:** High-resolution settings; scenes with moving objects or camera calibration errors; when high-frequency detail is critical [S1, S2].
-   **When Not to Use:** Low-resolution settings; scenes with static objects and perfect calibration (standard NeRF may suffice); when computational resources are extremely limited [G].

## Background
AligNeRF was introduced by Yifan Jiang, Peter Hedman, Ben Mildenhall, Dejia Xu, Jonathan T. Barron, Zhangyang Wang, and Tianfan Xue from the University of Texas at Austin, Google Research, and The Chinese University of Hong Kong [S1]. The paper was published in CVPR 2023 (arXiv:2211.09682v1, Nov 2022) [S1]. It builds on the mip-NeRF 360 baseline to address limitations in training NeRF on high-resolution images, specifically focusing on misalignment and high-frequency detail loss [S1, S2].

## Sources
[S1] AligNeRF: High-Fidelity Neural Radiance Fields via Alignment-Aware Training, https://doi.org/10.1109/cvpr52729.2023.00013, fetched 2026-10-26
[S2] Methods and Strategies for Improving the Novel View Synthesis Quality of Neural Radiation Field, https://doi.org/10.1109/access.2024.3382997, fetched 2026-10-30

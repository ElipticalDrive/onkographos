# Two-Stage Feature and Density Grid Training

Also called: Feature Grid and Density Training, Two-stage Model Training

## Overview
Two-Stage Feature and Density Grid Training is a method for optimizing neural radiance fields by decoupling the learning of geometric density and high-level semantic features into two distinct phases [S1]. It solves the problem of multi-view inconsistency and aliasing caused by up-sampling low-resolution feature maps, which is common in standard feature-grid NeRF approaches [S1]. Unlike methods that jointly optimize density and features from scratch, this method pre-trains the density grid on RGB images and uses a pre-trained VGG network to guide feature learning, ensuring semantic consistency before style transfer [S1].

## How it works
The method consists of two sequential training stages [S1]. It operates on a 3D scene representation comprising a density grid and a feature grid, rendered via volume rendering to produce 2D feature maps, which are then decoded to RGB [S1].

**Inputs and Outputs:**
*   **Inputs:** Multi-view RGB images $I_R$ and camera poses [S1].
*   **Outputs:** Optimized density grid $\sigma$, feature grid $F$, and CNN decoder parameters [S1].

**Data Structures:**
*   **Density Grid:** Stores volume density $\sigma_i$ at sampled points along rays [S1].
*   **Feature Grid:** Stores high-level feature vectors $F_i$ at sampled points [S1].
*   **CNN Decoder:** A 2D convolutional neural network mapping feature maps to RGB space [S1].

**Volume Rendering Formulas:**
For a ray $r$, the rendered feature $F(r)$ and weight $w_i$ for sample $i$ are calculated as [S1]:

$$
F(r) = \sum_{i=1}^{N} w_i F_i
$$

$$
w_i = \exp \left( -\sum_{j=1}^{i-1} \sigma_j \delta_j \right) (1 - \exp (-\sigma_i \delta_i))
$$

Where:
*   $N$ is the number of samples along the ray [S1].
*   $F_i$ is the feature vector at sample $i$ [S1].
*   $\sigma_i$ is the volume density at sample $i$ [S1].
*   $\delta_i$ is the distance between adjacent samples [S1].
*   View-dependency is disabled to ensure multi-view consistency [S1].

**Stage 1: Feature Grid Training**
1.  **Initialize:** Use a density grid pre-trained solely on RGB images [S1]. Initialize the feature grid and 2D CNN decoder [S1].
2.  **Render:** Sample points along rays to obtain $F_i$ and $\sigma_i$ [S1]. Compute rendered feature maps $F(r)$ using the volume rendering equation [S1].
3.  **Decode:** Pass the full-resolution rendered feature maps through the 2D CNN decoder to generate predicted RGB images $\hat{I}_R$ [S1].
4.  **Compute Loss:** Calculate the grid loss $L_{grid}$ [S1]:

$$
L_{grid} = \sum_{r \in R} ||\hat{F}(r) - F(r)||^2 + \sum_{r \in R} ||\hat{I}_R - I_R||^2 + \sum_{l \in l_p} ||F^l(\hat{I}_R) - F^l(I_R)||^2
$$

Where:
*   $R$ is the set of rays [S1].
*   $\hat{F}(r)$ is the predicted feature map [S1].
*   $F(r)$ is the ground truth feature map derived from the feature grid [S1].
*   $\hat{I}_R$ is the predicted RGB image [S1].
*   $I_R$ is the ground truth RGB image [S1].
*   $l_p$ is the set of VGG layers used for perceptual loss [S1].
*   $F^l$ denotes the feature maps of the $l$-th layer of the pre-trained VGG network [S1].
*   The feature maps are bilinearly up-sampled to match the resolution of the target RGB images for supervision [S1].

5.  **Update:** Optimize the feature grid and CNN decoder parameters using $L_{grid}$ [S1].

**Stage 2: Stylization Training**
1.  **Freeze:** Freeze the feature grid parameters [S1].
2.  **Train:** Train the style transfer module (e.g., SICT/DST) and fine-tune the CNN decoder [S1].
3.  **Patch Training:** Train directly on $256 \times 256$ patches without sub-sampling, leveraging the memory efficiency of the 3D representation [S1].
4.  **Compute Loss:** Use stylization loss $L_{stylization}$ [S1]:

$$
L_{stylization} = L_c + \lambda L_s
$$

Where:
*   $L_c$ is the content loss (MSE of feature maps) [S1].
*   $L_s$ is the style loss (MSE of channel-wise feature mean and standard deviation) [S1].
*   $\lambda$ balances content preservation and stylization [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cumprod(arr):
    res = [1.0]
    for x in arr:
        res.append(res[-1] * x)
    return res[:-1]

def mse_loss(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)

def mean_2d(tensor):
    # tensor is list of lists (H, W)
    h, w = len(tensor), len(tensor[0])
    return sum(tensor[i][j] for i in range(h) for j in range(w)) / (h * w)

def std_2d(tensor):
    m = mean_2d(tensor)
    h, w = len(tensor), len(tensor[0])
    return math.sqrt(sum((tensor[i][j] - m) ** 2 for i in range(h) for j in range(w)) / (h * w))

def style_loss(pred_feat, ref_feat):
    pred_mean = mean_2d(pred_feat)
    ref_mean = mean_2d(ref_feat)
    pred_std = std_2d(pred_feat)
    ref_std = std_2d(ref_feat)
    return mse_loss([pred_mean], [ref_mean]) + mse_loss([pred_std], [ref_std])

class AdamOptimizer:
    def __init__(self, params, lr=0.001):
        self.params = params
        self.lr = lr
        self.m = {id(p): 0.0 for p in params}
        self.v = {id(p): 0.0 for p in params}
    def zero_grad(self):
        for p in self.params:
            p.grad = 0.0
    def step(self):
        for p in self.params:
            g = p.grad
            self.m[id(p)] = 0.9 * self.m[id(p)] + 0.1 * g
            self.v[id(p)] = 0.99 * self.v[id(p)] + 0.01 * g ** 2
            p.data -= self.lr * self.m[id(p)] / (math.sqrt(self.v[id(p)]) + 1e-8)

def compute_weights(sigma, delta):
    alpha = [1.0 - math.exp(-s * d) for s, d in zip(sigma, delta)]
    T = cumprod([1.0 - a for a in alpha[:-1]])
    return [a * t for a, t in zip(alpha, T)]

def train_two_stage_feature_density_grid(
    rays, gt_images, vgg_network, density_grid, feature_grid,
    cnn_decoder, style_transfer_module, perceptual_layers, lambda_param
):
    # Stage 1: Feature Grid Training
    optimizer_stage1 = AdamOptimizer(list(feature_grid.parameters()) + list(cnn_decoder.parameters()))

    for rays_r, gt_imgs in rays:
        samples = density_grid.sample_along_rays(rays_r)
        sigma = density_grid.query(samples)
        features = feature_grid.query(samples)
        delta = samples.distances

        weights = compute_weights(sigma, delta)
        rendered_features = sum(w * f for w, f in zip(weights, features))

        pred_imgs = cnn_decoder(rendered_features)

        loss_feat = mse_loss(rendered_features, feature_grid.query(rays_r))
        loss_rgb = mse_loss(pred_imgs, gt_imgs)

        loss_perc = 0.0
        vgg_gt = vgg_network.extract_features(gt_imgs)
        vgg_pred = vgg_network.extract_features(pred_imgs)
        for layer in perceptual_layers:
            loss_perc += mse_loss(vgg_pred[layer], vgg_gt[layer])

        total_loss = loss_feat + loss_rgb + loss_perc
        optimizer_stage1.zero_grad()
        total_loss.backward()
        optimizer_stage1.step()

    # Stage 2: Stylization Training
    feature_grid.requires_grad_(False)
    optimizer_stage2 = AdamOptimizer(list(cnn_decoder.parameters()) + list(style_transfer_module.parameters()))

    for patch in gt_images:
        patch_rays = rays.get_patch_rays(patch)
        samples = density_grid.sample_along_rays(patch_rays)
        sigma = density_grid.query(samples)
        features = feature_grid.query(samples)
        delta = samples.distances
        weights = compute_weights(sigma, delta)
        rendered_feat_patch = sum(w * f for w, f in zip(weights, features))

        stylized_feat = style_transfer_module(rendered_feat_patch)
        stylized_img = cnn_decoder(stylized_feat)

        loss_c = mse_loss(stylized_feat, rendered_feat_patch)
        loss_s = style_loss(stylized_feat, rendered_feat_patch)
        total_loss = loss_c + lambda_param * loss_s

        optimizer_stage2.zero_grad()
        total_loss.backward()
        optimizer_stage2.step()
```

## Subtopics

### Instance Quadruplet Loss
A variant strategy used in semantically-aware NeRFs to create a discriminating feature space for scene decomposition at the instance level [S2]. It computes an Instance Quadruplet loss to refine the model using semantic-appearance hierarchical learning and semantic-guided regional refinement strategies [S2]. The review also notes related scalable clustering objectives for scenes with up to 500 objects and mask-matching refinement techniques, though these belong to separate architectures [S2].

## Operating characteristics
*   **Time Complexity:** Two-stage training increases total training time compared to single-stage methods, as density and features are optimized sequentially [S1].
*   **Memory Complexity:** By rendering full-resolution feature maps and training on $256 \times 256$ patches in Stage 2, it avoids the memory overhead of sub-sampling algorithms [S1].
*   **Performance:** Improves multi-view consistency by discarding up-sampling operations that cause inconsistency [S1]. Removes aliasing associated with low-resolution feature rendering [S1].
*   **Strengths:** High-quality semantic feature learning; effective for zero-shot 3D style transfer [S1].
*   **Limitations:** Requires a pre-trained VGG network and pre-trained density grid [S1]. Not suitable for real-time training without the two-stage separation [S1].

## Background
The method originates from StyleRF, introduced in 2023, which proposes zero-shot 3D style transfer of neural radiance fields [S1]. It addresses limitations in previous feature-grid NeRF methods that relied on down-sampled feature maps and up-sampling, leading to multi-view inconsistency and aliasing [S1]. The approach builds on the concept of separating geometric (density) and semantic (feature) learning to improve the quality of stylized novel views [S1].

## Sources
[S1] StyleRF: Zero-Shot 3D Style Transfer of Neural Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00806, fetched 2026-10-26
[S2] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27

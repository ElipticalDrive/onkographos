# NeuRay

Also called: Neural Rays

## Overview
NeuRay is an occlusion-aware image-based rendering method that represents a scene by occlusion probabilities defined on input rays, enabling efficient estimation of visibility from arbitrary 3D points to input views [S1]. It solves the problem of inconsistent image features from invisible views due to occlusions, which interferes with radiance field construction in generalization methods [S1]. Unlike NeRF, which learns a scene-specific network, NeuRay constructs a radiance field on-the-fly to generalize to unseen scenes, and unlike other generalization methods, it uses visibility to distinguish occlusion-caused inconsistency from non-surface-caused inconsistency [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of input views (images) with known camera poses. For generalization, a pre-trained model is used; for finetuning, the model is adapted to a specific scene [S1].
*   **Outputs:** Rendered novel view images [S1].

**Data Structures:**
1.  **Visibility Feature Map ($G$):** Represented as $G \in \mathbb{R}^{H \times W \times C}$, where $H$ and $W$ are the height and width of the input view, and $C$ is the channel dimension. Each pixel corresponds to a feature vector $g \in \mathbb{R}^C$ [S1].
2.  **Cost Volume:** Constructed using $N_s = 3$ neighboring input views as source views. The height and width are $1/4$ of the original image dimensions. The depth dimension $D = 64$ planes [S1].
3.  **Spherical Harmonics Coefficients ($\theta_i$):** For each sample point $i$, coefficients $\theta_i \in \mathbb{R}^{16}$ are stored to represent anisotropic color [S1].

**Network Architecture:**
The model consists of an Image Encoder, Initialization Network, Visibility Encoder, and Decoder/Aggregation Networks. Coarse and fine models share the Image Encoder, Visibility Encoder, and Initialization Network, but use different Decoder $F$ and aggregation networks [S1].

1.  **Image Encoder:** A ResNet with 13 residual blocks, outputting a feature map with 32 channels. Convolution layers use ReLU activation. Batch normalization is replaced by instance normalization [S1].
2.  **Initialization Network:**
    *   Inputs: Image feature ($H/4 \times W/4 \times 64$), Depth regression ($H/4 \times W/4 \times 32$), Cost Volume ($H/4 \times W/4 \times 1$) [S1].
    *   Structure: Conv3x3(32) $\rightarrow$ ResBlock(32) $\rightarrow$ Conv1x1(32) [S1].
    *   Output: Visibility Feature ($H/4 \times W/4 \times 32$) [S1].
3.  **Visibility Encoder:**
    *   Inputs: Visibility Feature ($H/4 \times W/4 \times 32$), Image feature ($H/4 \times W/4 \times 96$) [S1].
    *   Structure: Conv3x3(32) $\rightarrow$ ResBlock(32) $\rightarrow$ Conv1x1(32) [S1].
    *   Output: Refined Visibility Feature ($H/4 \times W/4 \times 32$) [S1].
4.  **Decoder ($F$):**
    *   Input: Refined Visibility Feature ($H/4 \times W/4 \times 32$) [S1].
    *   Structure: Conv1x1(32) $\rightarrow$ FC-ReLU(32) $\times 2$ $\rightarrow$ FC-SoftPlus(32, 1) [S1].
    *   Output: Mean/Var and Mixing Weight for the visibility distribution [S1].
5.  **Feature Aggregation Network (Network M):**
    *   Inputs: Visibility features ($N \times K \times 32$), View directions ($N \times K \times 3$), Image features ($N \times K \times 3$) [S1].
    *   Structure:
        *   MLP(1, 32, 32) on visibility [S1].
        *   MLP(3, 32, 32) on view directions [S1].
        *   MLP(32, 32, 1) on image features [S1].
        *   Element-wise product of the above [S1].
        *   MLP(32, 32, 32) [S1].
        *   Element-wise plus with original image features [S1].
        *   MLP(192, 64, 32) [S1].
        *   Transformer layer [S1].
        *   MLP(16, 1) [S1].
    *   Output: Aggregated feature used for alpha and color prediction [S1].
6.  **Alpha Network (Network A):**
    *   Inputs: Mean ($N \times 1 \times 32$), Var ($N \times 1 \times 32$) [S1].
    *   Structure: MLP(35, 16, 8, 1) followed by Softmax [S1].
    *   Output: Alpha value $\alpha_i \in [0, 1]$ [S1].
7.  **Color Blending Network (Network B):**
    *   Inputs: Mean ($N \times 1 \times 32$), Var ($N \times 1 \times 32$) [S1].
    *   Structure: MLP(64, 32, 16) followed by Sigmoid [S1].
    *   Output: Blending weights ($N \times K \times 1$) [S1].

**Visibility Parameterization:**
The visibility function $v(z)$ is parameterized using a Cumulative Distribution Function (CDF) $t(z)$ to avoid density accumulation. $v(z) = 1 - t(z)$. The function $t(z)$ is a mixture of $N_l = 2$ logistic distributions [S1]:
$$ t(z) = w_0 \mathcal{L}(z; \mu_1, \sigma_1) + w_1 \mathcal{L}(z; \mu_2, \sigma_2) $$
where $w_1 = 1 - w_0$. The parameters $\mu_1, \mu_2, \sigma_1, \sigma_2, w_0$ are predicted by the Decoder $F$ [S1].

**Sampling Strategy:**
A coarse-to-fine sampling strategy is used with $N_{samples} = 64$ sample points in both coarse and fine stages [S1].
1.  **Coarse Sampling:** Uses the predicted visibility probability $\hat{h}$ to guide sampling [S1].
2.  **Fine Sampling:** Samples fewer points (e.g., 4 or 8) based on the coarse surface location [S1].

**Rendering (Radiance Field Construction):**
For a test ray, the output color $\hat{c}$ is computed by blending colors from input views weighted by alpha values and visibility [S1]:
$$ \alpha_i = \mathcal{A}(\mathbf{f}_i) $$
$$ \mathbf{c}_i = \mathcal{B}(\mathbf{f}_i, \{\mathbf{f}_{i,j}; \mathbf{r}_{i,j} - \mathbf{r}; \mathbf{c}_{i,j}; v_{i,j}\}) $$
where $\mathbf{f}_i$ is the aggregated feature, $\mathbf{r}_{i,j}$ is the view direction from the $j$-th input view to point $p_i$, $\mathbf{c}_{i,j}$ is the color projected on the input view, and $v_{i,j}$ is the visibility [S1].

**Direct Rendering (Spherical Harmonics Fitting):**
Alternatively, NeuRay can render directly without constructing a radiance field by fitting Spherical Harmonics (SH) to the colors at each sample point [S1].
1.  For each sample point $p_i$, solve for SH coefficients $\theta_i$ by minimizing:
    $$ \min_{\boldsymbol{\theta}_i} \sum_j \tilde{h}_{i,j}(z_{i,j}, z_{i,j}+l_i) \|R(\mathbf{r}_{i,j}; \boldsymbol{\theta}_i) - \mathbf{c}_{i,j}\|^2 + \boldsymbol{\theta}_i^\intercal \boldsymbol{\Lambda} \boldsymbol{\theta}_i $$
    where $\tilde{h}_{i,j}$ is the hitting probability, $R$ is the SH color function, $\mathbf{r}_{i,j}$ and $\mathbf{c}_{i,j}$ are viewing direction and color from the $j$-th view, and $\boldsymbol{\Lambda}$ is a diagonal regularization matrix [S1].
2.  The color is computed as $\mathbf{c}_i = R(\mathbf{r}; \boldsymbol{\theta}_i)$ [S1].
3.  The final pixel color is $\hat{c} = \sum_i \hat{c}_i \hat{h}_i$ [S1].
4.  SH degree is set to 3, resulting in $\theta \in \mathbb{R}^{16}$. Regularization matrix $\boldsymbol{\Lambda}$ diagonal elements are $(0, 0.001, 0.005, 0.01)$ for degrees 0 to 3 [S1].

**Finetuning and Consistency Loss:**
NeuRay refines itself by finetuning on a specific scene using a consistency loss [S1].
1.  **Depth Decoding:** Decode a depth map from NeuRay on an input view. Along every input ray, evenly sample points. Use the depth of the sample point with the largest $\tilde{h}_i$ as the depth of this input ray [S1].
2.  **Consistency Loss:** Enforce consistency between surface locations predicted by NeuRay and those predicted by the constructed radiance field. The depth loss is:
    $$ \ell_{depth} = \sum \|\mu_1 - z_{in}\|^2 $$
    where $\mu_1$ is the mean of the first logistic distribution and $z_{in}$ is the input depth from the cost volume or estimated depth maps [S1].
3.  **Memorization:** Memorize the predicted hitting probability $h_i$ on the test ray. Use this memorized $h_i$ to help predict hitting probabilities of other views in subsequent training steps [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def logistic_cdf(x, mu, sigma):
    return 1.0 / (1.0 + np.exp(-(x - mu) / sigma))

def init_neuray(input_views, poses):
    # Cost volume: Ns=3 neighbors, D=64 planes, H/4 x W/4 resolution [S1]
    cost_vol = np.zeros((H // 4, W // 4, 64))
    # Image encoder: ResNet-13, 32 channels, ReLU, InstanceNorm [S1]
    img_feat = np.zeros((H // 4, W // 4, 32))
    # Depth regression: 32 channels [S1]
    depth_reg = np.zeros((H // 4, W // 4, 32))
    # Initialization Network: Conv3x3(32) -> ResBlock(32) -> Conv1x1(32) [S1]
    vis_feat = np.zeros((H // 4, W // 4, 32))
    # Visibility Encoder: Conv3x3(32) -> ResBlock(32) -> Conv1x1(32) [S1]
    refined_vis_feat = np.zeros((H // 4, W // 4, 32))
    return refined_vis_feat, cost_vol, img_feat

def predict_visibility(refined_vis_feat, z):
    # Decoder F: 5 sub-networks, each 3 FC layers [S1]
    # Predicts mu1, mu2, sigma1, sigma2, w0 (w1 = 1 - w0) [S1]
    params = decoder_f(refined_vis_feat)
    mu1, mu2, sigma1, sigma2, w0 = params
    t_z = w0 * logistic_cdf(z, mu1, sigma1) + (1 - w0) * logistic_cdf(z, mu2, sigma2)
    return 1.0 - t_z

def decoder_f(vis_feat):
    # 5 sub-networks, each 3 FC layers. ReLU except final (SoftPlus/Sigmoid) [S1]
    # Weights are learned during training. Returns mu1, mu2, sigma1, sigma2, w0.
    return np.zeros(5)

def aggregate_features(p, refined_vis_feat, input_views, poses):
    # Network M: Inputs: Vis feats (N*K*32), View dirs (N*K*3), Img feats (N*K*3) [S1]
    # MLP(1,32,32) on vis, MLP(3,32,32) on dirs, MLP(32,32,1) on img feats [S1]
    # Element-wise product -> MLP(32,32,32) -> Element-wise plus with img feats [S1]
    # -> MLP(192,64,32) -> Transformer -> MLP(16,1) [S1]
    # Weights are learned during training. Returns aggregated feature f_i.
    return np.zeros(32)

def alpha_net(f_i):
    # MLP(35, 16, 8, 1) + Softmax [S1]
    # Weights are learned during training. Returns alpha_i.
    return 0.5

def color_blend_net(f_i, p, input_views, poses):
    # MLP(64, 32, 16) + Sigmoid [S1]
    # Weights are learned during training. Returns blending weights.
    return np.zeros(3)

def solve_sh_least_squares(p, input_views, poses):
    # Solve min_theta sum_j h_ij ||R(r_ij; theta) - c_ij||^2 + theta^T Lambda theta [S1]
    # Lambda diag: (0, 0.001, 0.005, 0.01) for degree 0-3 [S1]
    # Closed-form solution for theta in R^16 [S1]
    # theta = (X^T X + Lambda)^-1 X^T Y
    return np.zeros(16)

def spherical_harmonics_eval(direction, theta, degree=3):
    # R(r; theta) for degree 3 -> 16 coefficients [S1]
    return np.zeros(3)

def render_direct(test_ray, refined_vis_feat, input_views, poses):
    points = sample_points_along_ray(test_ray, N=64)
    colors = []
    hitting_probs = []
    for p in points:
        theta = solve_sh_least_squares(p, input_views, poses)
        c_i = spherical_harmonics_eval(p.direction, theta)
        h_i = predict_visibility(refined_vis_feat, p.depth)
        colors.append(c_i)
        hitting_probs.append(h_i)
    return sum(c * h for c, h in zip(colors, hitting_probs))

def render_radiance(test_ray, refined_vis_feat, input_views, poses):
    points = sample_points_along_ray(test_ray, N=64)
    rendered_color = 0.0
    transmittance = 1.0
    for p in points:
        f_i = aggregate_features(p, refined_vis_feat, input_views, poses)
        alpha = alpha_net(f_i)
        c_i = color_blend_net(f_i, p, input_views, poses)
        rendered_color += c_i * alpha * transmittance
        transmittance *= (1.0 - alpha)
    return rendered_color

def decode_depth(refined_vis_feat):
    # Along every input ray, evenly sample points. [S1]
    # Use depth of sample point with largest h_i as depth. [S1]
    # Implementation detail for depth map extraction not given in the sources.
    return np.zeros((H, W))

def train_step(model, rays, gt_images):
    # Sample 512 rays randomly [S1]
    for ray, gt in zip(rays, gt_images):
        pred = render_radiance(ray, model.refined_vis_feat, model.views, model.poses)
        loss = np.mean((pred - gt)**2)
        # Depth consistency loss: l_depth = sum ||mu1 - z_in||^2 [S1]
        depth_pred = decode_depth(model.refined_vis_feat)
        depth_gt = np.zeros((H, W)) # Input depth from cost volume or estimated depth maps not given in the sources.
        loss += np.sum((depth_pred.mean - depth_gt)**2)
        model.optimizer.step(loss)
        # Memorize predicted h_i on test ray for subsequent steps [S1]
        model.memorize_h(ray, predict_visibility(model.refined_vis_feat, ray.depth))
```

## Operating characteristics
*   **Time Complexity:** Rendering speed is ~3 seconds to render an image of size 800 x 600 when caching features on input views and predicting coarse surface locations [S1]. Using 4 or 8 fine sample points speeds up rendering from 30s to ~3s (10x speedup) on the 'birds' DTU dataset [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:**
    *   On the NeRF synthetic dataset (Lego), NeuRay-Ft achieves 30.63 PSNR in ~32 minutes, comparable to NeRF's 30.27 PSNR achieved in ~9.5 hours [S1].
    *   Generalization model training time: ~3 days on a single 2080Ti GPU for 400k steps [S1].
    *   Finetuning time on NeRF synthetic dataset (800x800 resolution): 20 hours for 200k steps [S1].
    *   Finetuning time on low resolution images (400x400): 8 hours for 200k steps [S1].
*   **Scaling:** Performance degrades with fewer working views, but NeuRay outperforms IBRNet more significantly as the number of working views decreases (e.g., PSNR on LLFF with Nw=2: NeuRay 24.86 vs IBRNet 21.72) [S1].
*   **Strengths:** Occlusion-aware, handles sparse views better than IBRNet, faster finetuning than NeRF, recovers details more clearly than NeRF with same training steps [S1].
*   **Limitations:** Cannot render regions invisible to all working views (image-based method), feature matching struggles in textureless or cluttered regions (e.g., Ficus), predicted visibility is often inaccurate in generalization settings preventing high quality with very few sample points [S1].

## Background
NeuRay was introduced by Lingjie Liu, Qianqian Wang, Peng Wang, Christian Theobalt, Xiaowei Zhou, and Wenping Wang in the paper "Neural Rays for Occlusion-aware Image-based Rendering" published in CVPR 2022 [S1]. It addresses the limitations of generalization methods like IBRNet and PixelNeRF, which suffer from feature inconsistency due to occlusions in sparse 360-degree captures [S1]. It is used on LLFF, NeRF synthetic (Lego), and DTU datasets [S1].

## Sources
[S1] Neural Rays for Occlusion-aware Image-based Rendering, https://doi.org/10.1109/cvpr52688.2022.00767, fetched 2026-10-26

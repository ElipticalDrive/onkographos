# NeuRay

Also called: Neural Rays

## Overview
NeuRay is an image-based rendering method for novel view synthesis that represents a scene by occlusion probabilities defined on input rays, enabling efficient estimation of visibility from arbitrary 3D points to input views [S1]. It solves the problem of inconsistent image features from invisible views due to occlusions, which interferes with radiance field construction in generalization methods [S1]. Unlike NeRF, which learns a scene-specific network, NeuRay constructs a radiance field on-the-fly to generalize to unseen scenes, and unlike other generalization methods, it uses visibility to distinguish occlusion-caused inconsistency from non-surface-caused inconsistency [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of input views (images), their camera poses, and optionally initial depth estimates or cost volumes from Multi-View Stereo (MVS) [S1].
*   **Outputs:** Rendered novel view images, depth maps, and a refined scene representation (visibility features) [S1].

**Data Structures:**
1.  **Visibility Feature Map ($G$):** A map with dimensions $H \times W \times C$, where $H$ and $W$ are the height and width of the input view, and $C$ is the channel dimension [S1]. Each pixel corresponds to a feature vector $g \in \mathbb{R}^C$ [S1].
2.  **Cost Volume:** Constructed using $N_s=3$ neighboring input views as source views [S1]. The height and width of the cost volume are $1/4$ of the original image dimensions [S1].
3.  **Spherical Harmonics Coefficients ($\theta_i$):** For each sample point $i$, a vector $\theta_i \in \mathbb{R}^{16}$ representing SH coefficients up to degree 3 [S1].

**Network Architecture:**
The model consists of an Image Encoder, Initialization Network, Visibility Encoder, Decoder $F$, and Aggregation Networks (Alpha $\mathcal{A}$, Color Blending $\mathcal{B}$, Feature Aggregation $M$) [S1]. Coarse and fine models share the Image Encoder, Visibility Encoder, and Initialization Network but use different Decoder $F$ and Aggregation networks [S1].

1.  **Image Encoder:** A ResNet with 13 residual blocks, outputting a feature map with 32 channels [S1]. Convolution layers use ReLU; Batch Normalization is replaced by Instance Normalization [S1].
2.  **Initialization Network:**
    *   Inputs: Image feature ($H/4 \times W/4 \times 64$), Depth regression ($H/4 \times W/4 \times 32$), Cost Volume ($H/4 \times W/4 \times 1$) [S1].
    *   Layers: Conv3x3(32) $\rightarrow$ ResBlock(32) $\rightarrow$ Conv1x1(32) [S1].
    *   Output: Visibility Feature ($H/4 \times W/4 \times 32$) [S1].
3.  **Visibility Encoder:**
    *   Inputs: Visibility Feature ($H/4 \times W/4 \times 32$), Image feature ($H/4 \times W/4 \times 96$) [S1].
    *   Layers: Conv3x3(32) $\rightarrow$ ResBlock(32) $\rightarrow$ Conv1x1(32) [S1].
    *   Output: Refined Visibility Feature ($H/4 \times W/4 \times 32$) [S1].
4.  **Decoder $F$:**
    *   Input: Refined Visibility Feature ($H/4 \times W/4 \times 32$) [S1].
    *   Layers: Conv1x1(32) $\rightarrow$ FC-ReLU(32) $\times 2$ $\rightarrow$ FC-SoftPlus(32, 1) [S1].
    *   Output: Mean/Var and Mixing Weight for the visibility distribution [S1].
5.  **Feature Aggregation Network $M$:**
    *   Inputs: Visibility features ($N \times K \times 32$), View directions ($N \times K \times 3$), Image features ($N \times K \times 3$) [S1].
    *   Layers: MLP(1,32,32), MLP(3,32,32), MLP(32,32,1), Element-wise product, MLP(32,32,32), Element-wise plus, MLP(192,64,32), Transformer, MLP(16,1) [S1].
    *   Output: Aggregated feature used for alpha and color prediction [S1].
6.  **Alpha Network $\mathcal{A}$:**
    *   Inputs: Mean ($N \times 1 \times 32$), Var ($N \times 1 \times 32$) [S1].
    *   Layers: MLP(35,16,8,1), Softmax [S1].
    *   Output: Alpha value $\alpha_i \in [0,1]$ [S1].
7.  **Color Blending Network $\mathcal{B}$:**
    *   Inputs: Mean ($N \times 1 \times 32$), Var ($N \times 1 \times 32$) [S1].
    *   Layers: MLP(64,32,16), Sigmoid [S1].
    *   Output: Blending weights ($N \times K \times 1$) [S1].

**Numbered Steps:**

1.  **Initialization (MVS):** Construct a cost volume using $N_s=3$ neighboring input views as source views and $D=64$ planes [S1]. Use COLMAP for patch-match stereo to reconstruct scene geometry and extract initial pixel-aligned feature vectors [S1].
2.  **Visibility Parameterization:** For a camera ray emitting from a pixel on an input view, use the associated NeuRay feature vector $g$ to predict the visibility function $v(z)$ [S1]. The visibility is parameterized using a Cumulative Distribution Function (CDF) $t(z)$ such that $v(z) = 1 - t(z)$ [S1].
3.  **Mixture of Logistics:** The CDF $t(z)$ is parameterized as a mixture of $N_l=2$ logistics distributions:
    $$ t(z) = w_0 \cdot \text{Logistic}(z; \mu_1, \sigma_1) + (1-w_0) \cdot \text{Logistic}(z; \mu_2, \sigma_2) $$
    where $w_0$ is the mixing weight, and $\mu, \sigma$ are predicted by Decoder $F$ [S1].
4.  **Sampling:** Use a coarse-to-fine sampling strategy with $K_{t,1}=64$ sample points in the coarse stage and $K_{t,2}=64$ (or fewer, e.g., 4-8) in the fine stage [S1].
5.  **Feature Aggregation:** For a test point $p_i$, aggregate features from $N$ visible input views [S1]. The aggregation network $M$ takes visibility features, view directions, and image features as input [S1].
6.  **Alpha and Color Prediction:**
    *   Compute alpha: $\alpha_i = \mathcal{A}(\mathbf{f}_i)$, where $\mathbf{f}_i$ is the aggregated feature [S1]. The network learns to assign large $\alpha_i$ when local image features of all visible input views are consistent [S1].
    *   Compute color: $\mathbf{c}_i = \mathcal{B}(\mathbf{f}_i, \{\mathbf{f}_{i,j}; \mathbf{r}_{i,j} - \mathbf{r}; \mathbf{c}_{i,j}; v_{i,j}\})$, where $\mathbf{r}_{i,j}$ is the view direction from the $j$-th input view to $p_i$, and $\mathbf{c}_{i,j}$ is the color projected on the input view [S1].
7.  **Rendering:** Render the test view by integrating the predicted colors and alphas along the rays [G].
8.  **Finetuning (Consistency Loss):** Refine NeuRay by finetuning on a specific scene [S1]. Decode a depth map from NeuRay on an input view. Along every input ray, evenly sample points. Use the depth of the sample point with the largest $\tilde{h}_i$ as the depth of this input ray [S1]. Enforce consistency between surface locations predicted by NeuRay and those predicted by the constructed radiance field using a consistency loss [S1]. Additionally, apply a depth loss $\ell_{depth} = \sum \|\mu_1 - z_{in}\|^2$, where $\mu_1$ is the mean of the first logistics distribution and $z_{in}$ is the input depth from the cost volume [S1].
9.  **Direct Rendering (Optional):** Render a novel view directly from NeuRay without constructing a radiance field by fitting Spherical Harmonics (SH) to the colors of visible views for each sample point [S1]. Solve the linear least squares problem:
    $$ \min_{\boldsymbol{\theta}_i} \sum_j \tilde{h}_{i,j}(z_{i,j}, z_{i,j}+l_i) \|R(\mathbf{r}_{i,j}; \boldsymbol{\theta}_i) - \mathbf{c}_{i,j}\|^2 + \boldsymbol{\theta}_i^\intercal \boldsymbol{\Lambda} \boldsymbol{\theta}_i $$
    where $\tilde{h}_{i,j}$ is the hitting probability, $R$ is the SH color function, $\boldsymbol{\theta}_i$ are SH coefficients, and $\boldsymbol{\Lambda}$ is a diagonal regularization matrix with elements $(0, 0.001, 0.005, 0.01)$ for degrees 0 to 3 [S1]. The color is then $\mathbf{c}_i = R(\mathbf{r}; \boldsymbol{\theta}_i)$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResNet13(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.conv = nn.Conv2d(3, channels, 3, padding=1)
        self.blocks = nn.ModuleList([nn.Conv2d(channels, channels, 3, padding=1) for _ in range(13)])
    def forward(self, x):
        x = F.relu(self.conv(x))
        for b in self.blocks: x = F.relu(x + b(x))
        return x

class InitNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(64+32+1, 32, 3, padding=1)
        self.res = nn.Conv2d(32, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 1)
    def forward(self, img_feat, depth_reg, cost_vol):
        x = torch.cat([img_feat, depth_reg, cost_vol], dim=1)
        x = F.relu(self.conv1(x))
        x = F.relu(x + self.res(x))
        return self.conv2(x)

class VisEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(32+96, 32, 3, padding=1)
        self.res = nn.Conv2d(32, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 1)
    def forward(self, vis_feat, img_feat):
        x = torch.cat([vis_feat, img_feat], dim=1)
        x = F.relu(self.conv1(x))
        x = F.relu(x + self.res(x))
        return self.conv2(x)

class DecoderF(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(32, 32, 1)
        self.fc1 = nn.Linear(32, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 5)
    def forward(self, x):
        x = F.relu(self.conv(x)).flatten(1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class NetworkM(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp1 = nn.Linear(1, 32)
        self.mlp2 = nn.Linear(3, 32)
        self.mlp3 = nn.Linear(32, 1)
        self.mlp4 = nn.Linear(32, 32)
        self.mlp5 = nn.Linear(192, 64)
        self.transformer = nn.TransformerEncoderLayer(d_model=64, nhead=4)
        self.mlp6 = nn.Linear(64, 32)
    def forward(self, vis_f, view_dirs, img_f):
        v = self.mlp1(vis_f)
        d = self.mlp2(view_dirs)
        i = self.mlp3(img_f)
        x = v * i
        x = F.relu(x + self.mlp4(x))
        x = torch.cat([x, view_dirs, img_f], dim=-1)
        x = F.relu(self.mlp5(x))
        x = self.transformer(x.unsqueeze(0)).squeeze(0)
        return self.mlp6(x)

class NetworkA(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))
    def forward(self, mean, var):
        x = torch.cat([mean, var], dim=-1)
        return F.softmax(self.mlp(x), dim=-1)

class NetworkB(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 16), nn.Sigmoid())
    def forward(self, mean, var):
        x = torch.cat([mean, var], dim=-1)
        return self.mlp(x)

def compute_visibility(z, mu1, mu2, sigma1, sigma2, w0):
    def logistic_cdf(z, mu, sigma):
        return 1.0 / (1.0 + torch.exp(-(z - mu) / sigma))
    t_z = w0 * logistic_cdf(z, mu1, sigma1) + (1 - w0) * logistic_cdf(z, mu2, sigma2)
    return 1.0 - t_z

def solve_sh_fit(view_dirs, colors, hitting_probs, Lambda):
    A = Lambda.clone()
    b = torch.zeros(16)
    for r, c, h in zip(view_dirs, colors, hitting_probs):
        phi = eval_sh_basis(r)
        A += h * phi.unsqueeze(1) @ phi.unsqueeze(0)
        b += h * phi @ c
    return torch.linalg.solve(A, b)

def eval_sh_basis(r):
    x, y, z = r.unbind(-1)
    return torch.stack([
        0.282095,
        0.488603 * y, 0.488603 * z, 0.488603 * x,
        1.092548 * x * y, -1.092548 * y * z, 0.315392 * (3 * z**2 - 1),
        -1.092548 * x * z, 0.546274 * (x**2 - y**2),
        0.546274 * y * (4 * z**2 - 1), -1.092548 * z * (4 * z**2 - 3),
        0.546274 * x * (4 * z**2 - 1), -1.092548 * y * (x**2 - y**2),
        0.946086 * x * z * (4 * z**2 - 3), 0.109027 * (35 * z**4 - 30 * z**2 + 3)
    ], dim=-1)

class NeuRay:
    def __init__(self, H, W, C=32, N_l=2, SH_degree=3):
        self.H, self.W, self.C = H, W, C
        self.N_l, self.SH_degree = N_l, SH_degree
        self.image_encoder = ResNet13(channels=32)
        self.init_network = InitNetwork()
        self.vis_encoder = VisEncoder()
        self.decoder = DecoderF()
        self.aggregation_net = NetworkM()
        self.alpha_net = NetworkA()
        self.color_net = NetworkB()
        self.Lambda = torch.diag(torch.tensor([0, 0.001, 0.005, 0.01] * 4))

    def forward(self, input_views, poses, cost_volume, depth_regression, N_w=8):
        image_features = self.image_encoder(input_views)
        vis_feature = self.init_network(image_features, depth_regression, cost_volume)
        refined_vis_feature = self.vis_encoder(vis_feature, image_features)
        
        coarse_points = torch.linspace(0.0, 1.0, 64)
        fine_points = torch.linspace(0.0, 1.0, 64)
        
        rendered_images = []
        for view_idx in range(len(input_views)):
            ray_origins, ray_directions = get_rays(poses[view_idx])
            g = refined_vis_feature[view_idx]
            params = self.decoder(g)
            mu1, mu2, sigma1, sigma2, w0 = params.unbind(-1)
            vis_values = compute_visibility(coarse_points, mu1, mu2, sigma1, sigma2, w0)
            
            aggregated_features = self.aggregation_net(g, ray_directions, image_features[view_idx])
            alpha = self.alpha_net(aggregated_features)
            color = self.color_net(aggregated_features)
            image = volume_render(alpha, color, vis_values)
            rendered_images.append(image)
        return rendered_images

    def finetune_step(self, input_views, poses, cost_volume, depth_regression, initial_depths, gt_images):
        pred_images = self.forward(input_views, poses, cost_volume, depth_regression)
        vis_feat = self.vis_encoder(self.init_network(self.image_encoder(input_views), depth_regression, cost_volume), self.image_encoder(input_views))
        predicted_depths = decode_depth(vis_feat, poses)
        depth_loss = compute_depth_loss(predicted_depths, initial_depths)
        rendering_loss = compute_rendering_loss(pred_images, gt_images)
        total_loss = rendering_loss + depth_loss
        total_loss.backward()
        return total_loss

    def direct_render(self, test_ray, input_views, poses):
        points = sample_points(test_ray, N=64)
        colors = []
        hitting_probs_list = []
        for p in points:
            # Not given in the sources.
            visible_views = get_visible_views(p, poses)
            view_dirs = [get_view_dir(p, poses[v]) for v in visible_views]
            colors_proj = [get_color_at_point(p, input_views[v], poses[v]) for v in visible_views]
            hitting_probs = [get_hitting_prob(p, poses[v]) for v in visible_views]
            theta = solve_sh_fit(view_dirs, colors_proj, hitting_probs, self.Lambda)
            c = eval_sh(theta, get_view_dir(p, test_ray))
            colors.append(c)
            hitting_probs_list.append(hitting_probs)
        final_color = sum(c * h for c, h_list in zip(colors, hitting_probs_list) for h in h_list)
        return final_color

def get_rays(poses): return poses.origins, poses.directions
def volume_render(alpha, color, vis): 
    T = torch.cumprod(1 - alpha, dim=-1)
    return torch.sum(T * alpha * color, dim=-1)
def decode_depth(vis_feat, poses): 
    # Sample points along rays and pick depth with max hitting prob
    # Implementation depends on ray marching setup
    pass 
def compute_depth_loss(pred, gt): return torch.mean((pred - gt)**2)
def compute_rendering_loss(pred, gt): return torch.mean(torch.abs(pred - gt))
# Not given in the sources.
def get_visible_views(p, poses): return []
def get_hitting_prob(p, pose): return 1.0
def sample_points(ray, N): return ray.origin + ray.direction * torch.linspace(0, 1, N)
def eval_sh(theta, r): return theta @ eval_sh_basis(r)
```

**Parameters:**
*   $D=64$: Number of planes in cost volume [S1].
*   $N_l=2$: Number of logistics distributions in $t(z)$ [S1].
*   $K_{t,1}=64, K_{t,2}=64$: Sample points in coarse and fine stages [S1].
*   $N_s=3$: Number of neighboring input views for cost volume [S1].
*   SH Degree: 3, resulting in $\theta \in \mathbb{R}^{16}$ [S1].
*   Regularization $\Lambda$: Diagonal elements $(0, 0.001, 0.005, 0.01)$ for degrees 0 to 3 [S1].
*   Optimizer: Adam ($\beta_1=0.999, \beta_2=0.9$) [S1].
*   Training Rays: 512 rays per step [S1].
*   Learning Rate: Generalization 2e-4 (decay half every 100k steps), Finetuning 1e-4 (decay half after 100k steps) [S1].

**Edge Cases and Pitfalls:**
*   NeuRay cannot render regions invisible to all working views, even if visible in other input views, because it is an image-based method requiring a set of working views [S1].
*   Feature matching struggles in textureless or cluttered complex regions (e.g., Ficus), leading to view inconsistency and artifacts [S1].
*   Speeding up rendering requires accurate surface location estimation; in generalization settings, predicted visibility is often inaccurate, preventing high quality with very few sample points [S1].

## Operating characteristics
*   **Time Complexity:** Rendering speed is ~3 seconds for an 800x600 image when caching features and predicting coarse surface locations [S1]. With 4-8 fine sample points, rendering speeds up 10x from 30s to ~3s on the DTU "birds" dataset [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:**
    *   On NeRF synthetic dataset (Lego), NeuRay-Ft achieves 30.63 PSNR in ~32 minutes, comparable to NeRF's 30.27 PSNR in ~9.5 hours [S1].
    *   Generalization model training takes ~3 days on a single 2080Ti GPU for 400k steps [S1].
    *   Finetuning takes 20 hours for 200k steps on 800x800 resolution, and 8 hours on 400x400 resolution [S1].
*   **Scaling:** Performance degrades with fewer working views, but NeuRay outperforms IBRNet more significantly as the number of working views decreases [S1].
*   **Strengths:** Occlusion-aware, handles sparse 360-degree captures better than IBRNet, recovers details more clearly than NeRF with same training steps, fast finetuning [S1].
*   **Limitations:** Cannot render regions invisible to all working views, struggles with textureless regions, requires accurate surface estimation for fast rendering [S1].
*   **When to use:** Novel view synthesis where occlusions are significant, sparse view inputs, or when fast finetuning is required [S1].
*   **When not to use:** Scenes with large regions invisible to all input views, or textureless/cluttered regions where feature matching fails [S1].

## Background
NeuRay was introduced by Lingjie Liu, Qianqian Wang, Peng Wang, Christian Theobalt, Xiaowei Zhou, and Wenping Wang in the paper "Neural Rays for Occlusion-aware Image-based Rendering" presented at CVPR 2022 [S1]. It addresses the limitations of generalization methods like IBRNet and PixelNeRF, which suffer from feature inconsistency due to occlusions [S1]. NeuRay builds on MVS techniques and integrates visibility estimation into the radiance field construction process [S1].

## Sources
[S1] Neural Rays for Occlusion-aware Image-based Rendering, https://doi.org/10.1109/cvpr52688.2022.00767, fetched 2026-10-26

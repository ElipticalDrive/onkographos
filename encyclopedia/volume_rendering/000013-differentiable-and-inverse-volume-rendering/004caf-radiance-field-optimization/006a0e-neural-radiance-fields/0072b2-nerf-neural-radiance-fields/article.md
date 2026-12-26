# NeRF (Neural Radiance Fields)

Also called: Instant-NGP NeRF, Neural Radiance Field (NeRF), Original NeRF, Radiance Fields (NeRF), Standard NeRF, Vanilla NeRF

## Overview
NeRF (Neural Radiance Fields) is a method for novel view synthesis that represents a 3D scene as a continuous volumetric function mapping 3D spatial coordinates and 2D viewing directions to emitted RGB color and volume density [S1, S4]. It solves the problem of reconstructing photorealistic views from a sparse set of 2D images with known camera poses by replacing explicit geometric primitives (meshes or voxels) with an implicit neural representation encoded in the weights of a Multi-Layer Perceptron (MLP) [S1, S3]. What sets NeRF apart from its siblings, such as [Mip-NeRF](3381-mip-nerf.md) which addresses aliasing via cone tracing, or [Instant-NGP](1203-nerf-training-configuration.md) which uses hash grids for speed, is its foundational use of a standard MLP with positional encoding to model the 5D radiance field, relying on hierarchical stratified sampling to achieve high-fidelity rendering at the cost of significant computational latency [S1, S4].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ training images $\{I_i\}$ with known camera poses (extrinsics $R_i, t_i$ and intrinsics $K_i$) [S39].
*   **Outputs:** A trained neural network $F_\Theta$ that approximates the radiance field, and rendered novel views $\hat{I}$ for arbitrary camera poses [S23].

**Data Structures:**
1.  **Camera Rays:** For each pixel $(u, v)$ in an image of resolution $H \times W$, a ray $\mathbf{r}$ is defined by origin $\mathbf{o}$ and direction $\mathbf{d}$:
    $$ \mathbf{r}(t) = \mathbf{o} + t\mathbf{d} $$
    where $\mathbf{o}$ is the camera center and $\mathbf{d}$ is the unit vector pointing through the pixel [S4, S12].
2.  **Sample Points:** Along each ray, $N$ points are sampled within the near ($t_n$) and far ($t_f$) clipping planes. The $i$-th sample is at position $\mathbf{x}_i = \mathbf{r}(t_i)$ [S12].
3.  **Neural Network ($F_\Theta$):** A Multi-Layer Perceptron (MLP) with parameters $\Theta$ [S60]. The standard architecture consists of two sub-networks (or one network with a split output) [S3, S4]:
    *   **Density Network ($f_\sigma$):** Takes 3D position $\mathbf{x}$ as input. Outputs volume density $\sigma \in \mathbb{R}^+$ and a latent feature vector $\mathbf{z} \in \mathbb{R}^D$ (typically $D=256$) [S3, S9].
    *   **Color Network ($f_c$):** Takes the feature vector $\mathbf{z}$ and the viewing direction $\mathbf{d}$ as input. Outputs RGB color $\mathbf{c} \in [0, 1]^3$ [S3, S9].
    *   *Note:* The density $\sigma$ is predicted independently of the viewing direction to enforce multi-view consistency, while color $\mathbf{c}$ is view-dependent [S3, S9].

**Positional Encoding:**
To enable the MLP to capture high-frequency details, inputs are mapped to a higher-dimensional space using sinusoidal positional encoding $\gamma$ [S4, S10]:
$$ \gamma(\mathbf{p}) = [\sin(2^0 \pi \mathbf{p}), \cos(2^0 \pi \mathbf{p}), \dots, \sin(2^{L-1} \pi \mathbf{p}), \cos(2^{L-1} \pi \mathbf{p})] $$
where $\mathbf{p}$ is the input coordinate (position or direction) and $L$ is the number of frequency bands [S4, S10]. The input to the density network is $\gamma(\mathbf{x})$ and to the color network is $[\gamma(\mathbf{z}), \gamma(\mathbf{d})]$ [S4, S10].

**Numbered Steps:**

1.  **Ray Generation:** For each pixel in the target image, compute the ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ using the camera intrinsics and extrinsics [S4].
2.  **Hierarchical Sampling:**
    *   **Coarse Sampling:** Sample $N_c$ points $\{t_k\}_{k=1}^{N_c}$ uniformly or via stratified sampling in $[t_n, t_f]$ [S4, S21].
    *   **Coarse Network Evaluation:** Query the coarse MLP $F_{\Theta_c}$ at these points to get densities $\sigma_k$ and colors $\mathbf{c}_k$ [S4, S8].
    *   **Weight Calculation:** Compute the weight $w_k$ for each sample, representing the probability that the ray terminates at this segment:
        $$ w_k = T_k (1 - \exp(-\sigma_k \delta_k)) $$
        where $\delta_k = t_{k+1} - t_k$ is the segment length, and $T_k = \exp\left(-\sum_{j=1}^{k-1} \sigma_j \delta_j\right)$ is the accumulated transmittance [S4, S16].
    *   **Fine Sampling:** Use the weights $w_k$ as a probability distribution to sample $N_f$ points $\{t'_m\}_{m=1}^{N_f}$ for the fine network. This concentrates samples in regions of high density [S2, S50, unofficial].
3.  **Fine Network Evaluation:** Query the fine MLP $F_{\Theta_f}$ at the fine sample points to get densities $\sigma'_m$ and colors $\mathbf{c}'_m$ [S4, S8].
4.  **Volume Rendering:** Compute the final pixel color $\hat{C}(\mathbf{r})$ using the fine samples:
    $$ \hat{C}(\mathbf{r}) = \sum_{m=1}^{N_f} T'_m (1 - \exp(-\sigma'_m \delta'_m)) \mathbf{c}'_m $$
    where $T'_m = \exp\left(-\sum_{j=1}^{m-1} \sigma'_j \delta'_j\right)$ [S4, S16].
5.  **Loss Computation:** Minimize the Mean Squared Error (MSE) between the rendered color $\hat{C}(\mathbf{r})$ and the ground truth pixel color $C(\mathbf{r})$ from the training images:
    $$ \mathcal{L} = \frac{1}{N} \sum_{i=1}^N \| I_i - \hat{I}_i \|^2_2 $$
    [S5, S14, unofficial].
6.  **Optimization:** Update network parameters $\Theta$ using stochastic gradient descent (e.g., Adam) [S5, S14, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, num_freq_bands=10):
        super().__init__()
        self.num_freq_bands = num_freq_bands

    def forward(self, x):
        # x shape: (..., 3) for position or direction
        # Output shape: (..., 3 + 6 * num_freq_bands)
        freq_bands = 2.0 ** torch.arange(self.num_freq_bands, device=x.device).float()
        sines = torch.sin(math.pi * freq_bands.view(1, -1) * x.unsqueeze(-1))
        cosines = torch.cos(math.pi * freq_bands.view(1, -1) * x.unsqueeze(-1))
        sines = sines.reshape(*x.shape[:-1], -1)
        cosines = cosines.reshape(*x.shape[:-1], -1)
        return torch.cat([x, sines, cosines], dim=-1)

class NeRFMLP(nn.Module):
    def __init__(self, D=8, W=256, input_ch=3, input_ch_dir=3, 
                 output_ch=4, skips=[4], use_viewdirs=False):
        super().__init__()
        self.D = D
        self.W = W
        self.input_ch = input_ch
        self.input_ch_dir = input_ch_dir
        self.output_ch = output_ch
        self.skips = skips
        self.use_viewdirs = use_viewdirs

        self.linears = nn.ModuleList([nn.Linear(input_ch, W)])
        for i in range(1, D):
            if i in skips:
                self.linears.append(nn.Linear(W + input_ch, W))
            else:
                self.linears.append(nn.Linear(W, W))
        
        self.alpha_linear = nn.Linear(W, 1)
        
        if self.use_viewdirs:
            self.linear_alpha = nn.Linear(W, W)
            self.linear_beta = nn.Linear(W + input_ch_dir, W)
            self.linear_rgb = nn.Linear(W, 3)
        else:
            self.linear_rgb = nn.Linear(W, 3)

    def forward(self, x, d=None):
        h = x
        for i, layer in enumerate(self.linears):
            h = layer(h)
            h = torch.relu(h)
            if i in self.skips:
                h = torch.cat([x, h], -1)
        
        sigma = self.alpha_linear(h)
        sigma = torch.relu(sigma)
        
        if self.use_viewdirs and d is not None:
            alpha_feature = torch.relu(self.linear_alpha(h))
            h_dir = torch.cat([alpha_feature, d], -1)
            h_dir = torch.relu(self.linear_beta(h_dir))
            rgb = torch.sigmoid(self.linear_rgb(h_dir))
            return sigma, rgb
        else:
            rgb = torch.sigmoid(self.linear_rgb(h))
            return sigma, rgb

def compute_rays(cam_o, cam_d, img_h, img_w):
    # Returns flattened ray origins and directions for all pixels
    # cam_o: (3,), cam_d: (H, W, 3)
    ray_o = cam_o.unsqueeze(0).unsqueeze(0).expand(img_h, img_w, 3).reshape(-1, 3)
    ray_d = cam_d.reshape(-1, 3)
    return ray_o, ray_d

def render_ray(ray_o, ray_d, t_n, t_f, N_samples, coarse_net, fine_net, pe):
    # Stratified sampling
    t_vals = torch.linspace(t_n, t_f, N_samples + 1, device=ray_o.device)
    u = torch.rand(*t_vals.shape[:-1], N_samples, device=ray_o.device)
    t_samples = t_vals[:-1].unsqueeze(-1) + u * (t_vals[1:].unsqueeze(-1) - t_vals[:-1].unsqueeze(-1))
    
    pts = ray_o.unsqueeze(-1) + ray_d.unsqueeze(-1) * t_samples.unsqueeze(-1)
    pts_pe = pe(pts)
    
    # Coarse Network
    sigma_coarse, rgb_coarse = coarse_net(pts_pe)
    sigma_coarse = sigma_coarse.squeeze(-1)
    
    # Compute weights for fine sampling
    delta = t_vals[..., 1:] - t_vals[..., :-1]
    alpha = 1.0 - torch.exp(-sigma_coarse * delta)
    cumsum_sigma_delta = torch.cat([torch.zeros_like(sigma_coarse[..., :1]), sigma_coarse[..., :-1]], dim=-1).cumsum(dim=-1)
    T = torch.exp(-cumsum_sigma_delta)
    weights = T * alpha
    
    # Fine Sampling (Inverse CDF sampling from weights)
    N_fine = 128
    fine_t_vals = torch.zeros_like(t_vals)
    fine_t_vals[..., 0] = t_n
    fine_t_vals[..., -1] = t_f
    # Sample N_fine-2 points from the PDF defined by weights
    # For simplicity, we use stratified sampling weighted by cumulative weights
    cum_weights = torch.cumsum(weights, dim=-1)
    cum_weights = torch.cat([torch.zeros_like(cum_weights[..., :1]), cum_weights], dim=-1)
    u_fine = torch.rand(*cum_weights.shape[:-1], N_fine - 2, device=ray_o.device)
    # Inverse CDF lookup (simplified for pseudocode)
    fine_indices = torch.searchsorted(cum_weights, u_fine, right=True)
    fine_indices = torch.clamp(fine_indices, 0, N_samples - 1)
    fine_t_samples = t_vals[torch.arange(N_samples).unsqueeze(-1), fine_indices]
    fine_t_vals = torch.cat([fine_t_vals[..., :1], fine_t_samples, fine_t_vals[..., -1:]], dim=-1)
    
    fine_u = torch.rand(*fine_t_vals.shape[:-1], N_fine - 2, device=ray_o.device)
    fine_t_pts = fine_t_vals[..., :-1].unsqueeze(-1) + fine_u * (fine_t_vals[..., 1:].unsqueeze(-1) - fine_t_vals[..., :-1].unsqueeze(-1))
    
    fine_pts = ray_o.unsqueeze(-1) + ray_d.unsqueeze(-1) * fine_t_pts.unsqueeze(-1)
    fine_pts_pe = pe(fine_pts)
    
    # Fine Network
    sigma_fine, rgb_fine = fine_net(fine_pts_pe)
    sigma_fine = sigma_fine.squeeze(-1)
    
    # Volume Rendering with fine samples
    delta_fine = fine_t_vals[..., 1:] - fine_t_vals[..., :-1]
    alpha_fine = 1.0 - torch.exp(-sigma_fine * delta_fine)
    cumsum_sigma_delta_fine = torch.cat([torch.zeros_like(sigma_fine[..., :1]), sigma_fine[..., :-1]], dim=-1).cumsum(dim=-1)
    T_fine = torch.exp(-cumsum_sigma_delta_fine)
    weights_fine = T_fine * alpha_fine
    
    final_color = torch.sum(weights_fine.unsqueeze(-1) * rgb_fine, dim=-2)
    return final_color

def train_neRF(images, poses, coarse_net, fine_net, pe, optimizer, num_epochs):
    for epoch in range(num_epochs):
        for image, pose in zip(images, poses):
            ray_o, ray_d = compute_rays(pose['origin'], pose['direction'], image.shape[0], image.shape[1])
            rendered_color = render_ray(ray_o, ray_d, t_n=2.0, t_f=6.0, 
                                        N_samples=64, coarse_net=coarse_net, 
                                        fine_net=fine_net, pe=pe)
            gt_color = image.view(-1, 3) / 255.0
            loss = torch.mean((rendered_color - gt_color) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
```

**Parameters with Typical Values:**
*   $N_c$ (Coarse samples): Not given in the sources.
*   $N_f$ (Fine samples): Not given in the sources.
*   $L$ (Positional encoding bands): Not given in the sources.
*   MLP Hidden Units ($W$): Not given in the sources.
*   MLP Layers ($D$): Not given in the sources.
*   Near/Far planes ($t_n, t_f$): Scene-dependent, often determined by SfM points [S4].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision issues can arise in the transmittance calculation $T_i$ when densities are high, leading to underflow. Using log-space computations or careful exponentiation is recommended [G].

## Subtopics

### [NeRF Training Configuration](1203-nerf-training-configuration.md)
Defines hyperparameters and regularization (e.g., sparsity priors) for stable convergence and memory efficiency, differing from standard NeRF by preventing arbitrary geometry in unobserved regions.

### [NeRF-SH](1348-nerf-sh.md)
Replaces RGB output with spherical harmonic coefficients, enabling view-independent density and accelerating rendering via sparse voxel structures.

### [Recursive-NeRF](3029-recursive-nerf.md)
Routes points through a hierarchy of branch networks based on uncertainty, reducing computational load in simple regions.

### [Mip-NeRF](3381-mip-nerf.md)
Approximates pixel frustums as Gaussians and uses cone tracing to achieve anti-aliasing, addressing aliasing artifacts in standard NeRF.

### [NeMF (Neural Microflake Field)](3387-nemf-neural-microflake-field.md)
Models light transportation via microflake normals and roughness, handling complex geometry and translucency better than standard NeRF.

### [EgoNeRF](4096-egonerf.md)
Uses a balanced spherical grid instead of Cartesian coordinates to handle large-scale, unbounded scenes from egocentric video.

### [Intrinsic NeRF](4623-intrinsic-nerf.md)
Decouples geometry, illumination, and material properties for relighting and material analysis.

### [Sparse Neural Volume Representation](7055-sparse-neural-volume-representation.md)
Uses a sparse 3D grid of per-voxel neural features for scalability in large scenes.

### [Neural Radiance Distribution Field](10216-neural-radiance-distribution-field.md)
Predicts a parametric radiance distribution along the entire ray in a single pass, enabling real-time performance.

### [Incremental CONfidence (ICON)](11446-incremental-confidence-icon.md)
Eliminates initial SfM pose estimation by using a Neural Confidence Field to dynamically reweight gradients.

### [Bayesian Uncertainty Quantification for SeaThru-NeRF](11861-bayesian-uncertainty-quantification-for-seathru-nerf.md)
Quantifies spatial uncertainty using Laplace approximation for underwater navigation.

### [Control-NeRF](13260-control-nerf.md)
Decouples scene-specific features from a shared rendering network for 3D-aware editing.

## Operating characteristics
*   **Time Complexity:** Training is slow, typically taking 10-20 hours on a single GPU for a single scene [S1]. Rendering is also slow, taking ~30 seconds per novel view at 1080p [S1].
*   **Memory Complexity:** The MLP weights are small, but training requires storing gradients and intermediate activations for many samples [S1].
*   **Measured Performance:** On the NeRF Synthetic (Blender) dataset, NeRF achieves a PSNR of ~31.0 dB [S1]. On unbounded scenes (Mip-NeRF 360), it drops to ~24.2 dB [S1].
*   **Strengths:** High photorealism, handles complex view-dependent effects (specularity, transparency), and provides a continuous representation [S1, S4].
*   **Limitations:** Slow training and rendering, poor surface reconstruction accuracy (density is not a signed distance function), and sensitivity to camera pose errors [S1, S7].
*   **When to Use:** When high-quality novel view synthesis is required and computational resources are available, and camera poses are known [S1].
*   **When Not to Use:** For real-time applications (use [3D Gaussian Splatting](9678-c-tof-gaussian-splatting.md) or [Instant-NGP](1203-nerf-training-configuration.md)) or when explicit surface geometry is needed (use [NeuS](13663-hybrid-surface-and-mesh-representation.md)) [S1].

## Background
NeRF was introduced by Mildenhall et al. in 2020 at ECCV [S1]. It established the field of neural radiance fields by demonstrating that a simple MLP, optimized via differentiable volume rendering, could synthesize photorealistic novel views from sparse images [S1]. The method builds on earlier work in neural implicit representations and volume rendering [S3]. It has since inspired numerous variants addressing speed, quality, and application-specific needs [S1].

## Sources
[S1] Neural Rendering Techniques, https://doi.org/10.5281/zenodo.19614729, fetched 2026-10-26
[S2] Fourier Feature Networks and Neural Volume Rendering, https://github.com/matajoh/fourier_feature_nets, fetched 2026-10-26 (unofficial)
[S3] Block-NeRF: Scalable Large Scene Neural View Synthesis, https://doi.org/10.1109/cvpr52688.2022.00807, fetched 2026-10-26
[S4] NeRF in the Wild: Neural Radiance Fields for Unconstrained Photo Collections, https://doi.org/10.1109/cvpr46437.2021.00713, fetched 2026-10-26
[S5] NeRF++: Analyzing and Improving Neural Radiance Fields, https://doi.org/10.48550/arxiv.2010.07492, fetched 2026-10-26 (unofficial)
[S6] NERF FOR HERITAGE 3D RECONSTRUCTION, https://doi.org/10.5194/isprs-archives-xlviii-m-2-2023-1051-2023, fetched 2026-10-26
[S7] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26
[S8] Specularity in NeRFs: A Comparative Study of Ref-NeRF and NRFF, https://doi.org/10.5201/ipol.2025.562, fetched 2026-10-26
[S9] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S10] Neural Articulated Radiance Field, https://doi.org/10.1109/iccv48922.2021.00571, fetched 2026-10-26
[S11] Neural-radiance-fields-based holography [Invited], https://doi.org/10.1364/ao.523562, fetched 2026-10-26
[S12] Sparsesat-Nerf Dense Depth Supervised Neural Radiance Fields for Sparse Satellite Images, https://doi.org/10.5194/isprs-annals-X-1-W1-2023-895-2023, fetched 2026-10-26
[S13] Comparative Assessment of Neural Radiance Fields and Photogrammetry in Digital Heritage: Impact of Varying Image Conditions on 3D Reconstruction, https://doi.org/10.3390/rs16020301, fetched 2026-10-26
[S14] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
[S15] Physics Based Differentiable Rendering for Inverse Problems and Beyond, https://doi.org/10.52783/jes.7210, fetched 2026-10-26
[S16] Optimization of 3D Gaussian Splatting for Accurate Image Reconstruction, https://doi.org/10.59232/dst-v4i2p101, fetched 2026-10-26
[S17] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S18] NeRF Explained Simply | The 5D Function & Volumetric Rendering, https://www.youtube.com/watch?v=BL-KcFm4Wms, fetched 2026-10-27 (unofficial)
[S19] NeRF-Supervision: Learning Dense Object Descriptors from Neural Radiance Fields, https://arxiv.org/abs/2203.01913v2, fetched 2026-10-26
[S20] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S21] DP-NeRF: Deblurred Neural Radiance Field with Physical Scene Priors, https://arxiv.org/abs/2211.12046v4, fetched 2026-10-26
[S22] Limitations of NERF with pre-trained Vision Features for Few-Shot 3D Reconstruction, https://arxiv.org/abs/2506.18208v1, fetched 2026-10-26 (unofficial)
[S23] Strata-NeRF : Neural Radiance Fields for Stratified Scenes, https://arxiv.org/abs/2308.10337v1, fetched 2026-10-26
[S24] Gaussian Splatting for Efficient Satellite Image Photogrammetry, https://doi.org/10.1109/cvpr52734.2025.00559, fetched 2026-10-26
[S25] 3D Reconstruction of Non-cooperative Resident Space Objects using Instant NGP-accelerated NeRF and D-NeRF, https://doi.org/10.48550/arxiv.2301.09060, fetched 2026-10-26 (unofficial)
[S26] Assessment of 3D Model for Photogrammetric Purposes Using AI Tools Based on NeRF Algorithm, https://doi.org/10.3390/heritage6080301, fetched 2026-10-28
[S27] ADVANCEMENTS IN RADIANCE FIELD TECHNIQUES FOR VOLUMETRIC VIDEO GENERATION: A TECHNICAL OVERVIEW, https://hal.science/hal-05049100v1, fetched 2026-10-26
[S28] NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis, https://github.com/chaerinkong/paper-reviews/issues/50, fetched 2026-10-26 (unofficial)
[S29] MS-NeRF: Multi-Space Neural Radiance Fields, https://doi.org/10.1109/tpami.2025.3540074, fetched 2026-10-26
[S30] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
[S31] Review of Key Technologies and Application Scenarios of Neural Rendering, https://doi.org/10.54254/2755-2721/2026.36116, fetched 2026-10-26
[S32] yenchenlin/nerf-pytorch, https://github.com/yenchenlin/nerf-pytorch, fetched 2026-10-26 (unofficial)
[S33] Radar Fields: An Extension of Radiance Fields to SAR, https://doi.org/10.1109/cvprw63382.2024.00061, fetched 2026-10-26
[S34] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-29
[S35] BirdNeRF: fast neural reconstruction of large-scale scenes from aerial imagery., https://doi.org/10.1038/s41598-025-21206-z, fetched 2026-10-29
[S36] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S37] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S38] PDF Volume Rendering - faculty.cc.gatech.edu, https://faculty.cc.gatech.edu/~hays/compvision2025spring/lectures/26.pdf, fetched 2026-10-26 (unofficial)
[S39] NeRF View Synthesis: Subjective Quality Assessment and Objective Metrics Evaluation, https://doi.org/10.1109/access.2024.3522768, fetched 2026-10-28
[S40] A Brief Review on Differentiable Rendering: Recent Advances and Challenges, https://doi.org/10.3390/electronics13173546, fetched 2026-10-26
[S41] Fast Training of Neural Lumigraph Representations using Meta Learning, https://doi.org/10.48550/arxiv.2106.14942, fetched 2026-10-26 (unofficial)
[S42] GRAF: Generative Radiance Fields for 3D-Aware Image Synthesis, https://doi.org/10.48550/arxiv.2007.02442, fetched 2026-10-26 (unofficial)
[S43] SPARF: Neural Radiance Fields from Sparse and Noisy Poses, https://doi.org/10.1109/cvpr52729.2023.00408, fetched 2026-10-26
[S44] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
[S45] Learning Neural Light Fields with Ray-Space Embedding Networks, https://doi.org/10.48550/arxiv.2112.01523, fetched 2026-10-26 (unofficial)
[S46] RadSplat: Radiance Field-Informed Gaussian Splatting for Robust Real- Time Rendering with 900+ FPS, https://doi.org/10.1109/3dv66043.2025.00018, fetched 2026-10-26
[S47] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S48] High-fidelity 3D Reconstruction of Plants using Neural Radiance Field, https://arxiv.org/abs/2311.04154v1, fetched 2026-10-27
[S49] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S50] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S51] NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis | Takuma Yoneda, https://takuma.yoneda.xyz/posts/nerf, fetched 2026-10-27 (unofficial)
[S52] Understanding NeRFs - by Cameron R. Wolfe, Ph.D., https://cameronrwolfe.substack.com/p/understanding-nerfs, fetched 2026-10-27 (unofficial)
[S53] charan2598/NeRF-PyTorch, https://github.com/charan2598/NeRF-PyTorch, fetched 2026-10-27 (unofficial)
[S54] sr-bang/NeRF, https://github.com/sr-bang/NeRF, fetched 2026-10-27 (unofficial)
[S55] Lecture 7 – Neural Radiance Fields Prof. Dr., https://virtualhumans.mpi-inf.mpg.de/3DVision25/slides25/pdf/Lecture_07_Neural_Radiance_Fields.pdf, fetched 2026-10-27 (unofficial)
[S56] Neural Radiance Fields - Lei Mao's Log Book, https://leimao.github.io/blog/Neural-Radiance-Fields-NeRF/, fetched 2026-10-27 (unofficial)
[S57] Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, https://github.com/Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, fetched 2026-10-27 (unofficial)
[S58] Neural Rendering: Graphics Learned From Images, https://www.ultralytics.com/glossary/neural-rendering, fetched 2026-10-27
[S59] Dynamic View Synthesis From Small Camera Motion Videos, https://doi.org/10.1109/tvcg.2025.3565642, fetched 2026-10-27
[S60] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S61] Neural radiance fields (NeRF), https://www.ultralytics.com/glossary/neural-radiance-fields-nerf, fetched 2026-10-28 (unofficial)
[S62] Generalizing Neural Radiance Fields - BAIR Commons, https://bcommons.berkeley.edu/generalizing-neural-radiance-fields, fetched 2026-10-28 (unofficial)
[S63] Taichi NeRF (Part 1): Develop and Deploy Instant NGP without writing CUDA | Taichi Docs, https://docs.taichi-lang.org/blog/taichi-instant-ngp, fetched 2026-10-29 (unofficial)
[S64] A Visual Exploration of Neural Radiance Fields, https://djrhails.github.io/post--radiance-fields/, fetched 2026-10-29 (unofficial)
[S65] FlipNeRF: Flipped Reflection Rays for Few-shot Novel View Synthesis, https://doi.org/10.1109/iccv51070.2023.02092, fetched 2026-10-29
[S66] SCADE: NeRFs from Space Carving with Ambiguity-Aware Depth Estimates, https://doi.org/10.1109/cvpr52729.2023.01585, fetched 2026-10-29
[S67] HyperNeRFGAN: Hypernetwork approach to 3D NeRF GAN, https://doi.org/10.48550/arxiv.2301.11631, fetched 2026-10-29 (unofficial)
[S68] Neural Radiance Fields in der Fabrikplanung/On the applicability of Neural Radiance Fields for virtual model reconstruction in factory planning, https://doi.org/10.37544/1436-4980-2023-06-11, fetched 2026-10-29
[S69] Methods and Strategies for Improving the Novel View Synthesis Quality of Neural Radiation Field, https://doi.org/10.1109/access.2024.3382997, fetched 2026-10-30
[S70] Reference-guided Controllable Inpainting of Neural Radiance Fields, https://doi.org/10.1109/ICCV51070.2023.01633, fetched 2026-10-29
[S71] DoubleField: Bridging the Neural Surface and Radiance Fields for High-fidelity Human Reconstruction and Rendering, https://doi.org/10.1109/cvpr52688.2022.01541, fetched 2026-10-29
[S72] LiDAR4D: Dynamic Neural Fields for Novel Space-Time View LiDAR Synthesis, https://doi.org/10.1109/cvpr52733.2024.00492, fetched 2026-10-30
[S73] Vision through Obstacles—3D Geometric Reconstruction and Evaluation of Neural Radiance Fields (NeRFs), https://doi.org/10.3390/rs16071188, fetched 2026-10-30
[S74] Conditional-Flow NeRF: Accurate 3D Modelling with Reliable Uncertainty Quantification, https://doi.org/10.1007/978-3-031-20062-5_31, fetched 2026-10-30
[S75] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
[S76] ニューラル放射輝度場 NeRF 入門, https://zenn.dev/abist_inno/articles/353f36119d6b39, fetched 2026-10-30 (unofficial)
[S77] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31

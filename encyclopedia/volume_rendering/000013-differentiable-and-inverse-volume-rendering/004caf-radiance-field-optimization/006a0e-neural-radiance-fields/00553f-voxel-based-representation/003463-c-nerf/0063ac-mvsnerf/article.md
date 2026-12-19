# MVSNeRF

Also called: MVS-NeRF, MVSNeRF: Fast Generalizable Radiance Field Reconstruction from Multi-View Stereo

## Overview
MVSNeRF is a generalizable neural rendering method that reconstructs a neural radiance field from a sparse set of input views (typically three) using fast network inference, without requiring per-scene optimization [S1]. It solves the problem of view synthesis from few images by combining deep multi-view stereo (MVS) techniques with physically based volume rendering [S1]. Unlike its sibling [C-NeRF](7275-c-nerf.md), which uses a 3D CNN on a fixed voxel grid, MVSNeRF constructs a plane-swept cost volume in the reference view's frustum to explicitly encode geometry-aware scene reasoning before regressing the radiance field [S1]. This approach significantly outperforms concurrent generalizable methods like [PixelNeRF](link) and [IBRNet](link) in both rendering quality and depth accuracy [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $M$ input images $I_i$ (typically $M=3$) and their known camera parameters $\Phi_i = [K_i, R_i, t_i]$ [S1].
*   **Outputs:** A neural radiance field modeled by a function mapping a 3D location $x$ and viewing direction $d$ to volume density $\sigma$ and radiance $r$ [S1].

**Data Structures:**
1.  **2D Feature Maps ($F_i$):** Extracted from input images. Layout: $F_i \in \mathbb{R}^{H_i/4 \times W_i/4 \times C}$, where $C=32$ [S1].
2.  **Cost Volume ($P$):** Constructed at the reference view ($i=1$). Layout: A 3D tensor representing warped features across $D$ depth hypotheses. $D=128$ depth planes uniformly sampled from near to far [S1].
3.  **Neural Encoding Volume ($S$):** The output of the 3D CNN. Layout: $S \in \mathbb{R}^{H_{enc} \times W_{enc} \times D_{enc} \times C}$, where $C=32$ [S1].
4.  **MLP Decoder:** A 6-layer Multi-Layer Perceptron [S1].

**Steps:**

1.  **Feature Extraction:**
    Extract 2D neural features from each input image $I_i$ using a deep 2D CNN $T$ [S1]:
    $$ F_i = T(I_i) $$
    where $I_i \in \mathbb{R}^{H_i \times W_i \times 3}$ and $F_i \in \mathbb{R}^{H_i/4 \times W_i/4 \times C}$ [S1].

2.  **Cost Volume Construction:**
    Warp the 2D feature maps $F_i$ from all input views $i$ onto the reference view's ($i=1$) frustum using homographic warping at $D$ depth hypotheses $z$ [S1].
    
    The homographic warping matrix from view $i$ to the reference view at depth $z$ is:
    $$ H_i(z) = K_i \left( R_i R_1^T + \frac{(t_1 - t_i) n_1^T}{z} \right) K_1^{-1} $$
    where $K$ is the intrinsic matrix, $R$ and $t$ are rotation and translation, and $n_1$ is the normal of the reference plane (assumed to be the reference view's plane) [S1].
    
    The warped feature map at pixel $(u,v)$ and depth $z$ is:
    $$ F_{i,z}(u,v) = F_i(H_i(z)[u,v,1]^T) $$
    The cost volume $P$ is formed by stacking these warped features for all $i$ and all $D$ depth planes [S1].

3.  **Neural Encoding Volume Reconstruction:**
    Process the cost volume $P$ using a 3D CNN $B$ (a 3D UNet with downsampling, upsampling, and skip connections) to produce the neural encoding volume $S$ [S1]:
    $$ S = B(P) $$
    $S$ contains per-voxel features encoding local scene geometry and appearance [S1].

4.  **Radiance Field Regression (Inference):**
    For a query point $x$ (in NDC space of the reference view) and viewing direction $d$ (unit vector in reference view coordinates):
    a. Interpolate the neural feature $f$ from $S$ using trilinear interpolation: $f = S(x)$ [S1].
    b. Apply positional encoding to $x$ and $d$ [S1].
    c. Concatenate the interpolated feature $f$ with the pixel colors from the $M$ input views. The color input is a $3M$-channel vector containing the colors of the voxel centers projected from the $M$ views [S1].
    d. Pass the concatenated vector through the MLP decoder $A$ to predict density $\sigma$ and radiance $r$ [S1]:
    $$ [\sigma, r] = A(x, d, f, \text{colors}) $$

5.  **Differentiable Volume Rendering:**
    Render novel views by marching rays from the target camera. For each ray, sample $N=128$ shading points [S1]. Compute the color $c_t$ for a pixel using alpha compositing [S1]:
    $$ c_t = \sum_{k=1}^{N} \tau_k (1 - \sigma_k) r_k $$
    where transmittance $\tau_k = \prod_{j=1}^{k-1} (1 - \sigma_j)$ [S1].

6.  **Training (Across-Scene):**
    Train the network end-to-end using a rendering loss (e.g., MSE) on novel viewpoints [S1].
    *   **Optimizer:** Adam [S1].
    *   **Learning Rate:** $5 \times 10^{-4}$ [S1].
    *   **Batch Size:** 1024 pixels sampled from one novel viewpoint [S1].
    *   **Hardware:** Single RTX 2080 Ti GPU [S1].

7.  **Per-Scene Fine-Tuning (Optional):**
    When dense images are available, the encoding volume $S$ and MLP $A$ can be fine-tuned for faster convergence [S1].
    a. Append per-view colors of voxel centers as additional trainable channels to $S$ [S1].
    b. Fine-tune $S$ and $A$ using dense input images [S1].
    c. **Duration:** 15 minutes (10,000 iterations) [S1].
    d. This process removes the dependency on the original $M$ input images for rendering [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MVSNeRF(nn.Module):
    def __init__(self, num_views=3, num_depth_hypotheses=128, feature_channels=32):
        super().__init__()
        # 2D CNN for feature extraction (simplified as a placeholder for T)
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, stride=2), # Downsample H/2, W/2
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, stride=2), # Downsample H/4, W/4
        )
        
        # 3D CNN for encoding volume (simplified as a placeholder for B)
        # Input: [B, num_views, num_depth, H/4, W/4, C]
        # Output: [B, num_depth, H_enc, W_enc, C]
        self.encoding_cnn = nn.Sequential(
            nn.Conv3d(feature_channels, feature_channels, 3, padding=1),
            nn.ReLU(),
            # ... 3D UNet structure ...
            nn.Conv3d(feature_channels, feature_channels, 3, padding=1),
        )
        
        # MLP Decoder (simplified as a placeholder for A)
        # Input: pos_enc(x) + dir_enc(d) + feature_f + colors (3*num_views)
        self.mlp = nn.Sequential(
            nn.Linear(2 * 15 + feature_channels + 3 * num_views, 256), # 15 dims per pos/dir enc
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 4), # sigma, r, g, b
        )
        
        self.num_views = num_views
        self.num_depth = num_depth_hypotheses
        self.feature_channels = feature_channels

    def extract_features(self, images):
        # images: [B, num_views, 3, H, W]
        B, M, C, H, W = images.shape
        features = []
        for i in range(M):
            feat = self.feature_extractor(images[:, i]) # [B, C, H/4, W/4]
            features.append(feat)
        return torch.stack(features, dim=1) # [B, M, C, H/4, W/4]

    def build_cost_volume(self, features, camera_params):
        # features: [B, M, C, H/4, W/4]
        # camera_params: list of dicts with K, R, t for each view
        B, M, C, H_f, W_f = features.shape
        ref_feat = features[:, 0] # [B, C, H_f, W_f]
        
        # Initialize cost volume [B, M, num_depth, H_f, W_f]
        cost_vol = torch.zeros(B, M, self.num_depth, H_f, W_f, device=features.device)
        
        for i in range(M):
            if i == 0:
                cost_vol[:, i] = ref_feat.unsqueeze(2).repeat(1, 1, self.num_depth, 1, 1)
                continue
            
            K_i = camera_params[i]['K']
            R_i = camera_params[i]['R']
            t_i = camera_params[i]['t']
            K_1 = camera_params[0]['K']
            R_1 = camera_params[0]['R']
            t_1 = camera_params[0]['t']
            
            # Compute homography for each depth plane
            # H_i(z) = K_i * (R_i * R_1^T + (t_1 - t_i) * n_1^T / z) * K_1^-1
            # Note: n_1 is assumed to be [0,0,1]^T for the reference plane z=0 in NDC or similar
            # Simplified warping logic for implementation
            
            for d in range(self.num_depth):
                # Depth z depends on hypothesis index d
                z = get_depth_z(d, self.num_depth) 
                # Calculate H_i(z)
                H = calculate_homography(K_i, R_i, t_i, K_1, R_1, t_1, z)
                # Warp features
                warped = warp_features(ref_feat, H) # Placeholder for actual warping
                cost_vol[:, i, d] = warped
                
        return cost_vol

    def forward(self, images, camera_params, query_points, query_directions):
        # 1. Extract Features
        features = self.extract_features(images) # [B, M, C, H/4, W/4]
        
        # 2. Build Cost Volume
        cost_vol = self.build_cost_volume(features, camera_params) # [B, M, D, H/4, W/4]
        
        # 3. Encode Volume
        # Reshape cost_vol to [B*M, D, H/4, W/4, C] for 3D CNN if needed, 
        # or keep as [B, M, D, H/4, W/4] and adjust conv layers.
        # Assuming B is batch size, we process each scene.
        # S = B(P)
        encoding_vol = self.encoding_cnn(cost_vol) # [B, D, H_enc, W_enc, C]
        
        # 4. Query Radiance Field
        # Interpolate features from encoding_vol at query_points
        # query_points must be in NDC space of reference view
        features_at_points = trilinear_interpolate(encoding_vol, query_points) # [B, N, C]
        
        # Get colors from input images at projected voxel centers
        # This step requires projecting query_points to each input view and sampling colors
        colors = get_pixel_colors_from_views(query_points, camera_params, images) # [B, N, 3*M]
        
        # Positional Encoding
        pos_enc = positional_encoding(query_points) # [B, N, 15]
        dir_enc = positional_encoding(query_directions) # [B, N, 15]
        
        # Concatenate
        input_vec = torch.cat([pos_enc, dir_enc, features_at_points, colors], dim=-1)
        
        # MLP
        output = self.mlp(input_vec) # [B, N, 4]
        sigma = output[..., 0]
        rgb = output[..., 1:]
        
        return sigma, rgb

    def render(self, rays_o, rays_d, sigma, rgb, num_samples=128):
        # Differentiable volume rendering
        # rays_o: [B, N_pixels, 3]
        # rays_d: [B, N_pixels, 3]
        # Sample points along rays
        t_vals = torch.linspace(0., 1., num_samples)
        z_vals = rays_o + rays_d * t_vals # [B, N_pixels, num_samples, 3]
        
        # Query network for sigma and rgb at z_vals
        # (Assuming network is called with z_vals and rays_d)
        sigma_all, rgb_all = self(z_vals, rays_d) # Simplified call
        
        # Alpha compositing
        # ... standard NeRF rendering loop ...
        pass
```

## Subtopics

### [Local Sparse Volume Reconstruction](7514-local-sparse-volume-reconstruction.md)
Local Sparse Volume Reconstruction regresses a local neural volume $V_t$ for each input frame $t$ using its image $I_t$ and $K-1$ neighboring images. It solves per-frame radiance field estimation by aggregating multi-view features in a canonical world coordinate frame, ensuring alignment with a global volume for large-scale reconstruction. Unlike MVSNeRF, which builds perspective frustum volumes for small-baseline rendering, this method constructs volumes directly in canonical space to facilitate global fusion.

### Voxel-Aligned Feature Extraction and Radiance Field Query
This variant passes the weighted pooled final feature vector $f_{img}$, the 3D feature voxel $f_{voxel}$, and positional encodings $\gamma_x(x)$ and $\gamma_g(g)$ through an MLP network $\phi$ to obtain RGB color $c$ and volume density $\sigma$ [S5]. The formula is $[c, \sigma] = \phi(f_{img}, f_{voxel}, \gamma_x(x), \gamma_g(g))$ [S5]. The position encoding functions $\gamma_x$ and $\gamma_g$ aid the network's ability to recover high-frequency depth information [S5].

## Operating characteristics
*   **Time Complexity:** Inference is fast as it uses a feedforward model to learn data priors, accelerating convergence compared to per-scene optimization [S4, unofficial]. Fine-tuning takes only 15 minutes (10,000 iterations) compared to NeRF's 10.2 hours [S1].
*   **Memory Complexity:** Requires storing the 3D cost volume and neural encoding volume. The encoding volume resolution is limited by the 2D feature downsampling ($H/4 \times W/4$), which can be memory efficient but limits high-frequency detail [S1].
*   **Performance:**
    *   **Synthetic Data (NeRF):** PSNR 23.62, SSIM 0.897, LPIPS 0.176 (no fine-tuning) [S1].
    *   **Real Data (DTU):** PSNR 26.63, SSIM 0.931, LPIPS 0.168 (no fine-tuning) [S1].
    *   **With Fine-Tuning (15 min):** PSNR 27.07 (Synthetic), 28.50 (DTU) [S1].
    *   **Depth Accuracy (DTU):** Abs err 0.023/0.035, Acc (0.01) 0.746/0.717 [S1].
*   **Strengths:** Generalizes across scenes (even indoor scenes different from training data); fast inference; high depth accuracy comparable to supervised MVS methods; fast fine-tuning [S1].
*   **Limitations:** Low resolution of the neural encoding volume makes high-frequency appearance regression challenging without additional pixel color input [S1]. Performance on forward-facing scenes is lower than on object-centric scenes [S1].

## Background
MVSNeRF was introduced in 2021 by Anpei Chen et al. at UCSD (during a remote internship) and published at ICCV 2021 [S1]. It combines deep multi-view stereo (MVS) techniques with neural radiance fields to achieve generalizable view synthesis from few images [S1]. It was trained on the DTU dataset (88 training, 16 testing scenes) and tested on Synthetic NeRF and Forward-Facing datasets [S1]. The method addresses the limitation of NeRF, which requires expensive per-scene optimization, by learning a generic network that can reconstruct radiance fields from only three nearby input views [S1].

## Sources
[S1] MVSNeRF: Fast Generalizable Radiance Field Reconstruction from Multi-View Stereo, https://doi.org/10.1109/iccv48922.2021.01386, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S4] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
[S5] Multi-View Stereo Network Based on Attention Mechanism and Neural Volume Rendering, https://doi.org/10.3390/electronics12224603, fetched 2026-10-26

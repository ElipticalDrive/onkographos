# Multi-View Feature Encoder
## Overview
The Multi-View Feature Encoder aggregates information from $K$ input images to create a compact volumetric representation that encodes both appearance and geometry for subsequent radiance field prediction [S1]. It solves the problem of multi-view inconsistency and information loss by extracting features via a weight-sharing 2D CNN, quantifying consistency through pairwise cosine similarities, and aggregating these features using learned visibility-aware weights [S1]. It sets itself apart from standard feature extractors by explicitly modeling multi-view geometric cues via cosine similarity and using a window-based sampling strategy to mitigate resolution loss from downsampling [S1].

## How it works
**Inputs:** $K$ input images $\{I_k\}_{k=1}^K$ [S1].
**Outputs:** A target volume $z \in \mathbb{R}^{\frac{H}{8} \times \frac{W}{8} \times D \times C}$, where $H \times W$ is the image resolution, $D$ is the depth dimension, and $C$ is the channel dimension [S1].

**Data Structures:**
1.  **Feature Maps:** Extracted at 1/8 resolution [S1].
2.  **Cosine Similarity Matrix:** Aggregated scalar $\hat{s}$ per 3D point [S1].
3.  **Aggregated Vectors:** $\hat{c}$ (color) and $\hat{f}$ (feature) per 3D point [S1].

**Steps:**

1.  **2D Feature Extraction:**
    Extract features $\{F_k\}_{k=1}^K$ from the input images using a weight-sharing 2D CNN [S1]. The CNN consists of 6 residual blocks [S1]. Every 2 residual blocks include a stride-2 convolutional layer, achieving 2× downsampling. Features are obtained at 1/2, 1/4, and 1/8 resolutions [S1].

2.  **Multi-View Transformer:**
    Feed the 1/8 resolution convolutional features into a joint multi-view Transformer to refine features at the 1/8 resolution [S1]. The Transformer is built on the GMFlow 2-view architecture, extended to $K \ge 2$ views [S1].

3.  **Window-Based Sampling:**
    For a 3D point projected to 2D coordinates on the source views, sample a $9 \times 9$ window centered at the projection from the feature maps of each view $k$ [S1]. This yields a color vector $\tilde{c}_k$ for each view, where $\tilde{c}_k$ is the concatenation of all colors within the window [S1]. Sample image features $f_i$ from the $K$ feature maps [S1].

4.  **Cosine Similarity Computation:**
    Compute pairwise cosine similarities to quantify multi-view consistency [S1].
    Normalize features to unit vectors and collect them into a matrix $F \in \mathbb{R}^{K \times M}$, where $M$ is the feature dimension [S1].
    Compute the matrix product $F F^T$. Extract the upper triangle of this product to obtain all $K(K-1)/2$ pairwise cosine similarities $\cos(f_i, f_j)$ for $i < j$ [S1].
    *Note: Group-wise cosine similarities may be used for improved expressiveness, following the same computation structure [S1].*

5.  **Aggregation of Similarities:**
    Compute the aggregated cosine similarity $\hat{s}$ using learned visibility weights $w_{ij}$ [S1]:
    $$
    \hat{s} = \sum_{i<j} w_{ij} \cos(f_i, f_j)
    $$
    where $i, j = 1, \dots, K$ [S1]. The weights $w_{ij}$ are normalized visibility weights learned from the entropy of the depth distribution on each ray [S1].

6.  **Aggregation of Colors and Features:**
    Compute aggregated color $\hat{c}$ and aggregated feature $\hat{f}$ using learned weights $w_i$ [S1]:
    $$
    \hat{c} = \sum_{i=1}^K w_i \tilde{c}_i, \quad \hat{f} = \sum_{i=1}^K w_i f_i
    $$
    The weights $w_i$ are normalized learned weights [S1]. A small MLP network predicts $w_i$ from the concatenation of the sampled features and the view direction difference between source and target views [S1].

7.  **Volume Projection:**
    Concatenate the aggregated cosine similarity $\hat{s}$, the aggregated color $\hat{c}$, and the aggregated feature $\hat{f}$ [S1]. Project this concatenation to a $C$-dimensional vector using a linear layer [S1]. This produces the target volume $z \in \mathbb{R}^{\frac{H}{8} \times \frac{W}{8} \times D \times C}$ for all 3D points [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU()
    def forward(self, x):
        return x + self.relu(self.conv2(self.relu(self.conv1(x))))

class MultiViewFeatureEncoder(nn.Module):
    def __init__(self, K, feature_dim, volume_channels, num_res_blocks=6):
        super().__init__()
        self.K = K
        self.feature_dim = feature_dim
        self.volume_channels = volume_channels
        # 2D CNN: 6 residual blocks, stride-2 conv every 2 blocks [S1]
        self.cnn = self._build_cnn(feature_dim, num_res_blocks)
        # Joint multi-view Transformer (extends GMFlow 2-view architecture to K views) [G]
        # self.transformer = ... [G]
        # MLP to predict aggregation weights w_i [S1]
        self.weight_mlp = nn.Sequential(
            nn.Linear(feature_dim * 2 + 3, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        # Linear projection for final volume [S1]
        color_window_dim = 81 * 3
        self.projection = nn.Linear(1 + color_window_dim + feature_dim, volume_channels)

    def _build_cnn(self, out_dim, num_blocks):
        layers = [nn.Conv2d(3, 64, 7, padding=3), nn.ReLU()]
        current_dim = 64
        for i in range(num_blocks):
            layers.append(ResBlock(current_dim))
            if (i + 1) % 2 == 0:
                layers.append(nn.Conv2d(current_dim, current_dim * 2, 3, stride=2, padding=1))
                layers.append(nn.ReLU())
                current_dim *= 2
        layers.append(nn.Conv2d(current_dim, out_dim, 1))
        return nn.Sequential(*layers)

    def forward(self, images, projections, view_dirs, w_ij):
        # images: (B, K, 3, H, W)
        # projections: (B, D, 2) 2D coordinates for D 3D points
        # view_dirs: (B, K, 3) view direction vectors
        # w_ij: (B, K*(K-1)/2, D) normalized visibility weights
        B, K, C_in, H, W = images.shape
        D = projections.shape[1]

        # Step 1: Weight-sharing 2D CNN
        images_flat = images.view(B * K, C_in, H, W)
        features_raw = self.cnn(images_flat) # (B*K, feature_dim, H/8, W/8)
        features_raw = features_raw.view(B, K, -1, H//8, W//8)

        # Step 2: Joint Multi-View Transformer
        # features_tf = self.transformer(features_raw) # [G]
        features_tf = features_raw # Placeholder for transformer [G]

        # Step 3: Window-based sampling (9x9 for colors, center for features)
        proj_norm = projections * 2.0 - 1.0 # (B, D, 2) in [-1, 1]
        
        # Sample 9x9 window for colors
        offsets = torch.arange(-4, 5).float()
        grid_x, grid_y = torch.meshgrid(offsets, offsets, indexing='ij')
        window_offsets = torch.stack([grid_x, grid_y], dim=-1).view(81, 2) # (81, 2)
        proj_window = proj_norm.unsqueeze(2).unsqueeze(3) + window_offsets.view(1, 1, 1, 81, 2) # (B, D, 1, 81, 2)
        proj_window = proj_window.permute(0, 1, 3, 2, 4).reshape(B * D * 81, 2)
        
        images_down = F.interpolate(images, scale_factor=0.125, mode='bilinear') # (B, K, 3, H/8, W/8)
        images_2d = images_down.permute(0, 1, 3, 4, 2).reshape(B * K, 3, H//8, W//8)
        colors_sampled = F.grid_sample(images_2d, proj_window, padding_mode='zeros', align_corners=True) # (B*K, 3, D*81)
        colors_sampled = colors_sampled.view(B, K, 3, D, 81).permute(0, 1, 3, 4, 2).reshape(B, K, D, 81*3)
        c_tilde = colors_sampled.permute(0, 1, 3, 2) # (B, K, 81*3, D)

        # Sample center point for features
        proj_center = proj_norm.unsqueeze(1).expand(-1, K, -1, -1) # (B, K, D, 2)
        features_2d = features_tf.permute(0, 1, 3, 4, 2).reshape(B * K, -1, H//8, W//8)
        features_sampled = F.grid_sample(features_2d, proj_center, padding_mode='zeros', align_corners=True) # (B*K, feat, D)
        features_sampled = features_sampled.view(B, K, -1, D) # (B, K, feature_dim, D)

        # Step 4 & 5: Cosine Similarity
        features_norm = F.normalize(features_sampled, p=2, dim=2) # (B, K, M, D)
        # Compute pairwise cosine similarities: (B, K, D) x (B, K, D)^T -> (B, K, K, D)
        sim_matrix = torch.einsum('bkmd,bknd->bknd', features_norm, features_norm)
        # Extract upper triangle (i < j)
        idx_i, idx_j = torch.triu_indices(K, K, offset=1)
        sim_upper = sim_matrix[:, idx_i, idx_j, :] # (B, K*(K-1)/2, D)
        # Aggregated similarity ŝ = Σ w_ij cos(f_i, f_j)
        s_hat = torch.sum(w_ij.unsqueeze(1) * sim_upper, dim=2, keepdim=True) # (B, 1, D)

        # Step 6: Aggregation of Colors and Features
        # Predict weights w_i using MLP [S1]
        view_diff = view_dirs.unsqueeze(2).expand(-1, -1, features_sampled.shape[2], -1) # (B, K, M, 3)
        mlp_input = torch.cat([features_sampled, view_diff], dim=3) # (B, K, M, 6)
        mlp_input_flat = mlp_input.view(-1, mlp_input.size(-1)) # (B*K*M, 6)
        w_i_raw = self.weight_mlp(mlp_input_flat).view(B, K, -1, 1) # (B, K, M, 1)
        w_i = F.softmax(w_i_raw.squeeze(3), dim=1) # (B, K, D)

        c_hat = torch.sum(w_i.unsqueeze(2) * c_tilde, dim=1) # (B, 81*3, D)
        f_hat = torch.sum(w_i.unsqueeze(2) * features_sampled, dim=1) # (B, feature_dim, D)

        # Step 7: Volume Projection
        concat_vec = torch.cat([s_hat, c_hat, f_hat], dim=1) # (B, 1 + 81*3 + feature_dim, D)
        volume = self.projection(concat_vec.permute(0, 2, 1)).permute(0, 2, 1) # (B, D, volume_channels)
        return volume
```

**Parameters:**
-   $K$: Number of input views.
-   $C$: Output channel dimension of the volume.
-   Window size: $9 \times 9$.
-   CNN: 6 residual blocks with stride-2 convolutions every 2 blocks [S1].

**Edge Cases:**
-   **Resolution Loss:** The 8× subsampling risks losing information. The $9 \times 9$ window sampling remedies this by capturing local context [S1].
-   **Small vs Large Baseline:** The method is designed to work on both small and large baseline input views by modeling 3D context [S1].

## Subtopics

### [3D Transformer Network Refinement](14648-3d-transformer-network-refinement.md)
The 3D Transformer Network Refinement (also known as the Point Transformer Network) is a module used to optimize the appearance and geometric attributes of selected 3D Gaussian Splatting (GS) tokens. It builds on [Multi-View Feature Encoder](13802-multi-view-feature-encoder.md) by processing encoded features through a hierarchical point transformer architecture. What sets it apart from global attention mechanisms is its use of local attention, which allows each Gaussian to refine its features based on spatial neighbors, preserving fine-grained structural details while preventing influence from distant, unrelated Gaussians.

### [Temporal Mutual Self Attention (TMSA)](20785-temporal-mutual-self-attention-tmsa.md)
Temporal Mutual Self Attention (TMSA) is a transformer module designed for feature alignment, fusion, and refinement across multi-view perspectives or adjacent video frames. It serves as the core component of the Video Restoration Transformer (VRT) network, addressing the problem of aggregating spatio-temporal information by bidirectionally aligning features from adjacent frames and extracting intra-frame context. Unlike standard self-attention which processes a single sequence, TMSA explicitly models inter-frame dependencies through Mutual Attention (MMA) while preserving intra-frame structure via Multi-Head Self-Attention (MSA).

## Operating characteristics
-   **Time Complexity:** The pairwise cosine similarity computation is optimized to a single matrix multiplication $F F^T$, making it efficient for parallelization [S1]. The MLP for weight prediction is small [S1].
-   **Memory Complexity:** The method uses a target volume at 1/8 resolution, which is more compact than full-resolution volumes [S1]. The channel dimension is reduced (e.g., from 128 to 16 in the fine stage) for efficiency [S1].
-   **Strengths:** Explicitly models multi-view geometric cues via cosine similarity. Window-based sampling mitigates resolution loss. Efficient aggregation using learned weights [S1].
-   **Limitations:** Requires $K$ input images. The method's performance depends on accurate depth distribution entropy for visibility weight learning [S1].

## Background
The Multi-View Feature Encoder is a key component of the MuRF (Multi-Baseline Radiance Fields) framework [S1]. It was introduced to aggregate essential information for learning feed-forward NeRF models, addressing the challenges of multi-view inconsistency and the need for geometric cues in radiance field prediction [S1]. The method builds upon GMFlow's 2-view Transformer architecture, extending it to handle $K$ views [S1].

## Sources
[S1] MuRF: Multi-Baseline Radiance Fields, https://doi.org/10.1109/cvpr52733.2024.01894, fetched 2026-10-27

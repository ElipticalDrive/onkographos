# MoCo-NeRF

Also called: Motion-Oriented Compositional Neural Radiance Fields

## Overview
MoCo-NeRF is a framework for free-viewpoint rendering of dynamic human subjects from monocular videos that models non-rigid motions (e.g., cloth dynamics) as radiance residual fields rather than spatial offsets [S1]. It decomposes the representation into a rigid branch learning a canonical T-pose radiance field via rigid skeletal transformations and a non-rigid branch optimizing pose-driven radiance residuals [S1]. Unlike offset-based strategies that suffer from high computational complexity and misaligned learning objectives, MoCo-NeRF reduces prediction range to the radiance space and establishes direct supervision from ground-truth pixel colors [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Monocular video frames of a human subject, camera poses, and skeletal joint positions $J$ for each frame.
*   **Outputs:** Rendered RGB images for novel viewpoints and poses.

**Data Structures:**
*   **Skeletal Weights Volume Decoder:** Optimizes canonical skinning weights $w^c_k$ for $K$ joints [S1].
*   **Multi-Hash Encoding (MHE):** A hash-based feature grid.
    *   **Single-Subject:** One global MHE $\psi_{hash}$ with 16 levels, feature dimension $H=2$ per level [S1].
    *   **Multi-Subject:** One global MHE $\psi_{hash}^G$ (4 levels, $H=2$) shared across subjects, and $N_s$ local MHEs $\{\psi_{hash}^i\}$ for subject-specific details [S1].
*   **Learnable Base Code:** $S \in \mathbb{R}^{64}$, randomly initialized [S1].
*   **Identity Codes:** $\{S_i\}_{i=1}^{N_s}$, learnable codes for multi-subject identification [S1].
*   **MLP Decoders:**
    *   $M_{rigid}$: Predicts rigid color and density [S1].
    *   $M_{nr}$: Predicts non-rigid color and density residuals [S1].
*   **Projection Matrices:** $W_p, W_Q, W_K, W_V$ for pose-embedded feature generation [S1].

**Numbered Steps:**

1.  **Canonical Point Transformation:**
    Transform an observed point $\mathbf{x}$ at time $t$ to a canonical point $\mathbf{x}_c$ using inverse linear blend skinning [S1]:
    $$ \mathbf{x}_c = \sum_{k=1}^K w^o_k (R_k \mathbf{x} + \mathbf{t}_k) $$
    where $R_k, \mathbf{t}_k$ are the rotation and translation of bone $k$, and $w^o_k$ are observation skinning weights computed as:
    $$ w^o_k = \frac{w^c_k(R_k \mathbf{x} + \mathbf{t}_k)}{\sum_{j=1}^K w^c_j(R_j \mathbf{x} + \mathbf{t}_j)} $$
    The canonical weights $w^c_k$ are optimized via an explicit volume decoder [S1].

2.  **Rigid Branch Feature Query:**
    Query multiresolution volumetric features $f_{\mathbf{x}_c}$ from the MHE $\psi_{hash}$:
    $$ f_{\mathbf{x}_c} = \psi_{hash}(\mathbf{x}_c) $$
    Slice the first half ($H$ dimensions) of $f_{\mathbf{x}_c}$ at each resolution level to compute $f^{:H}_{\mathbf{x}_c}$ [S1].

3.  **Rigid Radiance Prediction:**
    Predict rigid color $\mathbf{c}$ and density $\sigma$ using MLP $M_{rigid}$:
    $$ \mathbf{c}, \sigma = M_{rigid}(f^{:H}_{\mathbf{x}_c}) $$
    For multi-subject training, concatenate global features, sliced local features, and subject ID code $S_i$:
    $$ \mathbf{c}, \sigma = M_{rigid}(\psi_{hash}^G(\mathbf{x}_c) \oplus (\psi_{hash}^i(\mathbf{x}_c))^{:H} \oplus S_i) $$
    [S1].

4.  **Non-Rigid Feature Preparation:**
    Use the full feature $f_{\mathbf{x}_c}$ but freeze the first half representing canonical radiance. Denote the remaining optimized half as $f^*_{\mathbf{x}_c}$ [S1].

5.  **Pose-Embedded Implicit Feature Generation:**
    *   Apply sinusoidal positional encoding $\gamma$ to 23 joint positions $J$:
        $$ \gamma(\mathbf{j}_i) = [\mathbf{j}_i, \sin(2^0 \pi \mathbf{j}_i), \cos(2^0 \pi \mathbf{j}_i), \dots, \sin(2^{L-1} \pi \mathbf{j}_i), \cos(2^{L-1} \pi \mathbf{j}_i)] $$
        where $L=10$ frequency bands [S1].
    *   Project encoded joints $\gamma(J) \in \mathbb{R}^{23 \times 63}$ to raw pose-embedded code $\mathbf{P}_{raw}$:
        $$ \mathbf{P}_{raw} = W_p \cdot \gamma(J) $$
        [S1].
    *   Generate query $\mathbf{P}_q$ from base code $S$, and key $\mathbf{P}_k$, value $\mathbf{P}_v$ from $\mathbf{P}_{raw}$:
        $$ \mathbf{P}_q = W_Q \cdot S, \quad \mathbf{P}_k = W_K \cdot \mathbf{P}_{raw}, \quad \mathbf{P}_v = W_V \cdot \mathbf{P}_{raw} $$
        [S1].
    *   Compute final implicit feature $\mathbf{P}_{nr}$ using cross-attention:
        $$ \mathbf{P}_{nr} = \text{softmax}(\mathbf{P}_q \cdot \mathbf{P}_k^\top) \cdot \mathbf{P}_v $$
        [S1].

6.  **Non-Rigid Residual Prediction:**
    Predict color and density residuals $\Delta \mathbf{c}, \Delta \sigma$ using MLP $M_{nr}$ conditioned on $f^*_{\mathbf{x}_c}$ and $\mathbf{P}_{nr}$:
    $$ \Delta \mathbf{c}, \Delta \sigma = M_{nr}(f^*_{\mathbf{x}_c}; \mathbf{P}_{nr}) $$
    [S1].

7.  **Compositional Rendering:**
    For each ray $\mathbf{r}$, query $M$ samples. Compute final RGB $\mathbf{C}_{final}$ using stratified sampling and volume rendering with compositional density $(\sigma + \Delta \sigma)$ and color $(\mathbf{c} + \Delta \mathbf{c})$ [S1]:
    $$ \mathbf{C}_{final}(\mathbf{r}) = \sum_{m=1}^M T_m (1 - \exp(-(\sigma_m + \Delta \sigma_m)\delta_m)) (\mathbf{c}_m + \Delta \mathbf{c}_m) $$
    where transmittance $T_m = \exp(-\sum_{n=1}^{m-1} \sigma_n \delta_n)$ and $\delta_m$ is the adjacent distance from the $m$-th to the $(m+1)$-th sample [S1].

8.  **Rigid Rendering (for Loss):**
    Compute $\mathbf{C}_{rigid}$ from $(\mathbf{c}, \sigma)$ using the same volume rendering formula [S1].

**Parameters:**
*   $K$: Total number of joints (23) [S1].
*   $L$: Number of frequency bands in positional encoding ($L=10$) [S1].
*   $\lambda$: Hyperparameter for balancing rigid and final loss terms ($\lambda=0.2$) [S1].
*   Optimizer: Adam with betas $(0.9, 0.99)$ [S1].
*   Learning Rate: $5 \times 10^{-5}$ for skeletal weights volume decoder, $5 \times 10^{-3}$ for all other components [S1].
*   MHE Configuration: 16 levels, $H=2$ (global: 4 levels, $H=2$) [S1].
*   Sampling: 6 patches of size $32 \times 32$ per iteration, 256 samples per ray [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MoCoNeRF:
    def __init__(self, num_joints=23, num_freq_bands=10, num_mhe_levels=16, h_dim=2, num_subjects=1):
        self.num_joints = num_joints
        self.num_freq_bands = num_freq_bands
        self.num_mhe_levels = num_mhe_levels
        self.h_dim = h_dim
        
        # MHE: Simplified as a lookup table for demonstration
        # In practice, this is a hash grid
        self.mhe = HashGrid(num_levels=num_mhe_levels, h_dim=h_dim)
        
        # Rigid Decoder
        self.m_rigid = MLPDecoder(in_dim=h_dim)
        
        # Non-Rigid Decoder
        self.m_nr = MLPDecoder(in_dim=h_dim * 2) # Takes full feature + Pnr
        
        # Pose-Embedded Feature Generation
        self.s = nn.Parameter(torch.randn(64)) # Learnable base code
        self.w_p = nn.Linear(num_joints * (1 + 2 * num_freq_bands), 64) # Projection to raw pose code
        self.w_q = nn.Linear(64, 64)
        self.w_k = nn.Linear(64, 64)
        self.w_v = nn.Linear(64, 64)
        
        # Skeletal Weights Decoder (Simplified)
        self.skeletal_decoder = VolumeDecoder()

    def sinusoidal_encoding(self, joints):
        # joints: (batch, num_joints, 3)
        # Output: (batch, num_joints, 1 + 2 * num_freq_bands)
        freq_bands = torch.linspace(0, self.num_freq_bands - 1, self.num_freq_bands).to(joints.device)
        scales = 2 ** (freq_bands * torch.pi)
        
        # Expand joints to (batch, num_joints, 1, 3) and scales to (1, 1, num_freq_bands, 1)
        # Result: (batch, num_joints, num_freq_bands, 3)
        scaled_joints = joints.unsqueeze(2) * scales.unsqueeze(0).unsqueeze(0)
        
        sin_vals = torch.sin(scaled_joints)
        cos_vals = torch.cos(scaled_joints)
        
        # Concatenate original joints, sin, cos
        # (batch, num_joints, 1, 3) + (batch, num_joints, num_freq_bands, 3) + ...
        # Flatten last dim: (batch, num_joints, 1 + 2 * num_freq_bands)
        encoded = torch.cat([joints, sin_vals.flatten(start_dim=2), cos_vals.flatten(start_dim=2)], dim=2)
        return encoded

    def generate_pose_implicit_feature(self, joints):
        # joints: (batch, num_joints, 3)
        encoded_joints = self.sinusoidal_encoding(joints) # (batch, num_joints, 63)
        p_raw = self.w_p(encoded_joints) # (batch, num_joints, 64)
        
        s = self.s.unsqueeze(0).unsqueeze(0) # (1, 1, 64)
        p_q = self.w_q(s) # (1, 1, 64)
        p_k = self.w_k(p_raw) # (batch, num_joints, 64)
        p_v = self.w_v(p_raw) # (batch, num_joints, 64)
        
        # Cross-attention
        # p_q: (1, 1, 64), p_k: (batch, num_joints, 64)
        # attn: (1, num_joints)
        attn = F.softmax(torch.matmul(p_q, p_k.transpose(1, 2)), dim=2) # (1, 1, num_joints)
        
        # P_nr: (1, 1, 64)
        p_nr = torch.matmul(attn, p_v).squeeze(0).squeeze(0) # (batch, 64) -> (1, 64) if batch=1
        return p_nr

    def forward(self, x, joints, subject_id=None):
        # x: (num_samples, 3)
        # joints: (batch, num_joints, 3)
        
        # 1. Canonical Transformation
        # Simplified: Assume w_c is known or optimized separately
        # x_c = sum(w_k * (R_k * x + t_k))
        x_c = self.transform_to_canonical(x, joints) 
        
        # 2. Rigid Branch
        f_xc = self.mhe(x_c) # (num_samples, total_features)
        # Slice first half
        f_xc_rigid = f_xc[:, :self.h_dim] # (num_samples, h_dim)
        c_rigid, sigma_rigid = self.m_rigid(f_xc_rigid)
        
        # 3. Non-Rigid Branch
        # Use full feature but freeze first half
        # In practice, gradients for first half are blocked
        f_xc_nonrigid = f_xc.clone()
        f_xc_nonrigid.requires_grad = True
        # Freeze first half (simplified logic)
        with torch.no_grad():
            f_xc_nonrigid[:, :self.h_dim] = f_xc[:, :self.h_dim]
        
        p_nr = self.generate_pose_implicit_feature(joints) # (batch, 64)
        # Broadcast p_nr to num_samples if needed, or concatenate appropriately
        # Assuming p_nr is per-sample or batch-wise
        delta_c, delta_sigma = self.m_nr(torch.cat([f_xc_nonrigid, p_nr.unsqueeze(1).expand(-1, f_xc_nonrigid.size(0), -1)], dim=2))
        
        # 4. Compositional Rendering
        sigma_final = sigma_rigid + delta_sigma
        c_final = c_rigid + delta_c
        
        return c_final, sigma_final, c_rigid, sigma_rigid

    def transform_to_canonical(self, x, joints):
        # Placeholder for inverse linear blend skinning
        # Returns x_c
        return x # Simplified

    def compute_loss(self, c_final, sigma_final, c_rigid, sigma_rigid, gt_image, gt_patch):
        # Volume rendering would happen here to get rendered patches
        # L_r = L_LPIPS(VGG(P_r), VGG(P_GT)) + L_MSE(P_r, P_GT)
        # L_f = L_LPIPS(VGG(P_f), VGG(P_GT)) + L_MSE(P_f, P_GT) + L_SSIM(P_f, P_GT)
        # L_o = lambda * L_r + (1 - lambda) * L_f
        pass
```

**Edge Cases and Pitfalls:**
*   **Spatial Offset Misalignment:** Avoid modeling non-rigid motions as spatial offsets, as they span an unbounded range and are unique for every 3D point, leading to high complexity and misaligned learning objectives [S1].
*   **Precision:** The freezing of the first half of the feature vector in the non-rigid branch is critical for coherent residual learning [S1].

## Subtopics

### Dynamic and Articulated Scene Modeling
The parent framework that provides the core challenge of mapping 3D points to canonical representations or predicting deformation properties. MoCo-NeRF uses explicit deformation via skeletal transformations [18219-dynamic-and-articulated-scene-modeling.md].

### Neural Scene Graphs
A sibling method that models scenes as graphs of objects and relationships, potentially offering different scalability and compositional properties [17706-neural-scene-graphs.md].

### A-NeRF
A sibling method for articulated humans, often using SMPL models for deformation constraints [18108-a-nerf.md].

### Pixel-aligned Volumetric Avatars (PVA)
A sibling method that uses pixel-aligned features for dynamic human rendering [18139-pixel-aligned-volumetric-avatars-pva.md].

### SelfNeRF
A sibling method for self-supervised dynamic scene modeling [18160-selfnerf.md].

### CLA-NeRF
A sibling method for clothed human avatar learning [20285-cla-nerf.md].

### Object-Centric Voxelization for Dynamic Scenes
A sibling method using voxelization for dynamic scenes [20318-object-centric-voxelization-for-dynamic-scenes.md].

### MI-NeRF
A sibling method for multi-instance NeRF [21740-mi-nerf.md].

## Operating characteristics
*   **Time Complexity:** Training is significantly faster than offset-based methods. Single-subject training takes 1–2 hours on an RTX 3090, compared to 38.9 hours for HumanNeRF [S1]. Multi-subject training (6 subjects) takes ~2 hours, compared to ~123 hours for NHP [S1].
*   **Memory Complexity:** Uses a single MHE for single-subject, or global + local MHEs for multi-subject. The MHE configuration is 16 levels with $H=2$ [S1].
*   **Performance:** Achieves state-of-the-art PSNR, SSIM, and LPIPS* on ZJU-MoCap and MonoCap datasets [S1]. Single-subject PSNR: 31.06, SSIM: 0.9734, LPIPS*: 28.83 [S1]. Multi-subject PSNR: 31.97, SSIM: 0.9781, LPIPS*: 24.54 [S1].
*   **Strengths:** Direct color supervision for non-rigid residuals, reduced learning complexity, efficient multi-subject training [S1].
*   **Limitations:** Relies on accurate skeletal joint positions [S1].

## Background
MoCo-NeRF was proposed by J. Kim et al. in 2024 [S1]. It addresses the limitations of spatial offset-based methods for dynamic human rendering, which suffer from high computational complexity and misaligned learning objectives [S1]. The method was evaluated on the ZJU-MoCap and MonoCap datasets [S1].

## Sources
[S1] Motion-Oriented Compositional Neural Radiance Fields for Monocular Dynamic Human Modeling, https://doi.org/10.1007/978-3-031-72933-1_27, fetched 2026-10-30

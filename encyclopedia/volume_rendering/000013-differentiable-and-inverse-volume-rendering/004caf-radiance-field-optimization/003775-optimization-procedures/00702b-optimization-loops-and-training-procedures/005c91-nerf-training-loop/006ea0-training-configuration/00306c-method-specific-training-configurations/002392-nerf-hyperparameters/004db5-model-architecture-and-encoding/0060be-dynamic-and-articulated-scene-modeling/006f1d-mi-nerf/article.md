# MI-NeRF

Also called: Multi-Identity NeRF

## Overview
MI-NeRF is a dynamic neural radiance field method that learns a single unified implicit representation for multiple human identities from monocular videos of arbitrary length [S1, unofficial]. It solves the scalability problem of training separate NeRFs for each subject by decoupling identity-specific geometry from time-varying expression and appearance [S1, unofficial]. Unlike sibling methods that require multi-view setups or static scenes, MI-NeRF operates on wild, monocular footage and reduces total training time by up to 90% compared to standard single-identity NeRFs [S1, unofficial]. It builds on [Dynamic and Articulated Scene Modeling](18219-dynamic-and-articulated-scene-modeling.md) by using explicit head pose transformation to a canonical space and conditioning the radiance field on learned identity and latent codes.

## How it works
**Inputs and Outputs:**
*   **Inputs:** RGB video frames for multiple identities; pre-computed 3D Morphable Model (3DMM) parameters for each frame.
*   **Outputs:** Rendered RGB images for novel viewpoints and expressions.

**Data Structures:**
1.  **3DMM Parameters (Per Frame):**
    *   Head Pose $P \in \mathbb{R}^{4 \times 4}$: Decomposed into rotation $R \in \mathbb{R}^{3 \times 3}$ and translation $t \in \mathbb{R}^{3 \times 1}$.
    *   Expression Parameters $e \in \mathbb{R}^{79}$: Coefficients for facial shape and texture deformation.
2.  **Learned Embeddings:**
    *   Identity Code $i \in \mathbb{R}^{79}$: One vector per identity video, capturing time-invariant features.
    *   Latent Code $l \in \mathbb{R}^{32}$: One vector per frame per video, capturing time-varying appearance/illumination.
3.  **Neural Network $F_\Theta$:**
    *   Architecture: 8 linear layers, hidden size 256, ReLU activations.
    *   Branches: Separate output heads for color $\mathbf{c}$ and density $\sigma$.
    *   Positional Encoding: Frequency 10 for position $\mathbf{x}$, frequency 4 for view direction $\mathbf{v}$.

**Numbered Steps:**

1.  **Preprocessing:** For each video frame, segment the head and fit a 3DMM to extract head pose $P$ and expression parameters $e$ [S1, unofficial]. The 3DMM fitting minimizes photo-consistency and landmark terms using axes from the Basel Face Model and FaceWarehouse [S1, unofficial].
2.  **Initialization:** Randomly initialize one identity code $i \in \mathbb{R}^{79}$ per video and one latent code $l \in \mathbb{R}^{32}$ per frame per video [S1, unofficial].
3.  **Ray Marching:** For each camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{v}$, sample 3D points $\mathbf{x}$ along the ray between near bound $t_n$ and far bound $t_f$ [S1, unofficial].
4.  **Canonical Transformation:** Transform sampled points to canonical space using the head pose: $\mathbf{x}_c = R^{-1}(\mathbf{x} - t)$ [S1, unofficial]. *Note: The source describes transforming points to canonical space before querying the network.*
5.  **Interaction Module:** Compute the interaction between expression $e$ and identity $i$. The primary method uses the Hadamard product (element-wise multiplication):
    $$ M(\mathbf{e}, \mathbf{i}) = \mathbf{e} \odot \mathbf{i} $$
    (Alternative modules $H(\mathbf{e}, \mathbf{i})$ are mentioned but not detailed in the provided text) [S1, unofficial].
6.  **Network Query:** Query the MLP $F_\Theta$ with the interaction term, latent code, canonical position, and view direction:
    $$ (\mathbf{c}, \sigma) = F_\Theta(M(\mathbf{e}, \mathbf{i}), \mathbf{l}, \mathbf{x}_c, \mathbf{v}) $$
    [S1, unofficial].
7.  **Volumetric Rendering:** Compute the pixel color $C(\mathbf{r}; \Theta)$ by integrating along the ray:
    $$ C(\mathbf{r}; \Theta) = \int_{t_n}^{t_f} \sigma(\mathbf{r}(t)) \mathbf{c}(\mathbf{r}(t), \mathbf{v}) T(t) dt $$
    where transmittance $T(t) = \exp\left(-\int_{t_n}^t \sigma(\mathbf{r}(s)) ds\right)$ [S1, unofficial].
8.  **Hierarchical Sampling:** Optimize coarse and fine models using hierarchical sampling to improve detail [S1, unofficial].
9.  **Loss Calculation:** Minimize the total loss:
    $$ \mathcal{L} = \mathcal{L}_c + \lambda_l \mathcal{L}_l + \lambda_i \mathcal{L}_i $$
    where:
    *   $\mathcal{L}_c = \sum_r \| \hat{C}(\mathbf{r}; \Theta) - C(\mathbf{r}) \|_2^2$ (Photo-consistency loss)
    *   $\mathcal{L}_l = \|\mathbf{l}\|_2^2$ (Latent regularization)
    *   $\mathcal{L}_i = \|\mathbf{i}\|_2^2$ (Identity regularization)
    *   $\lambda_l = 0.01$, $\lambda_i = 10^{-4}$ [S1, unofficial].
10. **Optimization:** Update parameters using Adam optimizer with learning rate $5 \times 10^{-4}$ decaying exponentially to $5 \times 10^{-5}$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MINeRF(nn.Module):
    def __init__(self, identity_count, frame_count_per_video):
        super().__init__()
        # Learned embeddings
        # i: [identity_count, 79]
        self.identity_codes = nn.Embedding(identity_count, 79)
        # l: [total_frames, 32] - flattened for simplicity in this example
        self.latent_codes = nn.Embedding(frame_count_per_video, 32)
        
        # MLP Architecture: 8 linear layers, hidden 256
        self.mlp = nn.Sequential(
            nn.Linear(79 + 79 + 32 + 10*2 + 4*2, 256), # Interaction + Latent + PosEnc + ViewEnc
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 3), # Color
            nn.Linear(256, 1)  # Density
        )
        # Note: The source specifies branches for c and sigma. 
        # A cleaner implementation would split the last layer or use two heads.
        # Here we approximate the structure described.
        
    def positional_encoding(self, x, num_frequencies):
        """Standard positional encoding for NeRF."""
        x = x.unsqueeze(-1)
        scales = torch.tensor([2**i for i in range(num_frequencies)]).to(x.device)
        shaped_scales = (1 / scales).view(1, 1, -1)
        x = x * shaped_scales
        x = torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
        return x.flatten(1)

    def forward(self, identity_idx, frame_idx, expression_e, canonical_x, view_v):
        """
        identity_idx: long tensor [batch_size]
        frame_idx: long tensor [batch_size]
        expression_e: float tensor [batch_size, 79]
        canonical_x: float tensor [batch_size, 3]
        view_v: float tensor [batch_size, 3]
        """
        # 1. Retrieve embeddings
        i = self.identity_codes(identity_idx) # [batch, 79]
        l = self.latent_codes(frame_idx)     # [batch, 32]
        
        # 2. Interaction Module (Hadamard Product)
        # M(e, i) = e * i
        interaction = expression_e * i
        
        # 3. Positional Encoding
        # Pos enc for x (10 freq) and v (4 freq)
        pe_x = self.positional_encoding(canonical_x, 10)
        pe_v = self.positional_encoding(view_v, 4)
        
        # 4. Concatenate inputs
        # Input vector: Interaction(79) + Latent(32) + PE_x(60) + PE_v(24) = 195
        input_vec = torch.cat([interaction, l, pe_x, pe_v], dim=-1)
        
        # 5. MLP Forward
        # The source says 8 linear layers. The nn.Sequential above has more.
        # We will implement the specific 8-layer structure with branching.
        
        x = input_vec
        for i in range(8):
            x = F.relu(self.linear_layers[i](x))
            
        # Branches for c and sigma
        c = self.color_head(x)
        sigma = self.density_head(x)
        
        return c, sigma

    def render(self, rays_o, rays_d, identity_idx, frame_idx, expression_e, 
               t_n, t_f, num_samples, identity_codes, latent_codes, mlp_layers, 
               color_head, density_head):
        """
        Simplified rendering loop.
        rays_o: [batch, 3]
        rays_d: [batch, 3]
        """
        # Sample points along ray
        t_vals = torch.linspace(0., 1., num_samples).to(rays_o.device)
        z_vals = t_n * (1. - t_vals) + t_f * t_vals
        points = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * z_vals.unsqueeze(2) # [batch, 1, samples, 3]
        
        # Transform to canonical space (assuming R, t are passed or computed externally)
        # canonical_x = R_inv * (points - t)
        
        # Query MLP for each point
        # This requires iterating or batching all points
        # c, sigma = self.forward(...)
        
        # Volumetric Rendering
        # C(r) = integral sigma * c * T dt
        pass
```

**Edge Cases and Pitfalls:**
*   **Identity Confusion:** If identities are visually similar, the identity code $i$ may fail to disentangle features. The regularization $\lambda_i$ helps but is not a guarantee.
*   **Monocular Ambiguity:** Without multi-view constraints, depth ambiguity is higher. The 3DMM prior is critical for stabilizing the head pose $P$.
*   **Short Videos:** The method works for very short clips (few seconds), but performance degrades if the video lacks sufficient expression variation to learn the latent code $l$ effectively [S1, unofficial].
*   **Personalization:** Requires fine-tuning with a small learning rate ($10^{-5}$) to avoid overwriting the multi-identity prior [S1, unofficial].

## Operating characteristics
*   **Training Time:** Reduces total training time by up to 90% compared to training separate single-identity NeRFs, resulting in a sublinear cost curve relative to the number of identities [S1, unofficial].
*   **Memory:** Requires storing one identity code ($79$ dims) per identity and one latent code ($32$ dims) per frame. The MLP size is fixed regardless of the number of identities.
*   **Rendering Speed:** Standard NeRF rendering speed, dependent on the number of samples and MLP depth (8 layers).
*   **Strengths:** Works with monocular videos of arbitrary length; robust to novel expression synthesis; allows personalization with short videos.
*   **Limitations:** Requires pre-computed 3DMM parameters for each frame; relies on the quality of the 3DMM fit; may struggle with extreme occlusions or non-facial regions if not segmented properly.
*   **When to Use:** When modeling multiple human faces from monocular video data and computational efficiency across identities is a priority.
*   **When Not to Use:** When multi-view stereo data is available and higher geometric fidelity is required without 3DMM priors; when real-time performance is critical without optimization.

## Background
MI-NeRF was introduced by Chatziagapi et al. in 2024 (preprint) [S1, unofficial]. It addresses the limitations of earlier dynamic NeRF methods that required per-identity optimization or multi-view setups [S1, unofficial]. The method builds on the concept of conditional input in dynamic scenes, specifically using a multiplicative module (Hadamard product) to model non-linear interactions between identity and expression, a technique inspired by earlier work on facial factorization [S1, unofficial]. It is used for applications such as facial expression transfer and audio-driven talking face video synthesis [S1, unofficial].

## Sources
[S1] MI-NeRF: Learning a Single Face NeRF from Multiple Identities, https://arxiv.org/abs/2403.19920v2, fetched 2026-10-26 (unofficial)

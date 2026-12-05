# Perceptual Wrapper

Also called: Perceptual Wrapper for 3DGS, Perceptual Wrapper with Common Randomness

## Overview
The Perceptual Wrapper (PW) is a plug-and-play 2D module that enhances the rendered outputs of existing 3D Gaussian Splatting (3DGS) representations by synthesizing high-frequency texture details in a content- and view-dependent manner [S1, unofficial]. It addresses the limitation of standard 3DGS in rendering sharp textures, particularly under memory-constrained or rate-distortion-optimized (RDO) pipelines where blurriness is exacerbated [S1, unofficial]. Unlike methods that modify the 3D primitive densification or loss functions directly (e.g., Perceptual-GS), PW operates as a post-processing synthesis network in the image domain, conditioned on pseudo-random Gaussian noise and Plücker embeddings, and is trained using Wasserstein Distortion (WD) loss [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A base rendered image $I_{base}^{v_j} \in \mathbb{R}^{3 \times H \times W}$ from view $v_j$, a multi-scale pseudo-random Gaussian noise pyramid $C$, and per-pixel 6D Plücker embeddings $P^{v_j} \in \mathbb{R}^{6 \times H \times W}$ [S1, unofficial].
*   **Output:** A residual texture detail map $R^{v_j} \in \mathbb{R}^{3 \times H \times W}$, which is added to the base image to produce the final output $I_{final}^{v_j}$ [S1, unofficial].

**Data Structures:**
1.  **Base Rendered Image ($I_{base}^{v_j}$):** The standard 3DGS rendering result for view $v_j$ [S1, unofficial].
2.  **Noise Pyramid ($C$):** An 8-level spatial pyramid $C = \{C_i\}_{i=0}^7$ [S1, unofficial].
    *   Level $C_i \in \mathbb{R}^{\frac{H}{2^i} \times \frac{W}{2^i}}$ [S1, unofficial].
    *   $C_0$ has dimensions $H \times W$ [S1, unofficial].
    *   Values are sampled independently from a standard normal distribution $\mathcal{N}(0, 1)$ [S1, unofficial].
    *   The same fixed random seed is used for all views and between training/decoding (common randomness) [S1, unofficial].
3.  **Plücker Embeddings ($P^{v_j}$):** A 6-channel tensor where each pixel $(x,y)$ contains the vector $P(x,y) = (d, o \times d)$ [S1, unofficial].

**Synthesis Network Architecture:**
The network $f_\theta$ is lightweight, similar to the COOL-CHIC family [S1, unofficial]:
1.  Concatenate inputs: $I_{base}^{v_j}$, $C$ (upsampled to $H \times W$ via bilinear interpolation), and $P^{v_j}$ [S1, unofficial].
2.  Two $1 \times 1$ convolutional layers [S1, unofficial].
3.  Two $3 \times 3$ residual convolutional layers [S1, unofficial].
4.  Output: $R^{v_j}$ [S1, unofficial].

**Numbered Steps:**
1.  **Compute Plücker Embeddings:** For each pixel $(x,y)$ in the target view $v_j$, calculate the normalized viewing direction $d$ and the moment vector $o \times d$ [S1, unofficial].
2.  **Generate Noise Pyramid:** Using a fixed random seed, generate the 8-level noise pyramid $C$ [S1, unofficial].
3.  **Render Base Image:** Render the scene using the current 3DGS representation to obtain $I_{base}^{v_j}$ [S1, unofficial].
4.  **Upsample Noise:** Bilinearly upsample each level $C_i$ of the noise pyramid to the resolution $H \times W$ [S1, unofficial].
5.  **Synthesis Forward Pass:** Process the concatenated inputs through the synthesis network $f_\theta$ to generate the residual [S1, unofficial].
6.  **Reconstruct Final Image:** Add the residual to the base image [S1, unofficial].

**Formulas:**
*   **Plücker Embedding Calculation:** For a pixel at coordinates $(x, y)$, the 6D vector is $P(x, y) = (d, o \times d)$ [S1, unofficial]. The normalized viewing direction $d$ is calculated as:
    $$d = \frac{R K^{-1}[x,y,1]^T}{\|R K^{-1}[x,y, 1]^T\|} \in \mathbb{R}^3$$
    where $K \in \mathbb{R}^{3 \times 3}$ is the camera intrinsic matrix, $R \in \mathbb{R}^{3 \times 3}$ is the camera-to-world rotation matrix, and $o \in \mathbb{R}^3$ is the camera center in world coordinates [S1, unofficial].
*   **Synthesis Forward Pass:** For a specific view $v_j$, the residual details are generated as:
    $$R^{v_j} = f_\theta(\{I_{base}^{v_j}, C, P^{v_j}\}) \in \mathbb{R}^{3 \times H \times W}$$
    [S1, unofficial].
*   **Final Image Reconstruction:** The final output image is obtained by adding the residual signal to the base rendered image:
    $$I_{final}^{v_j} = I_{base}^{v_j} + R^{v_j}$$
    [S1, unofficial].
*   **Total Loss Function:** The loss function evaluated across training views is:
    $$\mathcal{L} = \mathcal{L}_{WD}(I_{final}^{v_j}, I_{gt}^{v_j}) + \mathcal{L}_{Reg} + \lambda \mathcal{L}_{rate}$$
    where the rate term $\mathcal{L}_{rate}$ is included only for Rate-Distortion (RD) optimized methods [S1, unofficial].

**Parameters:**
*   **Stage 1 Iterations:** 15,000 iterations [S1, unofficial].
*   **Noise Distribution:** Standard Normal $\mathcal{N}(0, 1)$ [S1, unofficial].
*   **Pyramid Levels:** 8 levels ($i=0$ to $7$) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Optimization Instability:** Directly optimizing the full pipeline with Wasserstein Distortion (WD) loss from the outset can destabilize 3DGS training, particularly when Gaussian densification/pruning are still evolving and the representation has not yet converged to a stable geometry [S1, unofficial].
*   **View Consistency:** The noise must be view-consistent (fixed across views) to ensure coherent texture synthesis for novel views [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_noise_pyramid(H, W, seed):
    """Generate 8-level spatial pyramid of Gaussian noise with a fixed seed."""
    C = []
    for i in range(8):
        h, w = H // (2**i), W // (2**i)
        C.append(torch.randn(h, w, generator=torch.Generator().manual_seed(seed)))
    return C

def upsample_noise_pyramid(C, H, W):
    """Bilinearly upsample all noise levels to target resolution."""
    return [torch.nn.functional.interpolate(c.unsqueeze(0), size=(H, W), mode='bilinear').squeeze(0) for c in C]

def compute_plucker_embeddings(K, R, o, H, W):
    """Compute 6D Plücker embeddings for each pixel."""
    # K: (3,3), R: (3,3), o: (3,)
    # Create grid of pixel coordinates
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    coords = torch.stack([x, y, torch.ones_like(x)], dim=-1).float()  # (H, W, 3)
    # Compute viewing direction d
    inv_K = torch.linalg.inv(K)
    d = torch.einsum('ij,hwj->hwi', inv_K, coords)  # (H, W, 3)
    d = torch.einsum('ij,hwj->hwi', R, d)          # (H, W, 3)
    d = d / torch.norm(d, dim=-1, keepdim=True)    # Normalize
    # Compute moment o x d
    moment = torch.linalg.cross(o, d)              # (H, W, 3)
    P = torch.cat([d, moment], dim=-1)             # (H, W, 6)
    return P.permute(2, 0, 1)                      # (6, H, W)

def perceptual_wrapper_forward(I_base, C_upsampled, P, f_theta):
    """Forward pass of the synthesis network."""
    # Concatenate along channel dimension: (3 + 8 + 6, H, W)
    inputs = torch.cat([I_base, C_upsampled, P], dim=0)
    R = f_theta(inputs)  # Residual (3, H, W)
    I_final = I_base + R
    return I_final, R

def train_perceptual_wrapper(3DGS_model, f_theta, training_views, gt_images, K, R, o, H, W, seed):
    """Two-stage training procedure."""
    C = generate_noise_pyramid(H, W, seed)
    C_up = upsample_noise_pyramid(C, H, W)
    
    # Stage 1: Warm-up (0 to 14,999 iterations)
    for iter in range(15000):
        optimizer_3dgs.zero_grad()
        I_base = render_3dgs(3DGS_model, training_views, K, R, o)
        loss = compute_3dgs_loss(I_base, gt_images) + L_Reg + lambda * L_rate
        loss.backward()
        optimizer_3dgs.step()
        
    # Stage 2: Joint Optimization (15,000+ iterations)
    for iter in range(15000, max_iterations):
        optimizer_3dgs.zero_grad()
        optimizer_net.zero_grad()
        I_base = render_3dgs(3DGS_model, training_views, K, R, o)
        P = compute_plucker_embeddings(K, R, o, H, W)
        I_final, _ = perceptual_wrapper_forward(I_base, C_up, P, f_theta)
        loss = compute_wd_loss(I_final, gt_images) + L_Reg + lambda * L_rate
        loss.backward()
        optimizer_3dgs.step()
        optimizer_net.step()
```

## Operating characteristics
*   **Time Complexity:** The synthesis network is lightweight (two $1\times1$ and two $3\times3$ conv layers), incurring negligible overhead to rendering speed [S1, unofficial].
*   **Memory Complexity:** Adds minimal memory overhead for the synthesis network weights and the noise pyramid (which is generated on-the-fly from a seed, requiring no storage of noise parameters) [S1, unofficial].
*   **Performance:** On the Mip-NeRF 360 dataset, the lowest-rate point achieved by PW attained an Elo score on par with the highest-rate point of baseline methods (CAT-3DGS Pro* and HAC++), corresponding to a 6x reduction in bit-rate at equivalent perceptual quality [S1, unofficial].
*   **Strengths:** Plug-and-play compatibility with any existing 3DGS representation; effective at mitigating blurriness in highly textured regions under bandwidth constraints; view-dependent texture synthesis [S1, unofficial].
*   **Limitations:** Requires a two-stage training process; relies on a fixed random seed for noise generation [S1, unofficial].
*   **When to use:** When perceptual quality is prioritized over strict pixel-wise fidelity, or when operating under strict storage/transmission bandwidth constraints [S1, unofficial].
*   **When not to use:** When strict photometric accuracy (e.g., PSNR) is the primary metric, as WD loss optimizes for perceptual similarity rather than pixel-wise error [S1, unofficial].

## Background
The Perceptual Wrapper was introduced by H.-B. Yang et al. in the paper "Seeing What Matters: Perceptual Wrapper with Common Randomness for 3D Gaussian Splatting" [S1, unofficial]. It addresses the limitations of previous perceptual methods like Perceptual-GS, which used sensitivity-guided densification and conventional L1/SSIM losses [S1, unofficial]. The method adopts Wasserstein Distortion (WD) loss, which matches local feature statistics rather than enforcing pixel-wise fidelity, to optimize perceptual quality [S1, unofficial]. It was implemented in PyTorch and tested on NVIDIA Tesla V100 GPUs, evaluated on Mip-NeRF 360, Tanks & Temples, and Deep Blending datasets [S1, unofficial].

## Sources
[S1] Seeing What Matters: Perceptual Wrapper with Common Randomness for 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2606.11782, fetched 2026-10-29 (unofficial)

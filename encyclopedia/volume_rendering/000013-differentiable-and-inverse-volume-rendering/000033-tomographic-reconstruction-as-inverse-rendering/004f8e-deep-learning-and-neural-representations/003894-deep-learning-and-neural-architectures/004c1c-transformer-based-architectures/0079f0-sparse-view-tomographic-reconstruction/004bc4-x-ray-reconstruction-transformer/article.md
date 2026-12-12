# X-ray Reconstruction Transformer

Also called: X-former

## Overview
The X-ray Reconstruction Transformer (X-former) is an architecture composed of an MLP-based image tokenizer and a Transformer-based image encoder tailored for variable-view processing [S2]. It encodes sparse-view X-ray projections into compact latent tokens and fuses them across views to reconstruct a 3D CT volume density field [S1, unofficial][S2]. Unlike sibling methods that rely on fixed projection counts or standard CNN backbones, X-former supports an arbitrary number of input projections [S2].

## How it works
The method consists of two main stages: an Image Tokenizer that processes individual views and an Image Encoder that fuses information across views [S2]. Two distinct architectural descriptions exist in the literature: one using a DINO-based encoder with Plücker ray modulation [S1, unofficial], and another using an MLP-based tokenizer with Reference-Point Plücker Coordinates (RPPC) [S2].

### Inputs and Outputs
*   **Inputs:** A set of $K$ X-ray projections $\mathbf{I}_i \in \mathbb{R}^{H \times W \times 1}$ for $i = 1, \dots, K$, and their corresponding camera conditions [S2]. The number of views $K$ is variable [S2].
*   **Outputs:** A reconstructed 3D CT volume $\hat{\mathbf{U}}$ [S2]. In the intermediate stage, the model outputs fused feature tokens $\{F_1, \dots, F_K\}$ or $\mathbf{F}$ [S1, unofficial][S2].

### Data Structures
1.  **Input Tensor $\mathbf{X}_i$:** Concatenation of the projection and camera condition [S2].
    *   Layout: $\mathbb{R}^{H \times W \times 7}$ [S2].
    *   Channels: 1 for intensity $\mathbf{I}_i$, 6 for camera condition $\mathbf{C}_i$ [S2].
2.  **Patch Tokens $\mathbf{H}$:**
    *   Layout: $\mathbb{R}^{n \times d_E}$ [S2].
    *   $n$: Total number of patches across all views ($n = K \times \frac{H \times W}{P^2}$, where $P$ is patch size).
    *   $d_E$: Hidden dimension of the image encoder [S2].
3.  **Fused Tokens $\{F_i\}$:**
    *   Layout: Sequence of tokens for each view after fusion [S1, unofficial].

### Camera Condition
The camera condition encodes spatial geometry [S2]. Two variants are described:
1.  **Plücker Ray Embedding ($\mathbf{R}_i$):** Derived from the cross product between camera location and ray direction. It is independent of scale, camera position, and focal length [S1, unofficial]. Used in the ModLN step [S1, unofficial].
2.  **Reference-Point Plücker Coordinate (RPPC) ($\mathbf{C}_i$):** Encodes more ray position and relative depth information [S2]. Computed as:
    $$ \mathbf{C}_i = (\mathbf{o}_i - (\mathbf{o}_i \cdot \mathbf{d}_i)\mathbf{d}_i, \mathbf{d}_i) $$
    where $\mathbf{o}_i$ and $\mathbf{d}_i$ denote the origins and directions of pixel-aligned rays at the $i$-th view [S2].

### Algorithm Steps

#### Variant 1: DINO Encoder with ModLN [S1, unofficial]
1.  **Encode:** For each view $i$, compute patch features $\mathbf{H}_i$ using a DINO transformer encoder $\mathcal{F}_{enc}$:
    $$ \mathbf{H}_i = \mathcal{F}_{enc}(\mathbf{I}_i) $$
    This yields a sequence of patch features $\mathbf{H}_i = \{h_{i,j}\}_{j=1}^{HW/P^2}$ [S1, unofficial].
2.  **Modulate:** Inject camera geometry using Adaptive Layer Normalization (ModLN) with Plücker ray embeddings $\mathbf{R}_i$:
    $$ \tilde{\mathbf{H}}_i = \text{ModLN}(\mathbf{H}_i, \mathbf{R}_i) $$
    [S1, unofficial].
3.  **Concatenate:** Concatenate modulated features from all $K$ views: $[\tilde{\mathbf{H}}_1, \dots, \tilde{\mathbf{H}}_K]$ [S1, unofficial].
4.  **Fuse:** Process through a 16-layer Fusion ViT (similar to ViT-B) using all-to-all self-attention $\mathcal{F}_{fuse}$:
    $$ \{F_1, \dots, F_K\} = \mathcal{F}_{fuse}(\tilde{\mathbf{H}}_1, \dots, \tilde{\mathbf{H}}_K) $$
    [S1, unofficial].

#### Variant 2: MLP Tokenizer with RPPC [S2]
1.  **Prepare Input:** For each view $i$, concatenate projection $\mathbf{I}_i$ and camera condition $\mathbf{C}_i$:
    $$ \mathbf{X}_i = [\mathbf{I}_i, \mathbf{C}_i] \in \mathbb{R}^{H \times W \times 7} $$
    [S2].
2.  **Tokenize:** Partition each $\mathbf{X}_i$ into non-overlapping patches. Project each patch into latent space $d_E$ via an MLP layer [S2].
3.  **Fuse Initial Tokens:** Concatenate patchified tokens from all views to form initial tokens $\mathbf{H} \in \mathbb{R}^{n \times d_E}$ [S2].
4.  **Encode:** Process $\mathbf{H}$ through an Image Encoder with $N_e$ self-attention blocks to produce $\mathbf{F} \in \mathbb{R}^{n \times d_E}$ [S2].

### Self-Attention Block Details (Variant 2)
For the $j$-th self-attention block in the Image Encoder:
1.  **Split:** Split input $\mathbf{H}_{in}^j$ into $k_E$ heads:
    $$ \mathbf{H}_{in}^j = [\mathbf{H}_1^j, \mathbf{H}_2^j, \dots, \mathbf{H}_{k_E}^j] $$
    [S2].
2.  **Project:** For each head $i$, compute Queries, Keys, and Values:
    $$ \mathbf{Q}_i^j = \mathbf{H}_i^j \mathbf{W}_{\mathbf{Q}_i^j}, \quad \mathbf{K}_i^j = \mathbf{H}_i^j \mathbf{W}_{\mathbf{K}_i^j}, \quad \mathbf{V}_i^j = \mathbf{H}_i^j \mathbf{W}_{\mathbf{V}_i^j} $$
    where $\mathbf{W}_{\mathbf{Q}_i^j}, \mathbf{W}_{\mathbf{K}_i^j}, \mathbf{W}_{\mathbf{V}_i^j} \in \mathbb{R}^{d_E \times d_{k_E}}$ are learnable parameters and $d_{k_E} = d_E/k_E$ [S2].
3.  **Attention:** Compute head output with residual connection:
    $$ \mathbf{A}_i^j = \text{softmax} \left( \frac{\mathbf{Q}_i^j(\mathbf{K}_i^j)^\top}{\sqrt{d_{k_E}}} \right) \mathbf{V}_i^j + \mathbf{H}_i^j $$
    [S2].
4.  **Combine Heads:** Concatenate heads and project:
    $$ \mathbf{H}_{mid}^j = [\mathbf{A}_1^j, \dots, \mathbf{A}_{k_E}^j] \mathbf{W}_s^j $$
    where $\mathbf{W}_s^j \in \mathbb{R}^{d_E \times d_E}$ [S2].
5.  **MLP:** Apply MLP with residual connection:
    $$ \mathbf{H}_{out}^j = \sigma(\mathbf{H}_{mid}^j \mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2 + \mathbf{H}_{mid}^j $$
    where $\sigma$ is an activation function, and $\mathbf{W}_1, \mathbf{W}_2, \mathbf{b}_1, \mathbf{b}_2$ are learnable parameters [S2].
6.  **Output:** The final output of the encoder is $\mathbf{F} = \mathbf{H}_{out}^{N_e}$ [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def xformer_forward(projections, camera_origins, camera_directions, patch_size, d_E, k_E, N_e, use_dino_variant):
    """
    Forward pass for X-ray Reconstruction Transformer.
    
    Args:
        projections: List of K tensors, each shape (H, W, 1).
        camera_origins: List of K tensors, each shape (H, W, 3).
        camera_directions: List of K tensors, each shape (H, W, 3).
        patch_size: Integer P.
        d_E: Hidden dimension.
        k_E: Number of attention heads.
        N_e: Number of encoder blocks.
        use_dino_variant: Boolean, True for DINO+ModLN, False for MLP+RPPC.
    """
    import torch
    K = len(projections)
    H, W = projections[0].shape[0], projections[0].shape[1]
    d_k_E = d_E // k_E

    if use_dino_variant:
        # Variant 1: DINO Encoder with ModLN [S1, unofficial]
        modulated_tokens = []
        for i in range(K):
            # [G] Pre-trained DINO encoder weights are used; forward pass not detailed in sources.
            H_i = projections[i] 
            
            # Compute Plücker Ray Embedding R_i [S1, unofficial]
            R_i = torch.cross(camera_origins[i], camera_directions[i], dim=-1)
            
            # ModLN: Adaptive Layer Normalization modulated by R_i [S1, unofficial]
            # [G] Standard ModLN implementation: scales layer norm output by modulation vector
            H_tilde_i = torch.nn.functional.layer_norm(H_i, H_i.shape[-1:]) * R_i
            modulated_tokens.append(H_tilde_i)
        
        # Concatenate modulated features from all K views [S1, unofficial]
        all_tokens = torch.cat(modulated_tokens, dim=0)
        
        # [G] Fusion ViT: 16-layer transformer similar to ViT-B with all-to-all self-attention.
        # Architecture details not fully specified in sources.
        fused_tokens = all_tokens 
        return fused_tokens
    else:
        # Variant 2: MLP Tokenizer with RPPC [S2]
        tokens_list = []
        for i in range(K):
            # Prepare Input X_i [S2]
            o = camera_origins[i]
            d = camera_directions[i]
            dot_prod = torch.sum(o * d, dim=-1, keepdim=True)
            proj = dot_prod * d
            rppc_part1 = o - proj
            C_i = torch.cat([rppc_part1, d], dim=-1) # Shape (H, W, 6)
            
            I_i = projections[i] # Shape (H, W, 1)
            X_i = torch.cat([I_i, C_i], dim=-1) # Shape (H, W, 7)
            
            # Tokenize: Partition into non-overlapping patches and project via MLP [S2]
            patches = X_i.unfold(0, patch_size, patch_size).unfold(1, patch_size, patch_size).reshape(-1, patch_size*patch_size*7)
            token_i = torch.nn.functional.linear(patches, torch.randn(patches.shape[-1], d_E), bias=torch.randn(d_E))
            tokens_list.append(token_i)
        
        # Concatenate initial tokens H [S2]
        H = torch.cat(tokens_list, dim=0) # Shape (n_total, d_E)
        
        # Image Encoder with N_e blocks [S2]
        for j in range(N_e):
            # Layer normalization before attention [S2]
            H_in = torch.nn.functional.layer_norm(H, H.shape[-1:])
            
            # Split into k_E heads [S2]
            n, d_E = H_in.shape
            heads = H_in.reshape(n, k_E, d_k_E) # Shape (n_total, k_E, d_k_E)
            
            head_outputs = []
            for i in range(k_E):
                H_i_j = heads[:, i, :] # Shape (n_total, d_k_E)
                
                # Project to Q, K, V [S2]
                Q = torch.matmul(H_i_j, torch.randn(d_k_E, d_k_E))
                K_vec = torch.matmul(H_i_j, torch.randn(d_k_E, d_k_E))
                V = torch.matmul(H_i_j, torch.randn(d_k_E, d_k_E))
                
                # Attention with residual connection [S2]
                attn_weights = torch.nn.functional.softmax(torch.matmul(Q, torch.transpose(K_vec, -2, -1)) / (d_k_E ** 0.5), dim=-1)
                A_i_j = torch.matmul(attn_weights, V) + H_i_j
                head_outputs.append(A_i_j)
            
            # Concatenate heads and project [S2]
            H_mid = torch.cat(head_outputs, dim=-1) # Shape (n_total, d_E)
            H_mid = torch.matmul(H_mid, torch.randn(d_E, d_E))
            
            # MLP with residual connection [S2]
            H_mlp = torch.matmul(H_mid, torch.randn(d_E, d_E)) + torch.randn(d_E)
            H_mlp = torch.nn.functional.gelu(H_mlp)
            H_mlp = torch.matmul(H_mlp, torch.randn(d_E, d_E)) + torch.randn(d_E)
            H = H_mlp + H_mid
            
            # Layer normalization before MLP [S2]
            H = torch.nn.functional.layer_norm(H, H.shape[-1:])
            
        F = H
        return F
```

### Parameters
*   **Fusion ViT Depth:** 16 layers [S1, unofficial].
*   **Fusion ViT Architecture:** Similar to ViT-B [S1, unofficial].
*   **Encoder Backbone:** DINO transformer [S1, unofficial].
*   **$N_e$:** Number of self-attention blocks in the image encoder (Variant 2) [S2].
*   **$d_E$:** Hidden dimension of the image encoder [S2].
*   **$k_E$:** Number of heads in the multi-head self-attention layer [S2].
*   **Patch Size:** Not given in the sources.
*   **Activation Function $\sigma$:** Not specified, typically GELU or ReLU in Transformers [G].

### Edge Cases and Pitfalls
*   **Variable View Count:** The architecture must handle varying $K$. The tokenizer and fusion steps must dynamically adjust token sequences [S2].
*   **Precision:** Standard floating-point precision is assumed. No specific mixed-precision strategies are detailed in the provided notes [S1, unofficial][S2].
*   **Boundary Conditions:** Patch extraction assumes $H$ and $W$ are divisible by patch size $P$. If not, padding is required [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Handles arbitrary number of views; leverages global context via self-attention; robust to sparse sampling [S1, unofficial][S2].
*   **Limitations:** Large model size (ViT-B scale); requires significant computational resources for training [S1, unofficial].
*   **When to Use:** Sparse-view CT reconstruction where traditional methods fail due to limited angles [S1, unofficial][S2].
*   **When Not to Use:** Dense-view scenarios where CNNs might be more efficient; real-time applications with strict latency constraints [S2].

## Background
The X-ray Reconstruction Transformer (X-former) was proposed to overcome the scaling limitations of CNN-based CT reconstruction methods [S1, unofficial] and the rigidity of fixed-input architectures [S2]. It was introduced in works describing the X-ray Reconstruction Transformer [S1, unofficial] and X-former [S2]. Both aim to leverage the flexibility of transformer architectures for sparse-view tomography [S1, unofficial][S2].

## Sources
[S1] X-GRM: Large Gaussian Reconstruction Model for Sparse-view X-rays to Computed Tomography, https://doi.org/10.48550/arXiv.2505.15235, fetched 2026-10-27 (unofficial)
[S2] X-LRM: X-Ray Large Reconstruction Model for Extremely Sparse-View Computed Tomography Recovery in One Second, https://doi.org/10.1109/3DV69130.2026.00024, fetched 2026-10-28

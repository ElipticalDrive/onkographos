# X-ray Reconstruction Transformer

Also called: X-former

## Overview
The X-ray Reconstruction Transformer (X-former) is a feedforward deep learning architecture that encodes sparse-view X-ray projections into compact latent tokens and fuses them across views to reconstruct a 3D CT volume density field [S1, unofficial][S2]. It addresses the scaling limitations of CNN-based methods and supports an arbitrary number of input projections [S1, unofficial][S2]. Unlike sibling methods that may rely on iterative optimization or specific voxel grids, X-former directly maps multi-view 2D projections to a 3D representation using a Transformer-based encoder tailored for variable-view processing, leveraging Plücker ray embeddings for precise spatial reasoning [S1, unofficial][S2].

## How it works
The method consists of two main stages: an Image Tokenizer that processes individual views and an Image Encoder that fuses information across views [S1, unofficial][S2]. The output is a set of feature tokens representing the 3D volume, which can be decoded into a density field (e.g., via an implicit neural field or Gaussian splatting, as described in the source context [S1, unofficial][S2]).

### Inputs and Outputs
*   **Inputs:** A set of $K$ X-ray projections $\mathbf{I}_i \in \mathbb{R}^{H \times W \times 1}$ and their corresponding camera conditions $\mathbf{C}_i \in \mathbb{R}^{H \times W \times 6}$ for $i = 1, \dots, K$ [S2]. The number of views $K$ is variable [S2].
*   **Outputs:** Fused feature tokens $\mathbf{F} \in \mathbb{R}^{n \times d_E}$ representing the 3D volume context [S2].

### Data Structures
*   **Patch Tokens:** The image is partitioned into non-overlapping patches [S2]. If the image size is $H \times W$ and patch size is $P \times P$, the number of patches per view is $n_p = (H \times W) / P^2$ [S2]. The total number of tokens after concatenating $K$ views is $n = K \times n_p$ [S2].
*   **Token Tensor:** $\mathbf{H} \in \mathbb{R}^{n \times d_E}$, where $d_E$ is the hidden dimension of the encoder [S2].
*   **Camera Condition:** $\mathbf{C}_i \in \mathbb{R}^{H \times W \times 6}$, computed per pixel [S2].

### Parameters
*   $K$: Number of input views (variable) [S2].
*   $H, W$: Height and width of input projections [S2].
*   $P$: Patch size (implied by DINO/ViT usage, typically 16 or 32, not explicitly given in sources) [S1, unofficial][S2].
*   $d_E$: Hidden dimension of the image encoder [S2].
*   $N_e$: Number of self-attention blocks in the image encoder [S2].
*   $k_E$: Number of heads in the multi-head self-attention layer [S2].
*   $d_{k_E}$: Dimension per head, $d_{k_E} = d_E / k_E$ [S2].
*   $\mathbf{W}_{\mathbf{Q}_i^j}, \mathbf{W}_{\mathbf{K}_i^j}, \mathbf{W}_{\mathbf{V}_i^j}$: Learnable weight matrices of shape $\mathbb{R}^{d_E \times d_{k_E}}$ for the $i$-th head in the $j$-th block [S2].
*   $\mathbf{W}_s^j$: Learnable weight matrix of shape $\mathbb{R}^{d_E \times d_E}$ for the output projection of the $j$-th block [S2].
*   $\mathbf{W}_1, \mathbf{W}_2, \mathbf{b}_1, \mathbf{b}_2$: Learnable parameters of the MLP layer [S2].
*   $\sigma$: Activation function (e.g., GELU, ReLU) [S2].

### Steps

1.  **Camera Condition Computation:** For each view $i$, compute the camera condition $\mathbf{C}_i$ using Reference-Point Plücker Coordinates (RPPC) [S2]. For each pixel, let $\mathbf{o}_i$ be the camera origin and $\mathbf{d}_i$ be the ray direction [S2]. The condition is:
    $$
    \mathbf{C}_i = (\mathbf{o}_i - (\mathbf{o}_i \cdot \mathbf{d}_i)\mathbf{d}_i, \mathbf{d}_i)
    $$
    This results in a 6-dimensional vector per pixel [S2].

2.  **Input Concatenation:** Concatenate the X-ray projection $\mathbf{I}_i$ and the camera condition $\mathbf{C}_i$ to form the input tensor $\mathbf{X}_i$:
    $$
    \mathbf{X}_i = [\mathbf{I}_i, \mathbf{C}_i] \in \mathbb{R}^{H \times W \times 7}
    $$
    [S2].

3.  **Tokenization:** Partition each $\mathbf{X}_i$ into non-overlapping patches [S2]. Project each patch into a latent space of dimension $d_E$ using an MLP layer [S2]. Concatenate the patchified tokens from all $K$ views to derive the initial patch-wise tokens $\mathbf{H} \in \mathbb{R}^{n \times d_E}$ [S2].
    *Note: Source [S1, unofficial] describes an alternative tokenizer using a DINO transformer encoder $\mathcal{F}_{enc}$ to produce $H_i = \mathcal{F}_{enc}(\mathbf{I}_i)$, followed by ModLN with Plücker ray embeddings $R_i$ [S1, unofficial]. The implementation below follows the explicit MLP/tokenization steps from [S2] as it provides the detailed formulas for the encoder.*

4.  **Image Encoding:** Encode the feature tokens $\mathbf{H}$ using a Transformer-based encoder with $N_e$ self-attention blocks to produce input feature tokens $\mathbf{F} \in \mathbb{R}^{n \times d_E}$ [S2]. For each block $j = 1, \dots, N_e$:
    a.  **Split into Heads:** Split the input $\mathbf{H}_{in}^j$ into $k_E$ heads:
        $$
        \mathbf{H}_{in}^j = [\mathbf{H}_1^j, \mathbf{H}_2^j, \dots, \mathbf{H}_{k_E}^j]
        $$
        [S2].
    b.  **Project to Q, K, V:** For each head $i = 1, \dots, k_E$, project $\mathbf{H}_i^j$ into $\mathbf{Q}_i^j, \mathbf{K}_i^j, \mathbf{V}_i^j \in \mathbb{R}^{n \times d_{k_E}}$:
        $$
        \mathbf{Q}_i^j = \mathbf{H}_i^j \mathbf{W}_{\mathbf{Q}_i^j}, \quad \mathbf{K}_i^j = \mathbf{H}_i^j \mathbf{W}_{\mathbf{K}_i^j}, \quad \mathbf{V}_i^j = \mathbf{H}_i^j \mathbf{W}_{\mathbf{V}_i^j}
        $$
        [S2].
    c.  **Self-Attention:** Compute the output of the $i$-th head:
        $$
        \mathbf{A}_i^j = \text{softmax} \left( \frac{\mathbf{Q}_i^j(\mathbf{K}_i^j)^\top}{\sqrt{d_{k_E}}} \right) \mathbf{V}_i^j + \mathbf{H}_i^j
        $$
        This includes a residual connection on the head output [S2].
    d.  **Concatenate Heads:** Concatenate the outputs of all $k_E$ heads and pass through a linear layer:
        $$
        \mathbf{H}_{mid}^j = [\mathbf{A}_1^j, \mathbf{A}_2^j, \dots, \mathbf{A}_{k_E}^j] \mathbf{W}_s^j
        $$
        [S2].
    e.  **MLP Layer:** Forward $\mathbf{H}_{mid}^j$ through an MLP layer with a residual connection:
        $$
        \mathbf{H}_{out}^j = \sigma(\mathbf{H}_{mid}^j \mathbf{W}_1 + \mathbf{b}_1) \mathbf{W}_2 + \mathbf{b}_2 + \mathbf{H}_{mid}^j
        $$
        [S2].
    f.  **Layer Normalization:** Add Layer Normalization before both the self-attention and MLP layers as per standard Transformer architecture [S2].

5.  **Output:** The output of the last block $N_e$ is $\mathbf{F} = \mathbf{H}_{out}^{N_e}$ [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class XRayReconstructionTransformer(nn.Module):
    def __init__(self, H, W, P, d_E, N_e, k_E):
        """
        Args:
            H, W: Image height and width.
            P: Patch size.
            d_E: Hidden dimension.
            N_e: Number of encoder blocks.
            k_E: Number of attention heads.
        """
        super().__init__()
        self.H, self.W, self.P = H, W, P
        self.d_E, self.N_e, self.k_E = d_E, N_e, k_E
        self.d_k = d_E // k_E
        self.n_p = (H * W) // (P * P)
        
        # MLP Tokenizer: projects patch (P*P*7) to d_E
        self.patch_embed = nn.Linear(P * P * 7, d_E)
        
        # Encoder Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_E, k_E, self.d_k) for _ in range(N_e)
        ])
        
    def forward(self, X):
        """
        Args:
            X: Tensor of shape (B, K, H, W, 7)
        Returns:
            F: Tensor of shape (B, K * n_p, d_E)
        """
        B, K, H, W, C = X.shape
        assert C == 7 and H == self.H and W == self.W
        
        # Extract patches: (B, K, n_p, P*P, 7)
        patches = X.unfold(2, self.P, self.P).unfold(3, self.P, self.P)
        patches = patches.reshape(B, K, self.n_p, self.P * self.P, 7)
        patches = patches.reshape(B, K, self.n_p, -1)
        
        # Tokenize: (B, K, n_p, d_E)
        tokens = self.patch_embed(patches)
        
        # Concatenate views: (B, K * n_p, d_E)
        tokens = tokens.reshape(B, -1, self.d_E)
        
        # Encode
        for block in self.blocks:
            tokens = block(tokens)
            
        return tokens

class TransformerBlock(nn.Module):
    def __init__(self, d_E, k_E, d_k):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_E)
        self.attn = MultiHeadAttention(d_E, k_E, d_k)
        self.norm2 = nn.LayerNorm(d_E)
        # MLP dimensions not specified in sources [G]
        self.mlp = MLP(d_E)
        
    def forward(self, x):
        # LayerNorm before attention
        x_norm = self.norm1(x)
        # Attention with residual on head output (matches formula)
        attn_out = self.attn(x_norm)
        x = x + attn_out
        
        # LayerNorm before MLP
        x_norm = self.norm2(x)
        # MLP with residual on MLP output (matches formula)
        mlp_out = self.mlp(x_norm)
        x = x + mlp_out
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, d_E, k_E, d_k):
        super().__init__()
        self.k_E = k_E
        self.d_k = d_k
        self.W_Q = nn.Linear(d_E, d_E)
        self.W_K = nn.Linear(d_E, d_E)
        self.W_V = nn.Linear(d_E, d_E)
        self.W_S = nn.Linear(d_E, d_E)
        
    def forward(self, x):
        B, N, d_E = x.shape
        
        # Project to Q, K, V: (B, N, d_E) -> (B, k_E, N, d_k)
        Q = self.W_Q(x).reshape(B, N, self.k_E, self.d_k).transpose(1, 2)
        K = self.W_K(x).reshape(B, N, self.k_E, self.d_k).transpose(1, 2)
        V = self.W_V(x).reshape(B, N, self.k_E, self.d_k).transpose(1, 2)
        
        # Attention scores: (B, k_E, N, N)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)
        attn = F.softmax(scores, dim=-1)
        
        # Apply attention: (B, k_E, N, d_k)
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).reshape(B, N, d_E)
        
        # Output projection: (B, N, d_E)
        out = self.W_S(out)
        return out

class MLP(nn.Module):
    def __init__(self, d_E):
        super().__init__()
        # Hidden dimension not specified in sources [G]
        self.fc1 = nn.Linear(d_E, d_E)
        self.fc2 = nn.Linear(d_E, d_E)
        self.act = nn.GELU()
        
    def forward(self, x):
        # Formula: sigma(H_mid W1 + b1) W2 + b2 + H_mid
        x_mlp = self.fc2(self.act(self.fc1(x)))
        return x_mlp + x
```

### Edge Cases and Pitfalls
*   **Variable View Count:** The model must handle variable $K$ [S2]. The tokenization step concatenates tokens from all views, and the architecture is view-agnostic as long as the total sequence length is handled correctly [S2].
*   **Camera Condition Accuracy:** The Plücker coordinates must be computed correctly per pixel [S2]. Errors in $\mathbf{o}_i$ or $\mathbf{d}_i$ will propagate into the token embeddings, affecting spatial reasoning [S2].
*   **Precision:** The attention mechanism involves division by $\sqrt{d_{k_E}}$ [S2]. Ensure numerical stability in softmax computation [G].
*   **Patch Size:** The patch size $P$ must divide $H$ and $W$ evenly [S2]. If not, padding is required [S2].

## Operating characteristics
*   **Time Complexity:** The dominant operation is the self-attention in the encoder, which is $O(N^2 \cdot d_E)$ per block, where $N = K \cdot n_p$ is the total number of tokens [G]. With $N_e$ blocks, the total complexity is $O(N_e \cdot K^2 \cdot n_p^2 \cdot d_E)$ [G].
*   **Memory Complexity:** The memory usage is dominated by the token storage $\mathbb{R}^{N \times d_E}$ and the attention matrices $\mathbb{R}^{N \times N}$ during forward pass [G].
*   **Performance:** X-former is designed for "extremely sparse-view" reconstruction and claims to recover CT in "one second" [S2]. It outperforms CNN-based methods in scalability and handling varying numbers of projections [S2].
*   **Strengths:** Handles variable number of views; leverages global context via self-attention; uses Plücker coordinates for robust camera pose integration [S1, unofficial][S2].
*   **Limitations:** High computational cost due to self-attention; requires large training data; may struggle with very high-resolution volumes if not downsampled [S1, unofficial][S2].

## Background
The X-ray Reconstruction Transformer (X-former) was proposed to overcome the scaling limitations of CNN-based CT reconstruction methods [S1, unofficial]. It supports an arbitrary number of input projections to address rigidity in fixed-view architectures [S2]. It was introduced in the context of large reconstruction models for X-rays, aiming to provide a flexible, feedforward solution for sparse-view tomography [S1, unofficial][S2]. The method builds on the principles of Vision Transformers (ViT) and incorporates camera geometry via Plücker ray embeddings [S1, unofficial][S2].

## Sources
[S1] X-GRM: Large Gaussian Reconstruction Model for Sparse-view X-rays to Computed Tomography, https://doi.org/10.48550/arXiv.2505.15235, fetched 2026-10-27 (unofficial)
[S2] X-LRM: X-Ray Large Reconstruction Model for Extremely Sparse-View Computed Tomography Recovery in One Second, https://doi.org/10.1109/3DV69130.2026.00024, fetched 2026-10-28

# Line Segment-based Transformer (Lineformer)
Also called: LS-MSA, Line Segment-based Multi-Head Self-Attention, Lineformer

## Overview
The Line Segment-based Transformer (Lineformer) is a neural architecture designed for sparse-view X-ray 3D reconstruction, serving as the backbone for Structure-Aware X-ray Neural Radiodensity Fields (SAX-NeRF) [S1]. It solves the problem of capturing internal 3D structural dependencies in X-ray projections by computing self-attention locally within line segments of an X-ray, rather than globally across all sampled points [S1]. Unlike vanilla Transformers which suffer from quadratic computational complexity relative to the number of input points, Lineformer achieves linear complexity, making it efficient enough to integrate into deep reconstruction networks [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ sampled points along an X-ray, represented as a feature matrix $\mathbf{X} \in \mathbb{R}^{N \times C}$, where $C$ is the channel dimension [S1].
*   **Output:** A concatenated feature matrix $\mathbf{Y} \in \mathbb{R}^{N \times C}$ formed by aggregating the processed segment features [S1].

**Data Structures and Parameters:**
*   $N$: Number of sampled points along an X-ray. Typical value: 320 [S1].
*   $M$: Number of line segments the input points are partitioned into [S1].
*   $k$: Number of attention heads [S1].
*   $C$: Channel dimension of the point features [S1].
*   $d_h$: Dimension for each attention head, calculated as $d_h = C/k$ [S1].
*   $\mathbf{W}^{\mathbf{Q}_i}, \mathbf{W}^{\mathbf{K}_i}, \mathbf{W}^{\mathbf{V}_i} \in \mathbb{R}^{C \times C}$: Learnable weight matrices for the fully connected (fc) layers in the Line Segment-based Multi-Head Self-Attention (LS-MSA) block; biases are omitted [S1].
*   $\alpha_i^j \in \mathbb{R}$: A learnable scalar parameter for the $j$-th head of the $i$-th segment, used to scale the inner product before the softmax function [S1].
*   $\mathbf{E}_i \in \mathbb{R}^{\frac{N}{M} \times C}$: Positional embedding added to the output of each segment [S1].

**Algorithm Steps:**
1.  **Partitioning:** Partition the input feature matrix $\mathbf{X}$ into $M$ segments along the point dimension. Each segment $\mathbf{X}_i$ contains $N/M$ points.
    $$ \mathbf{X} = [\mathbf{X}_1, \mathbf{X}_2, \cdots, \mathbf{X}_M]^{\text{T}} $$
    where $\mathbf{X}_i \in \mathbb{R}^{\frac{N}{M} \times C}$ and $i = 1, 2, \dots, M$ [S1].
2.  **Linear Projection:** For each segment $\mathbf{X}_i$, compute the Query ($\mathbf{Q}_i$), Key ($\mathbf{K}_i$), and Value ($\mathbf{V}_i$) matrices using the learnable weight matrices:
    $$ \mathbf{Q}_i = \mathbf{X}_i \mathbf{W}^{\mathbf{Q}_i}, \quad \mathbf{K}_i = \mathbf{X}_i \mathbf{W}^{\mathbf{K}_i}, \quad \mathbf{V}_i = \mathbf{X}_i \mathbf{W}^{\mathbf{V}_i} $$
    where $\mathbf{Q}_i, \mathbf{K}_i, \mathbf{V}_i \in \mathbb{R}^{\frac{N}{M} \times C}$ [S1].
3.  **Head Splitting:** Uniformly split $\mathbf{Q}_i, \mathbf{K}_i, \mathbf{V}_i$ into $k$ heads along the channel dimension. For the $j$-th head ($j=1, \dots, k$):
    $$ \mathbf{Q}_i = [\mathbf{Q}_i^1, \mathbf{Q}_i^2, \cdots, \mathbf{Q}_i^k], \quad \mathbf{K}_i = [\mathbf{K}_i^1, \mathbf{K}_i^2, \cdots, \mathbf{K}_i^k], \quad \mathbf{V}_i = [\mathbf{V}_i^1, \mathbf{V}_i^2, \cdots, \mathbf{V}_i^k] $$
    where each head $\mathbf{Q}_i^j, \mathbf{K}_i^j, \mathbf{V}_i^j \in \mathbb{R}^{\frac{N}{M} \times d_h}$ and $d_h = C/k$ [S1].
4.  **Local Self-Attention:** Compute self-attention for each head $j$ within each segment $i$. The attention output $\mathbf{H}_i^j$ is calculated as:
    $$ \mathbf{H}_i^j = \text{Attn}(\mathbf{Q}_i^j, \mathbf{K}_i^j, \mathbf{V}_i^j) = \mathbf{V}_i^j \text{softmax}\left(\frac{{\mathbf{K}_i^j}^{\text{T}}\mathbf{Q}_i^j}{\alpha_i^j}\right) $$
    where ${\mathbf{K}_i^j}^{\text{T}}\mathbf{Q}_i^j \in \mathbb{R}^{\frac{N}{M} \times \frac{N}{M}}$ represents the similarity scores between points within the segment, scaled by the learnable parameter $\alpha_i^j$ [S1].
5.  **Concatenation and Output:** Concatenate the $k$ heads along the channel dimension for each segment to form the intermediate output. Apply a final fully connected layer and add a positional embedding $\mathbf{E}_i \in \mathbb{R}^{\frac{N}{M} \times C}$ to derive the output $\mathbf{Y}_i$ for segment $i$:
    $$ \mathbf{Y}_i = \text{FC}(\text{Concat}(\mathbf{H}_i^1, \dots, \mathbf{H}_i^k)) + \mathbf{E}_i $$
    The final output $\mathbf{Y}$ is the concatenation of all $\mathbf{Y}_i$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def lineformer_forward(X, M, k, W_Q, W_K, W_V, W_out, alpha, E):
    """
    X: Input features [N, C]
    M: Number of segments
    k: Number of heads
    W_Q, W_K, W_V: Weight matrices [C, C]
    W_out: Final projection weight matrix [C, C]
    alpha: Learnable scaling parameters [M, k]
    E: Positional embeddings [N, C]
    """
    N, C = X.shape
    assert C % k == 0, "Channel dimension must be divisible by number of heads"
    d_h = C // k
    points_per_segment = N // M
    
    # 1. Partition X into M segments
    # X_segments shape: [M, N/M, C]
    X_segments = X.view(M, points_per_segment, C)
    
    Y_segments = []
    
    for i in range(M):
        X_i = X_segments[i] # [N/M, C]
        
        # 2. Linear Projection
        Q_i = X_i @ W_Q.T # [N/M, C]
        K_i = X_i @ W_K.T # [N/M, C]
        V_i = X_i @ W_V.T # [N/M, C]
        
        # 3. Split into k heads
        # Q_heads shape: [k, N/M, d_h]
        Q_heads = Q_i.view(k, points_per_segment, d_h).permute(0, 1, 2)
        K_heads = K_i.view(k, points_per_segment, d_h).permute(0, 1, 2)
        V_heads = V_i.view(k, points_per_segment, d_h).permute(0, 1, 2)
        
        # 4. Compute Attention for each head
        alpha_i = alpha[i] # [k]
        
        attn_outputs = []
        for j in range(k):
            Q_j = Q_heads[j] # [N/M, d_h]
            K_j = K_heads[j] # [N/M, d_h]
            V_j = V_heads[j] # [N/M, d_h]
            
            # Compute scaled dot-product attention
            # Scores: [N/M, N/M]
            scores = torch.matmul(K_j, Q_j.T) / alpha_i[j]
            
            # Softmax
            attn_weights = F.softmax(scores, dim=1)
            
            # Weighted sum
            out_j = torch.matmul(attn_weights, V_j) # [N/M, d_h]
            attn_outputs.append(out_j)
            
        # 5. Concatenate heads and apply FC + Positional Embedding
        # Concat shape: [N/M, C]
        concat_out = torch.cat(attn_outputs, dim=1)
        
        # Apply final FC layer
        # Yi = concat_out @ W_out.T + E_i
        E_i = E[i * points_per_segment : (i + 1) * points_per_segment]
        Y_i = concat_out @ W_out.T + E_i
        Y_segments.append(Y_i)
        
    Y = torch.cat(Y_segments, dim=0)
    return Y
```

**Edge Cases and Pitfalls:**
*   **Divisibility:** $N$ must be divisible by $M$ and $C$ must be divisible by $k$ for the partitioning and head splitting to proceed without padding [G].
*   **Learnable Scaling:** The parameter $\alpha_i^j$ is learnable and scales the attention logits; improper initialization may affect gradient flow during training [S1].

## Subtopics

### Structure-Aware X-ray Neural Radiodensity Fields (SAX-NeRF)
The framework that uses Lineformer as its backbone for sparse-view X-ray 3D reconstruction [S1]. It combines Lineformer with a Masked Local-Global (MLG) ray sampling strategy to extract contextual and geometric information [S1]. [SAX-NeRF](8996-generalizable-radiance-fields-via-transformer-attention.md)

### Masked Local-Global (MLG) Ray Sampling
A sampling strategy used in SAX-NeRF to extract contextual and geometric information [S1]. It segments informative foreground regions and samples X-rays from patches and random pixels to help Lineformer perceive local and global 2D structures [S1]. [MLG Ray Sampling](24333-sparse-view-tomographic-reconstruction.md)

## Operating characteristics
*   **Time Complexity:** The computational complexity of LS-MSA is $\mathcal{O}(\text{LS-MSA}) = \frac{2NC^2}{k}$, which is linear with respect to the number of input points $N$ [S1]. This is derived from $k \times M$ matrix multiplications of size $d_h \times \frac{N}{M}$ and $\frac{N}{M} \times d_h$ [S1].
*   **Comparison:** Global Multi-Head Self-Attention (G-MSA) has a complexity of $\mathcal{O}(\text{G-MSA}) = 2N^2C$, which is quadratic in $N$ [S1]. Lineformer significantly reduces the heavy computational burden of G-MSA, allowing it to be integrated into each basic unit (LSAB) of the network [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** On the X3D dataset, SAX-NeRF with Lineformer surpasses previous NeRF-based methods by 12.56 dB on novel view synthesis and 2.49 dB on CT reconstruction [S1].
*   **Hardware:** Experiments were conducted on an RTX 8000 GPU [S1].
*   **Strengths:** Linear computational complexity enables efficient processing of X-ray projections with many sampled points [S1]. Captures internal 3D structural dependencies better than global attention on sparse data [S1].
*   **Limitations:** Relies on the partitioning strategy; if $M$ is not chosen appropriately, it may fail to capture relevant structures [G].

## Background
The Line Segment-based Transformer (Lineformer) was proposed in the paper "Structure-Aware Sparse-View X-Ray 3D Reconstruction" by Cai Yuanhao et al., published in CVPR 2024 [S1]. It was introduced as part of the SAX-NeRF framework to address the limitations of existing NeRF methods in capturing structural contents of imaged objects in X-ray imaging [S1]. The authors collected a larger-scale dataset, X3D, to support this research [S1].

## Sources
[S1] Structure-Aware Sparse-View X-Ray 3D Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01062, fetched 2026-10-26

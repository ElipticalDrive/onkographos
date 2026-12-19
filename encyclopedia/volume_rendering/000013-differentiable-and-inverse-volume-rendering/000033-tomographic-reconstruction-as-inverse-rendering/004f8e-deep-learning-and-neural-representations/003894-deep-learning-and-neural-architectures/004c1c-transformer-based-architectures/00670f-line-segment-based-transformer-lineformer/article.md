# Line Segment-based Transformer (Lineformer)
Also called: LS-MSA, Line Segment-based Multi-Head Self-Attention, Lineformer

## Overview
The Line Segment-based Transformer (Lineformer) is a neural architecture designed for sparse-view X-ray 3D reconstruction, serving as the backbone for Structure-Aware X-ray Neural Radiodensity Fields (SAX-NeRF) [S1]. It captures internal 3D structural dependencies by computing self-attention locally within line segments of an X-ray, rather than globally across all sampled points [S1]. Unlike vanilla Transformers whose computational cost is quadratic with respect to the number of input points, Lineformer achieves linear computational complexity, making it efficient for integration into deep neural radiance field pipelines [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ sampled points along an X-ray, represented by their 3D positions $\mathbf{P} \in \mathbb{R}^{N \times 3}$ [S1].
*   **Intermediate Feature:** Point features $\mathbf{F} \in \mathbb{R}^{N \times C}$, obtained by encoding $\mathbf{P}$ through a hash encoding module $\mathcal{H}$ such that $\mathbf{F} = \mathcal{H}(\mathbf{P})$ [S1].
*   **Output:** Predicted radiodensity values $\mathbf{D} \in \mathbb{R}^N$ for each sampled point [S1].

**Data Structures and Parameters:**
*   $N$: Number of sampled points along an X-ray. Typical value: 320 [S1].
*   $M$: Number of line segments the input points are partitioned into [S1].
*   $C$: Channel dimension of the point features [S1].
*   $k$: Number of attention heads [S1].
*   $d_h$: Dimension for each attention head, calculated as $d_h = C/k$ [S1].
*   $\mathbf{W}^{\mathbf{Q}_i}, \mathbf{W}^{\mathbf{K}_i}, \mathbf{W}^{\mathbf{V}_i} \in \mathbb{R}^{C \times C}$: Learnable weight matrices for the fully connected layers in the Line Segment-based Multi-Head Self-Attention (LS-MSA) block; biases are omitted [S1].
*   $\alpha_i^j \in \mathbb{R}$: Learnable scalar parameter for the $j$-th head of the $i$-th segment, used to scale the inner product before the softmax function [S1].
*   $\mathbf{E}_i \in \mathbb{R}^{N/M \times C}$: Positional embedding added to the output of the $i$-th segment [S1].

**Algorithm Steps:**
The Lineformer processes features through four Line Segment-based Attention Blocks (LSABs) with skip connections and two final fully connected layers [S1]. Each LSAB consists of a fully connected layer, two layer normalizations, a feed-forward network, and an LS-MSA mechanism [S1]. The core LS-MSA mechanism operates as follows:

1.  **Partitioning:** The input feature matrix $\mathbf{X} \in \mathbb{R}^{N \times C}$ is partitioned into $M$ segments along the point dimension [S1]. Each segment $\mathbf{X}_i$ contains $N/M$ points:
    $$ \mathbf{X} = [\mathbf{X}_1, \mathbf{X}_2, \dots, \mathbf{X}_M]^{\text{T}} $$
    where $\mathbf{X}_i \in \mathbb{R}^{\frac{N}{M} \times C}$ for $i = 1, \dots, M$ [S1].

2.  **Linear Projection:** For each segment $\mathbf{X}_i$, linear projections generate Query ($\mathbf{Q}_i$), Key ($\mathbf{K}_i$), and Value ($\mathbf{V}_i$) matrices:
    $$ \mathbf{Q}_i = \mathbf{X}_i \mathbf{W}^{\mathbf{Q}_i}, \quad \mathbf{K}_i = \mathbf{X}_i \mathbf{W}^{\mathbf{K}_i}, \quad \mathbf{V}_i = \mathbf{X}_i \mathbf{W}^{\mathbf{V}_i} $$
    where $\mathbf{Q}_i, \mathbf{K}_i, \mathbf{V}_i \in \mathbb{R}^{\frac{N}{M} \times C}$ [S1].

3.  **Head Splitting:** The matrices $\mathbf{Q}_i, \mathbf{K}_i, \mathbf{V}_i$ are uniformly split into $k$ heads along the channel dimension [S1]. For head $j$ ($j=1, \dots, k$) of segment $i$:
    $$ \mathbf{Q}_i = [\mathbf{Q}_i^1, \dots, \mathbf{Q}_i^k], \quad \mathbf{K}_i = [\mathbf{K}_i^1, \dots, \mathbf{K}_i^k], \quad \mathbf{V}_i = [\mathbf{V}_i^1, \dots, \mathbf{V}_i^k] $$
    Each head tensor has shape $\mathbb{R}^{\frac{N}{M} \times d_h}$ where $d_h = C/k$ [S1].

4.  **Local Self-Attention:** Compute self-attention for each head $j$ within segment $i$:
    $$ \mathbf{H}_i^j = \text{Attn}(\mathbf{Q}_i^j, \mathbf{K}_i^j, \mathbf{V}_i^j) = \text{softmax}\left(\frac{\mathbf{Q}_i^j (\mathbf{K}_i^j)^{\text{T}}}{\alpha_i^j}\right) \mathbf{V}_i^j $$
    The source paper contains a typographical error in Equation 9 by writing $\mathbf{V}_i^j \text{softmax}(\dots)$; the corrected standard attention form is used here to match the stated complexity derivation and dimensional consistency [S1].

5.  **Concatenation and Output:** Concatenate the $k$ heads for segment $i$ along the channel dimension, pass through a fully connected layer, and add the positional embedding $\mathbf{E}_i$:
    $$ \mathbf{Y}_i = \text{FC}([\mathbf{H}_i^1, \dots, \mathbf{H}_i^k]) + \mathbf{E}_i $$
    where $\mathbf{Y}_i \in \mathbb{R}^{\frac{N}{M} \times C}$ [S1].

6.  **Reassembly:** Concatenate all segment outputs $\mathbf{Y}_i$ to form the final feature map for the block, which is then processed by subsequent LSABs and fully connected layers to produce $\mathbf{D}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LineSegmentMSA(nn.Module):
    def __init__(self, C, k, M):
        super().__init__()
        self.C = C
        self.k = k
        self.M = M
        self.d_h = C // k
        self.W_Q = nn.Linear(C, C, bias=False)
        self.W_K = nn.Linear(C, C, bias=False)
        self.W_V = nn.Linear(C, C, bias=False)
        # Learnable scaling parameters per head
        self.alpha = nn.Parameter(torch.ones(k))
        # Output projection
        self.W_O = nn.Linear(C, C, bias=False)
        # Positional embedding is registered dynamically based on segment size
        self.pos_embed = None

    def forward(self, X, pos_embed):
        """
        X: (N, C)
        pos_embed: (M, N//M, C)
        Returns: (N, C)
        """
        N, C = X.shape
        segment_size = N // self.M
        assert N % self.M == 0, "N must be divisible by M"

        # 1. Partition X into M segments
        X_seg = X.view(self.M, segment_size, C)

        # 2. Linear Projections
        Q = self.W_Q(X_seg)
        K = self.W_K(X_seg)
        V = self.W_V(X_seg)

        # 3. Split into k heads
        # Q: (M, N/M, C) -> (M, N/M, k, d_h) -> (M, k, N/M, d_h)
        Q = Q.view(self.M, segment_size, self.k, self.d_h).transpose(1, 2)
        K = K.view(self.M, segment_size, self.k, self.d_h).transpose(1, 2)
        V = V.view(self.M, segment_size, self.k, self.d_h).transpose(1, 2)

        # 4. Compute Attention: softmax(Q K^T / alpha) V
        # Q: (M, k, N/M, d_h), K^T: (M, k, d_h, N/M) -> scores: (M, k, N/M, N/M)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.alpha.view(1, self.k, 1, 1)
        attn = F.softmax(scores, dim=-1)
        out_heads = torch.matmul(attn, V)

        # 5. Concatenate heads
        # out_heads: (M, k, N/M, d_h) -> (M, N/M, C)
        out_heads = out_heads.transpose(1, 2).contiguous().view(self.M, segment_size, C)

        # 6. Output Projection and Add Positional Embedding
        out_proj = self.W_O(out_heads)
        Y = out_proj + pos_embed

        # 7. Reshape back to (N, C)
        return Y.view(N, C)
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** Ensure $M$ divides $N$ evenly; otherwise, padding or truncation is required [G].
*   **Precision:** The learnable scaling parameter $\alpha_i^j$ prevents vanishing gradients in the softmax exponent, replacing the fixed $\sqrt{d_h}$ scaling used in standard attention [S1].
*   **Boundary Conditions:** The partitioning assumes points are ordered along the X-ray trajectory to preserve spatial continuity within segments [G].

## Subtopics

### SAX-NeRF
A sparse-view X-ray 3D reconstruction framework that uses Lineformer as its backbone to capture internal structural dependencies in X-ray projections [S1]. It is chosen when modeling radiodensity penetration through objects is required rather than surface reflection [S1]. [Link](8996-generalizable-radiance-fields-via-transformer-attention.md)

### Masked Local-Global (MLG) Ray Sampling
A sampling strategy used alongside Lineformer to extract contextual and geometric information by segmenting informative foreground regions and sampling X-rays from patches and random pixels [S1]. It is chosen to overcome the limitations of naive pixel-level sampling in capturing local 2D structures [S1]. [Link](24333-sparse-view-tomographic-reconstruction.md)

## Operating characteristics
*   **Time Complexity:** The computational complexity of LS-MSA is $\mathcal{O}(\text{LS-MSA}) = \frac{2NC^2}{k}$, which is linear with respect to the number of input points $N$ [S1]. This contrasts with Global Multi-Head Self-Attention (G-MSA) complexity of $\mathcal{O}(\text{G-MSA}) = 2N^2C$, which is quadratic in $N$ [S1].
*   **Memory Complexity:** Not explicitly given in the sources [S1].
*   **Performance:** In experiments on the X3D dataset, SAX-NeRF with Lineformer surpassed previous NeRF-based methods by 12.56 dB on novel view synthesis and 2.49 dB on CT reconstruction [S1].
*   **Hardware:** Experiments were conducted on an RTX 8000 GPU [S1].
*   **Strengths:** Linear complexity allows for the integration of Transformer blocks into deep networks for X-ray reconstruction, which was previously impeded by the quadratic cost of vanilla Transformers [S1].
*   **Limitations:** Relies on the assumption that internal structures are correlated within line segments of X-rays [S1].

## Background
The Line Segment-based Transformer (Lineformer) was proposed in the paper "Structure-Aware Sparse-View X-Ray 3D Reconstruction" (SAX-NeRF) [S1]. It was introduced to address the limitations of existing methods in capturing structural contents of imaged objects in X-ray imaging, where X-rays penetrate objects and record radiodensity rather than reflecting color [S1]. The method is part of the broader effort to apply deep learning and neural representations to tomographic reconstruction, specifically leveraging the efficiency of Transformers adapted for the geometric priors of X-ray projections [S1].

## Sources
[S1] Structure-Aware Sparse-View X-Ray 3D Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01062, fetched 2026-10-26

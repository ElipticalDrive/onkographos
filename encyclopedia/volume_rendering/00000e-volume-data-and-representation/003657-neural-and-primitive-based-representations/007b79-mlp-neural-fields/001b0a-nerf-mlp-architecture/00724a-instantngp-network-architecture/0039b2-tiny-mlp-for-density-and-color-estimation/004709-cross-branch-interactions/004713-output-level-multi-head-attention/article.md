# Output-level Multi-head Attention

Also called: III. Output-level Multi-head Attention

## Overview
Output-level Multi-head Attention is a module that learns interactions between volume density and color features before producing final predictions [S1, unofficial]. It sets itself apart from its sibling [Input-level Multi-head Attention](11923-input-level-multi-head-attention.md) by operating on the preliminary predicted densities and colors rather than the input feature representations [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Preliminary volume density $\sigma$ (scalar) and preliminary color $c$ (3D vector, typically RGB) for a query 3D point [S1, unofficial].
*   **Output:** Refined volume density $\sigma'$ (scalar) and refined color $c'$ (3D vector) [S1, unofficial].

**Data Structures:**
The module operates on a single feature vector $\zeta$ per query point [S1, unofficial].

**Steps:**
1.  **Concatenation:** Concatenate the preliminary density $\sigma$ and color $c$ to form the feature vector $\zeta$:
    $$ \zeta = [\sigma, c] $$
    Here, $\sigma$ occupies the first dimension, and $c$ occupies the subsequent three dimensions [S1, unofficial].
2.  **Attention Setup:** Set the Query ($Q$), Key ($K$), and Value ($V$) matrices to $\zeta$ [S1, unofficial].
3.  **Multi-head Attention:** Apply multi-head self-attention to the inputs:
    $$ \zeta' = \text{MH-Attn}(\zeta, \zeta, \zeta) $$
4.  **Un-concatenation:** Split the attended output $\zeta'$ back into density and color components:
    *   $\sigma'$ is the first dimension of $\zeta'$ [S1, unofficial].
    *   $c'$ are the remaining three dimensions of $\zeta'$ [S1, unofficial].

**Parameters:**
*   Number of attention heads: Not given in the sources [S1, unofficial].
*   Dimension of $\zeta$: 4 (1 for density, 3 for color) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Density values can vary significantly in scale compared to color values (0-1). Concatenation may require normalization or scaling to ensure stable attention gradients [G].
*   **Boundary Conditions:** Not applicable for the single-point formulation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def output_level_multihead_attention(preliminary_density, preliminary_color, num_heads=4, dim_head=1):
    """
    Applies multi-head attention to concatenated density and color.
    
    Args:
        preliminary_density: Tensor of shape (batch_size, 1).
        preliminary_color: Tensor of shape (batch_size, 3).
        num_heads: Number of attention heads.
        dim_head: Dimension per head. Total dim must match input dim (4).
        
    Returns:
        refined_density: Tensor of shape (batch_size, 1).
        refined_color: Tensor of shape (batch_size, 3).
    """
    # Step 1: Concatenate density and color
    feature = concatenate(preliminary_density, preliminary_color, axis=-1)
    
    # Step 2: Set Q, K, V to feature
    Q = K = V = feature
    
    # Step 3: Apply multi-head attention
    dim = num_heads * dim_head
    # Linear projections (learned parameters)
    W_q = parameter('W_q', (dim, dim))
    W_k = parameter('W_k', (dim, dim))
    W_v = parameter('W_v', (dim, dim))
    W_o = parameter('W_o', (dim, dim))
    
    Q_proj = matmul(Q, W_q.T)
    K_proj = matmul(K, W_k.T)
    V_proj = matmul(V, W_v.T)
    
    # Split into heads
    Q_heads = reshape(Q_proj, (-1, num_heads, dim_head))
    K_heads = reshape(K_proj, (-1, num_heads, dim_head))
    V_heads = reshape(V_proj, (-1, num_heads, dim_head))
    
    # Scaled dot-product attention
    scores = matmul(Q_heads, transpose(K_heads, axes=[0, 2, 1])) / sqrt(dim_head)
    attn_weights = softmax(scores, axis=-1)
    attn_output = matmul(attn_weights, V_heads)
    
    # Concatenate heads and apply output projection
    attn_output = reshape(attn_output, (-1, dim))
    attended_feature = matmul(attn_output, W_o.T)
    
    # Step 4: Un-concatenate
    refined_density = slice(attended_feature, 0, 1)
    refined_color = slice(attended_feature, 1, 4)
    
    return refined_density, refined_color
```

## Subtopics

### [Input-level Multi-head Attention](11923-input-level-multi-head-attention.md)
Input-level Multi-head Attention is a module that applies multi-head self-attention to hybrid encodings (concatenated view directions and hash encoding dimensions) to learn interactions between viewing directions, spatial positions, and neighboring rays. It sets itself apart from its sibling [Output-level Multi-head Attention](11920-output-level-multi-head-attention.md) by operating on the input feature representations before density and color prediction, whereas the output-level variant operates on the preliminary predicted densities and colors.

### Concurrent Weight and Offset Network Evaluation
Concurrent Weight and Offset Network Evaluation is a network architecture modification where the weight and offset networks are evaluated concurrently, splitting the model instead of using two subsequent MLPs for density and color [S3]. The input for the weight network is padded with ones [S3].

## Operating characteristics
*   **Time Complexity:** $O(D^2)$ for the single-point formulation where $D=4$ [G]. If applied to a sequence of length $N$ along a ray, it scales as $O(N^2)$ for self-attention [G].
*   **Memory Complexity:** $O(D)$ for the single-point case [G]. For sequence mode, $O(N \cdot D)$ to store attention matrices [G].
*   **Strengths:** Captures explicit interactions between density and color, which are often correlated but learned separately in standard MLPs [S1, unofficial]. Can model spatial dependencies along rays when extended to sequence mode [G].
*   **Limitations:** Adds computational overhead compared to simple concatenation or MLPs [G]. Requires careful initialization to avoid gradient issues between density and color scales [G].
*   **When to use:** When density and color predictions are decoupled in earlier stages and need to be refined based on their mutual context [G]. When spatial coherence along rays is important [G].

## Background
Output-level Multi-head Attention was introduced in DWTNeRF (Discrete Wavelet Transform Neural Radiance Fields) to boost few-shot neural radiance fields [S1, unofficial]. It is part of the "Cross-branch Interactions" module [S1, unofficial]. The concept of using attention to fuse features is also present in Generalizable Neural Radiance Fields for Novel View Synthesis with Transformer, where a Color-RayDecoder uses multi-head attention to fuse color features of adjacent 3D points along the target ray [S2, unofficial]. LAENeRF uses a concurrent weight and offset network evaluation, which is a related architectural choice for handling density and color prediction [S3].

## Sources
[S1] DWTNeRF: Boosting Few-shot Neural Radiance Fields via Discrete Wavelet Transform, https://arxiv.org/abs/2501.12637v3, fetched 2026-10-27 (unofficial)
[S2] Generalizable Neural Radiance Fields for Novel View Synthesis with Transformer, https://doi.org/10.48550/arxiv.2206.05375, fetched 2026-10-27 (unofficial)
[S3] LAENeRF: Local Appearance Editing for Neural Radiance Fields, https://doi.org/10.1109/cvpr52733.2024.00475, fetched 2026-10-26

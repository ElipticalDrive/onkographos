# 3D Spatial Grouping Network

Also called: Stage 2 Network for 3D Serialization and Grouping

## Overview
The 3D Spatial Grouping Network is a Stage 2 refinement module that optimizes the geometric and appearance attributes of 3D Gaussian Splatting tokens by leveraging local attention mechanisms on sparse 3D points [S1, unofficial]. It builds on [3D Transformer Network Refinement](14648-3d-transformer-network-refinement.md) by explicitly handling sparsity through space-filling curve serialization and localized grouping [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 1024-dimensional GS tokens lifted into 3D space, concatenated with a 256-dimensional error feature map (comprising a 128-channel error branch and a 128-channel image branch) [S1, unofficial].
*   **Output:** A 1024-dimensional residual update applied to each GS token [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A $384^3$ grid covering the scene bounding box [S1, unofficial].
*   **Serialization:** Points are serialized along four space-filling curves: Z-order, Hilbert, and their transposed variants [S1, unofficial].
*   **Grouping:** Points are grouped into blocks of $S=8$ consecutive points in the serialized order [S1, unofficial].

**Algorithm:**
1.  **Feature Fusion:** Project the 1024-dimensional GS token to 512 dimensions. Concatenate this with the 256-dimensional error feature. Project the result to a 512-dimensional point feature [S1, unofficial].
2.  **Voxelization:** Voxelize the GS tokens onto the $384^3$ grid by quantizing coordinates to integer grid indices [S1, unofficial].
3.  **Serialization:** Assign one of the four space-filling curves (Z-order, Hilbert, or their transposes) to each of the 4 transformer blocks [S1, unofficial].
4.  **Local Attention:** For each block, compute self-attention within groups of $S=8$ consecutive points based on the assigned serialization [S1, unofficial].
5.  **Residual Update:** Map the output of the transformer blocks back to a 1024-dimensional residual and add it to the original GS token [S1, unofficial].

**Network Structure:**
*   **Blocks:** 4 pre-norm transformer blocks [S1, unofficial].
*   **Feature Dimension:** 512 [S1, unofficial].
*   **MLP Ratio:** 4 [S1, unofficial].
*   **Self-Attention:** Computed in a 256-dimensional subspace with 16 heads of dimension 16 [S1, unofficial].
*   **Parameters:** 13.2M trainable parameters [S1, unofficial].
*   **Iteration:** Applied with $T=4$ steps, sharing weights across all steps [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def spatial_grouping_network(gs_tokens_1024, error_feature_256, coords, bbox_min, bbox_max):
    N = gs_tokens_1024.shape[0]
    # Step 1: Feature Fusion
    # Project 1024-dim token to 512-dim, concatenate with 256-dim error feature, fuse to 512-dim [S1, unofficial]
    gs_proj = gs_tokens_1024 @ W_1024_to_512.T + b_1024_to_512
    combined = np.concatenate([gs_proj, error_feature_256], axis=-1)
    point_features = combined @ W_768_to_512.T + b_768_to_512

    # Step 2: Voxelization
    grid_size = 384
    cell_size = (bbox_max - bbox_min) / grid_size
    grid_indices = np.floor((coords - bbox_min) / cell_size).astype(int)
    grid_indices = np.clip(grid_indices, 0, grid_size - 1)

    # Step 3: Serialization & Step 4: Local Attention
    # Four blocks, each uses a different space-filling curve [S1, unofficial]
    curves = ['z_order', 'hilbert', 'z_order_transposed', 'hilbert_transposed']
    residual = point_features

    for block_idx in range(4):
        # Compute curve index on quantized grid coordinates [G]
        curve_indices = compute_curve_index(grid_indices, curves[block_idx])
        sort_order = np.argsort(curve_indices)
        sorted_features = point_features[sort_order]

        # Step 4: Local Attention within groups of S=8 [S1, unofficial]
        S = 8
        num_groups = (N + S - 1) // S
        group_outputs = []
        for g in range(num_groups):
            start = g * S
            end = min(start + S, N)
            group = sorted_features[start:end]
            # Self-attention in 256-dim subspace, 16 heads, head dim 16 [S1, unofficial]
            attn_out = multi_head_attention(group, dim=256, num_heads=16, head_dim=16)
            group_outputs.append(attn_out)

        # Scatter back to original positions
        updated_features = np.zeros_like(point_features)
        for g, out in enumerate(group_outputs):
            start = g * S
            end = min(start + S, N)
            updated_features[sort_order[start:end]] = out
        residual = residual + updated_features

    # Step 5: Final Linear Layer
    final_residual = residual @ W_512_to_1024.T + b_512_to_1024
    updated_gs_tokens = gs_tokens_1024 + final_residual
    return updated_gs_tokens

def compute_curve_index(coords, curve_type):
    # Standard space-filling curve index computation [G]
    if curve_type == 'z_order':
        return morton_encode(coords)
    elif curve_type == 'hilbert':
        return hilbert_encode(coords)
    # Transposed variants apply axis permutation before encoding [G]
    return morton_encode(coords[:, [1, 0, 2]])

def morton_encode(coords):
    # Bit-interleaving of coordinate indices [G]
    indices = np.floor((coords - np.min(coords, axis=0)) / np.ptp(coords, axis=0) * 1024).astype(int)
    return interleaved_bits(indices)

def hilbert_encode(coords):
    # Standard Hilbert curve mapping algorithm [G]
    return standard_hilbert(coords)

def multi_head_attention(x, dim, num_heads, head_dim):
    # Standard MHA: Q,K,V = x @ W, split heads, softmax(QK^T/sqrt(d))V, concat, linear out [G]
    return standard_mha(x, dim, num_heads, head_dim)
```

**Parameters:**
*   Grid Size: $384^3$ [S1, unofficial].
*   Group Size ($S$): 8 [S1, unofficial].
*   Number of Blocks: 4 [S1, unofficial].
*   Number of Iterations ($T$): 4 [S1, unofficial].
*   Feature Dimension: 512 [S1, unofficial].
*   Attention Subspace: 256 [S1, unofficial].
*   Number of Heads (Stage 2): 16 [S1, unofficial].
*   Head Dimension: 16 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Voxelization on a $384^3$ grid may lose precision for very small or widely dispersed Gaussians if the bounding box is not tightly fitted [G].
*   **Boundaries:** Points near the boundary of the bounding box may be truncated or incorrectly assigned if voxelization logic does not handle edge cases [G].

## Subtopics

### View-wise Grouping Network
A hierarchical transformer network for Stage 1 that processes image patches with increasing coarseness, using frame-wise and view-wise attention to aggregate features across views [S1, unofficial]. It splits views into non-overlapping groups of two adjacent frames for view-wise group attention layers [S1, unofficial]. The network has 14 layers: Layers 1-2 use 4x4 patch tokens (256-dim) with frame-wise attention; Layers 3-6 use 8x8 patch tokens (512-dim) with frame-wise and view-wise group attention; Layers 7-14 use 16x16 patch tokens (1024-dim) with frame-wise and global attention [S1, unofficial]. All attention modules use a head dimension of 64 [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Dominated by the $384^3$ voxel grid and the storage of GS tokens and error features [S1, unofficial].
*   **Performance:** The network has 13.2M trainable parameters [S1, unofficial]. It is applied with $T=4$ steps with weight sharing [S1, unofficial].
*   **Strengths:** Efficiently handles sparse 3D data by leveraging spatial locality via space-filling curves [S1, unofficial].
*   **Limitations:** Not given in the sources [G].
*   **When to Use:** Not given in the sources [G].
*   **When Not to Use:** Not given in the sources [G].

## Background
The 3D Spatial Grouping Network is part of the FineSplat architecture, introduced in 2026 [S1, unofficial]. It follows Point Transformer V3 for 3D serialization and grouping [S1, unofficial]. The method is trained in three phases: Stage 1, Stage 2 (this network), and end-to-end fine-tuning [S1, unofficial].

## Sources
[S1] FineSplat: Fine Patches, Local Groups, Detailed Splats, https://arxiv.org/abs/2610.25011, fetched 2026-10-29 (unofficial)

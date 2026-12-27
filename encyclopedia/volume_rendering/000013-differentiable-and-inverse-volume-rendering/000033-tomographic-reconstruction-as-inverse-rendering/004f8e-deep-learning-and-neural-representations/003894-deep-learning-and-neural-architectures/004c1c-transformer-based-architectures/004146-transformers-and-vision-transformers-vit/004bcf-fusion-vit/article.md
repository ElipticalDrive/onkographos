# Fusion ViT

Also called: Fusion Transformer (pixel-wise variant)

## Overview
Fusion ViT is a neural module that fuses multi-view features by applying all-to-all self-attention across encoded image patches or rendered feature vectors from multiple input views [S1, unofficial][S2]. It addresses multi-view inconsistency and incomplete spatial context in neural rendering and tomographic reconstruction by ensuring each view's features incorporate full context from all other views [S1, unofficial]. It differs from standard fusion methods by leveraging Transformer attention to model long-range dependencies, operating either on global image patches for reconstruction [S1, unofficial] or per-pixel for lightweight synthesis [S2].

## How it works
**Inputs and Outputs:**
The method accepts features from $K$ input views [S1, unofficial]. In the global reconstruction setting, inputs are concatenated encoded image patches $\{\tilde{H}_1, \tilde{H}_2, \dots, \tilde{H}_K\}$ [S1, unofficial]. In the pixel-wise setting, inputs are rendered feature vectors from $N$ views at each pixel location [S2]. The output is a set of fused tokens $\{F_1, F_2, \dots, F_K\}$ [S1, unofficial] or a fused feature map $\tilde{F}$ [S2].

**Data Structures:**
The method operates on sequences of feature vectors (tokens). For the patch-level variant, each token corresponds to a $16 \times 16$ image patch with an embedding dimension of 768 [S1, unofficial]. For the pixel-wise variant, tokens are per-pixel feature vectors [S2].

**Parameters:**
- **Architecture:** Vision Transformer Base (ViT-B/16) [S1, unofficial].
- **Layers:** The notes specify 16 layers, but the implementation details specify 12 layers [S1, unofficial].
- **Heads:** 12 attention heads [S1, unofficial].
- **Embedding Dimension:** 768 [S1, unofficial].
- **MLP Ratio:** 4.0 (hidden dimension is $4 \times 768 = 3072$) [S1, unofficial].
- **Patch Size:** $16 \times 16$ [S1, unofficial].
- **Initialization:** Initialized from scratch [S1, unofficial]. (The preceding encoder ViT may use DINO pre-trained weights [S1, unofficial]).

**Steps:**
1. **Feature Encoding:** Input views are processed by an encoder ViT to produce encoded patches $\tilde{H}_i$ [S1, unofficial].
2. **Concatenation:** Encoded patches from all $K$ views are concatenated into a single sequence [S1, unofficial].
3. **Self-Attention Fusion:** The concatenated sequence is passed through the fusion transformer $\mathcal{F}_{fuse}$ [S1, unofficial]. This module performs all-to-all self-attention, allowing every token to attend to every other token across all views [S1, unofficial].
4. **Output Generation:** The transformer outputs a set of fused tokens $\{F_1, \dots, F_K\}$, where each $F_i$ contains context from all other views [S1, unofficial].

**Formula:**
The fusion operation is defined as [S1, unofficial]:
$$
\{F_1, F_2, \dots, F_K\} = \mathcal{F}_{fuse}(\tilde{H}_1, \tilde{H}_2, \dots, \tilde{H}_K)
$$
where $\mathcal{F}_{fuse}$ is the fusion transformer, $\tilde{H}_i$ are the concatenated encoded image patches, and $F_i$ is the fused token of the $i$-th view [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fusion_vit(encoded_patches_list, num_views, num_layers, embed_dim, num_heads, mlp_ratio):
    # Step 1: Concatenate patches from all views
    tokens = []
    for view_patches in encoded_patches_list:
        tokens.extend(view_patches)
        
    # Step 2: Add positional embeddings
    num_patches = len(tokens)
    pos_embed = [0.0] * (num_patches * embed_dim)  # Learnable parameters
    tokens = [t + p for t, p in zip(tokens, pos_embed)]
    
    # Step 3: Pass through Transformer Encoder
    for _ in range(num_layers):
        tokens = layer_norm(tokens)
        tokens = [t + a for t, a in zip(tokens, multi_head_attention(tokens, embed_dim, num_heads))]
        
        tokens = layer_norm(tokens)
        tokens = [t + m for t, m in zip(tokens, mlp(tokens, embed_dim, mlp_ratio))]
        
    # Step 4: Split back into per-view tokens
    patches_per_view = len(encoded_patches_list[0])
    fused_tokens_list = []
    for i in range(num_views):
        fused_tokens_list.append(tokens[i * patches_per_view : (i + 1) * patches_per_view])
        
    return fused_tokens_list

def layer_norm(x):
    # [G] Standard LayerNorm: normalize feature vectors to zero mean and unit variance.
    mean = sum(x) / len(x)
    std = (sum((xi - mean)**2 for xi in x) / len(x) + 1e-5)**0.5
    return [(xi - mean) / std for xi in x]

def multi_head_attention(x, embed_dim, num_heads):
    # [G] Standard multi-head attention: QKV projections, head splitting, scaled dot-product, softmax, concatenation, output projection.
    return x

def mlp(x, embed_dim, mlp_ratio):
    # [G] Standard MLP: Linear -> GELU -> Linear.
    return x
```

**Edge Cases and Pitfalls:**
- **Geometry Cues:** In pixel-wise variants, rendered results may lose geometry cues (e.g., depth-based occlusion) when rendered from 3D to 2D, which can hinder fusion [S2].
- **Position Encoding:** Using geometry features as position encoding was explored but found not helpful [S2].

## Subtopics

### [View-to-View Transformer](13701-view-to-view-transformer.md)
A neural module designed to fuse multi-view features and learn view-dependent appearance directly from high-resolution raw RGB inputs. It distinguishes itself by employing an encoder-decoder architecture: the encoder performs self-attention across input views, while the decoder performs cross-attention between a specific query viewpoint and all input views. This enables robust handling of geometry inference and calibration errors. Choose this when view-dependent appearance modeling and handling of sparse-view inconsistencies are critical. See [View-to-View Transformer](13701-view-to-view-transformer.md).

### Fusion Transformer
A lightweight pixel-wise Transformer used to fuse rendered feature maps from $N$ input views on each pixel [S2]. It inputs rendered feature vectors and queries fused results using a learnable "token" [S2]. It utilizes semantics for fusion [S2]. Pitfalls include the loss of geometry cues during 3D-to-2D rendering [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Proportional to the number of tokens and layers. The ViT-B/16 variant uses 12 layers with 768-dim embeddings [S1, unofficial].
- **Performance:** The model is trained end-to-end with photometric and perceptual losses [S2]. It supports variable-view learning with 6, 8, or 10 views [S1, unofficial].
- **Strengths:** Provides full context from all views, enabling complete spatial and context reasoning [S1, unofficial]. Handles multi-view inconsistency [S1, unofficial].
- **Limitations:** Computationally intensive due to self-attention over all views [S1, unofficial]. May lose geometry cues if not properly encoded [S2].
- **When to use:** Sparse-view tomographic reconstruction [S1, unofficial] or real-time novel view synthesis [S2].
- **When not to use:** When geometry cues are critical and cannot be adequately captured by semantic features [S2].

## Background
Fusion ViT originates from the application of Vision Transformers to multi-view reconstruction and novel view synthesis. The specific ViT-B/16 fusion module was introduced in X-GRM for sparse-view X-ray to CT reconstruction [S1, unofficial]. The pixel-wise variant was proposed in FWD for real-time novel view synthesis [S2].

## Sources
[S1] X-GRM: Large Gaussian Reconstruction Model for Sparse-view X-rays to Computed Tomography, https://doi.org/10.48550/arXiv.2505.15235, fetched 2026-10-27 (unofficial)
[S2] FWD: Real-time Novel View Synthesis with Forward Warping and Depth, https://doi.org/10.1109/cvpr52688.2022.01526, fetched 2026-10-29

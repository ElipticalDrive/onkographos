# Gaussian Decoding from Scene Tokens

Also called: Scene Token Fusion and Gaussian Decoding, Scene Token Gaussian Decoding

## Overview
Gaussian Decoding from Scene Tokens maps learned scene tokens into a set of freely placed 3D Gaussian primitives, allowing each token to represent a surface region with variable spatial extent and complexity [S1, unofficial]. It differs from standard Gaussian Splatting by decoupling Gaussian center prediction from fixed ray intersections, enabling the decoder to place Gaussians anywhere in 3D space rather than anchoring them to specific rays [S1, unofficial]. This approach builds on [GS-LRM](6072-gs-lrm.md) by introducing a fusion stage that integrates geometry and appearance information before decoding [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scene tokens $\stok_k$ (derived from fused geometry and visual features), color embeddings, and camera parameters [S1, unofficial].
*   **Outputs:** A set of $G$ 3D Gaussians per scene token, each defined by 23 parameters [S1, unofficial].

**Data Structures:**
*   **Scene Token ($\stok_k$):** A vector representation for the $k$-th scene region [S1, unofficial].
*   **Geometry Tokens:** Derived from backbone features, serving as keys in cross-attention [S1, unofficial].
*   **Visual Tokens:** Layer-specific features serving as values in cross-attention [S1, unofficial].
*   **Color Embedding:** Appearance information used in the final residual cross-attention [S1, unofficial].
*   **Gaussian Parameters:** Each Gaussian $j$ in token $k$ has: $\gmean_{kj} \in \mathbb{R}^3$ (center), $\gscale_{kj} \in \mathbb{R}^3$ (scale), $\grot_{kj} \in \mathbb{R}^4$ (rotation as unit quaternion), $\gopac_{kj} \in \mathbb{R}$ (opacity), and $\gcolor_{kj}$ (color via degree-1 spherical harmonics) [S1, unofficial].

**Numbered Steps:**
1.  **Fusion:** Perform fusion using three blocks [S1, unofficial]. Each block consists of:
    *   **Cross-Attention:** Queries are scene tokens; keys are geometry tokens; values are visual tokens from one backbone layer (deepest first) [S1, unofficial].
    *   **Self-Attention:** Among scene tokens [S1, unofficial].
    *   *Parameters:* 24 attention heads, MLP ratio 4, GELU activation, and residual gates initialized to 0.01 [S1, unofficial].
2.  **Appearance Injection:** Apply a final residual cross-attention with the color embedding as values to add appearance information to the scene tokens [S1, unofficial].
3.  **Decoding:** Decode each scene token into $G$ Gaussians using a two-layer MLP [S1, unofficial].
4.  **Parameter Constraints:** Apply squared-hinge penalties to keep scales in $[10^{-6}, 0.1]$, opacities above 0.01, and positions within a radius of 10 [S1, unofficial].

**Formula:**
The set of Gaussians $\mathcal{G}_k$ for token $k$ is decoded as:
$$
\mathcal {G}_k = \left \{ \left ( \gmean _{kj}, \gscale _{kj}, \grot _{kj}, \gopac _{kj}, \gcolor _{kj} \right ) \right \}_{j=1}^{\ngs } = D(\stok _k)
$$
where $D$ is the MLP decoder, $\ngs = G$ is the number of Gaussians per token, and the full scene is assembled from all $K$ tokens [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_decode_from_scene_tokens(scene_tokens, geometry_tokens, visual_tokens_layers, color_embedding):
    """
    Decodes scene tokens into 3D Gaussians.
    
    Args:
        scene_tokens: List of K vectors, shape (D_token,)
        geometry_tokens: List of vectors, shape (D_geo,)
        visual_tokens_layers: List of 3 lists of vectors, deepest first
        color_embedding: List of vectors, shape (D_color,)
        
    Returns:
        gaussians: List of K lists, each containing G Gaussian parameter dicts.
    """
    K = len(scene_tokens)
    G = 32  # Number of Gaussians per token [S1, unofficial]
    current_tokens = [list(t) for t in scene_tokens]

    # Step 1: Fusion Blocks (3 blocks)
    for i in range(3):
        # Cross-attention: Q=current_tokens, K=geometry_tokens, V=visual_tokens_layers[i]
        cross_out = scaled_dot_product_attention(current_tokens, geometry_tokens, visual_tokens_layers[i], num_heads=24)
        current_tokens = [add_vectors(t, c) for t, c in zip(current_tokens, cross_out)]
        
        # Self-attention among scene tokens
        self_out = scaled_dot_product_attention(current_tokens, current_tokens, current_tokens, num_heads=24)
        current_tokens = [add_vectors(t, s) for t, s in zip(current_tokens, self_out)]

    # Step 2: Appearance Injection
    # Final residual cross-attention with color embedding as values
    app_out = scaled_dot_product_attention(current_tokens, geometry_tokens, color_embedding, num_heads=24)
    current_tokens = [add_vectors(t, a) for t, a in zip(current_tokens, app_out)]

    # Step 3: Decode to Gaussians (Two-layer MLP)
    gaussians = []
    for k in range(K):
        token = current_tokens[k]
        # MLP forward: Linear -> Activation -> Linear
        # Note: Activation function for the MLP decoder is not specified in the sources [G]
        hidden = [gelu(dot(token, w1_col) + b1) for w1_col, b1 in zip(w1_cols, b1s)]
        params = [dot(hidden, w2_col) + b2 for w2_col, b2 in zip(w2_cols, b2s)]
        
        token_gaussians = []
        for j in range(G):
            offset = j * 23
            g_mean = params[offset : offset+3]
            g_scale = params[offset+3 : offset+6]
            g_rot = params[offset+6 : offset+10]
            g_opac = params[offset+10]
            g_color = params[offset+11 : offset+23]  # Degree-1 SH coefficients (12 values)
            
            token_gaussians.append({
                'mean': g_mean, 'scale': g_scale, 'rot': g_rot,
                'opacity': g_opac, 'color': g_color
            })
        gaussians.append(token_gaussians)
    return gaussians

def scaled_dot_product_attention(Q, K, V, num_heads=24):
    d_model = len(Q[0])
    d_k = d_model // num_heads
    Q_heads = reshape_heads(Q, num_heads, d_k)
    K_heads = reshape_heads(K, num_heads, d_k)
    V_heads = reshape_heads(V, num_heads, d_k)
    
    scores = matmul(Q_heads, transpose(K_heads)) / sqrt(d_k)
    attn_weights = softmax(scores, axis=-1)
    out = matmul(attn_weights, V_heads)
    out = concat_heads(out, num_heads, d_k)
    return out

def reshape_heads(tensor, num_heads, d_k):
    return [tensor[i*num_heads + h] for i in range(len(tensor)//num_heads) for h in range(num_heads)]

def concat_heads(tensor, num_heads, d_k):
    return [tensor[i*num_heads + h] for h in range(num_heads) for i in range(len(tensor)//num_heads)]

def gelu(x):
    return 0.5 * x * (1 + tanh(sqrt(2.0 / pi) * (x + 0.044715 * x**3)))

def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def add_vectors(a, b):
    return [ai + bi for ai, bi in zip(a, b)]

def matmul(A, B):
    return [[dot(row_a, col_b) for col_b in transpose(B)] for row_a in A]

def transpose(M):
    return [[M[i][j] for i in range(len(M))] for j in range(len(M[0]))]

def softmax(x, axis=-1):
    max_x = max(x)
    exp_x = [exp(xi - max_x) for xi in x]
    sum_exp = sum(exp_x)
    return [e / sum_exp for e in exp_x]
```

**Parameters:**
*   $G=32$: Number of Gaussians per scene token [S1, unofficial].
*   Degree-1 spherical harmonics: Used for color representation [S1, unofficial].
*   Cross-attention: 24 heads, MLP ratio 4, GELU activation, residual gates initialized to 0.01 [S1, unofficial].
*   Reference frame: All geometry is expressed in the coordinate frame of the first input camera [S1, unofficial].
*   Scene scale: Normalized so that the median distance of input depth points to the origin is one [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Free Placement:** Nothing constrains decoded Gaussians to stay near their source patch; the decoder can place them anywhere in 3D [S1, unofficial]. This requires auxiliary losses (e.g., Cone loss) to ground Gaussians in their source patch [S1, unofficial].
*   **Precision:** Scales are constrained to $[10^{-6}, 0.1]$ and opacities above 0.01 to prevent numerical instability [S1, unofficial].
*   **Boundaries:** Positions are constrained within a radius of 10 [S1, unofficial].

## Subtopics

### [Depth and Gaussian Decoding](18077-depth-and-gaussian-decoding.md)
A variant that predicts depth from features to map pixel-aligned predictions to 3D space, decoupling Gaussian center prediction from fixed ray intersections. It differs by inferring geometry directly from latent features without relying on encoder-side depth maps. Choose this when explicit 3D geometry reconstruction from feature streams is required without external depth inputs.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On DL3DV at 6 views, $G=32$ gains 0.34 to 0.36 dB PSNR over $G=8$, while $G=64$ adds at most 0.08 dB at twice the Gaussians [S1, unofficial].
*   **Scaling:** The number of Gaussians per token can be varied ($G=8, 16, 32, 64$), with diminishing returns for higher $G$ [S1, unofficial].
*   **Strengths:** Allows tokens to spread Gaussians over observed regions with variable complexity; free placement offers flexibility [S1, unofficial].
*   **Limitations:** Requires auxiliary losses (Cone loss) to prevent Gaussians from drifting away from their source patch; no guarantee of association between token and observation [S1, unofficial].
*   **When to Use:** When flexible, region-based Gaussian representation is needed and computational budget allows for transformer-based fusion [S1, unofficial].
*   **When Not to Use:** When strict ray-anchored Gaussian placement is required or when the scene lacks sufficient multi-view coverage to ground freely placed Gaussians [S1, unofficial].

## Background
Originated in ZipSplat (Lin et al., 2026), which builds on DA3-Giant [S1, unofficial]. The method uses features from three backbone layers merged into geometry tokens, fused into scene tokens, and decoded into Gaussians [S1, unofficial]. It is trained on RealEstate10K and DL3DV datasets [S1, unofficial].

## Sources
[S1] ZipSplat: Fewer Gaussians, Better Splats, https://doi.org/10.48550/arXiv.2606.05102, fetched 2026-10-29 (unofficial)

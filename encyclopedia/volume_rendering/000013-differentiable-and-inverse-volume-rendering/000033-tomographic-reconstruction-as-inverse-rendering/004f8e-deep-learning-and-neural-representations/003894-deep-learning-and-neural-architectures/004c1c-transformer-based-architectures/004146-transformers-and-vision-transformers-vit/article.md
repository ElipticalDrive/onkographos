# Transformers and Vision Transformers (ViT)
Also called: Vision Transformer

## Overview
Transformers compute pairwise attention over input tokens to capture long-range dependencies that local convolutions miss [S1, unofficial]. The Vision Transformer (ViT) adapts this architecture for image data by treating fixed-size patches as tokens [S1, unofficial]. In volume rendering, these models are used for super-resolution and denoising, where their ability to attend across the full spatial extent of a subvolume helps recover large-scale structures that local convolutions miss [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A sequence of tokens representing image patches or volume features [G].
- Output: Processed token embeddings with global context [G].

**Data Structures:**
- Tokens: Vectors of dimension $d_{model}$ [G].
- Positional Encodings: Sinusoidal vectors added to token embeddings [G].

**Steps:**
1. **Patch Embedding:** Divide the input image into fixed-size patches and treat each patch as a token [S1, unofficial].
2. **Positional Encoding:** Add sinusoidal positional encodings to the patch embeddings to retain spatial information [G].
3. **Self-Attention:** Compute pairwise attention scores between all tokens to capture long-range dependencies [S1, unofficial]. For each query $q$, key $k$, and value $v$:
   $$Attention(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
4. **Feed-Forward Network:** Pass the attended tokens through a position-wise feed-forward network [G].
5. **Residual Connections and Layer Normalization:** Apply residual connections and layer normalization after the attention and feed-forward layers [G].

**Parameters:**
- $d_{model}$: Model dimension [G].
- $d_k$: Dimension of the key vectors [G].
- Number of attention heads [G].
- Number of transformer layers [G].

**Edge Cases and Pitfalls:**
- **Precision:** Not given in the sources. [G]
- **Boundaries:** Not given in the sources. [G]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_task_modulated_pe(pos, d_model, TR=1.0):
    """Computes task-modulated sinusoidal positional encodings for all dimensions [S2]."""
    pe = [0.0] * d_model
    for i in range(d_model // 2):
        angle = pos / (10000 ** (2 * i / d_model))
        pe[2 * i] = math.sin(angle) * TR
        pe[2 * i + 1] = math.cos(angle) * TR
    return pe

def compute_attention(Q, K, V, d_k):
    """Standard scaled dot-product attention [G]."""
    n = len(Q)
    d = len(Q[0])
    scale = math.sqrt(d_k)
    scores = [[sum(Q[i][k] * K[j][k] for k in range(d)) / scale for j in range(n)] for i in range(n)]
    exp_scores = [[math.exp(s - max(row)) for s in row] for row in scores]
    softmax_scores = [[e / sum(row) for e in row] for row in exp_scores]
    output = [[sum(softmax_scores[i][j] * V[j][v] for j in range(n)) for v in range(d)] for i in range(n)]
    return output

class ViT:
    def __init__(self, d_model, d_k, num_heads, num_layers, patch_size, img_size):
        self.d_model = d_model
        self.d_k = d_k
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

    def forward(self, patches, TR=1.0):
        # 1. Patch embedding (assumes patches is a list of d_model vectors) [G]
        tokens = [list(p) for p in patches]

        # 2. Add task-modulated positional encoding [S2]
        for i in range(self.num_patches):
            pe = compute_task_modulated_pe(i, self.d_model, TR)
            tokens[i] = [tokens[i][j] + pe[j] for j in range(self.d_model)]

        # 3. Transformer blocks [G]
        for _ in range(self.num_layers):
            Q, K, V = tokens, tokens, tokens
            attn_out = compute_attention(Q, K, V, self.d_k)
            # Residual connection [G]
            tokens = [[tokens[i][j] + attn_out[i][j] for j in range(self.d_model)] for i in range(self.num_patches)]
            # Layer normalization [G]
            tokens = [[tokens[i][j] / math.sqrt(sum(tokens[i][k]**2 for k in range(self.d_model))) for j in range(self.d_model)] for i in range(self.num_patches)]
            # Feed-forward network [G]
            # (Standard position-wise MLP omitted; applies linear transformations and activation per token)
        return tokens
```

## Subtopics

### [Fusion ViT](13080-fusion-vit.md)
Fusion ViT is a neural module designed to fuse multi-view features by performing all-to-all self-attention over encoded image patches or rendered feature vectors from multiple input views. It solves the problem of multi-view inconsistency and incomplete context in neural rendering and tomographic reconstruction by providing each view's features with full spatial and semantic context from all other views. It distinguishes itself from standard fusion methods by leveraging the Transformer's ability to model long-range dependencies across views, either at the patch level for global reconstruction or at the pixel level for lightweight synthesis.

### Task Dynamic Modulation Layer
A layer that adjusts self-attention weights according to task demands by computing a task relevance score for each feature, allowing the model to focus on information relevant to specific tasks (texture, shape, color, depth) in a multi-task learning environment [S2]. It optimizes the weight distribution of each head in the attention mechanism by analyzing task-related contextual information [S2].

**Formula:**
Compute the even-indexed positional encoding with task modulation:
$$PE(pos, 2i) = \sin(pos / 10000^{2i/d_{model}}) \cdot TR$$
Compute the odd-indexed positional encoding with task modulation:
$$PE(pos, 2i + 1) = \cos(pos / 10000^{2i/d_{model}}) \cdot TR$$
Here $pos$ is the position, $i$ is the index, $d_{model}$ is the model dimension, and $TR$ is the task relevance score [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Captures long-range dependencies effectively, which is crucial for recovering large-scale structures in volume super-resolution and denoising [S1, unofficial].
- **Limitations:** Not given in the sources. [G]
- **When to Use:** When global context is more important than local details, such as in volume super-resolution or denoising [S1, unofficial].
- **When Not to Use:** Not given in the sources. [G]

## Background
The Transformer architecture was introduced by Vaswani et al. [S1, unofficial]. The Vision Transformer (ViT) adapts this for images by treating fixed-size patches as tokens [S1, unofficial]. Transformers have been applied to volume super-resolution and denoising, leveraging their ability to attend across the full spatial extent of a subvolume [S1, unofficial].

## Sources
[S1] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S2] 3D reconstruction of toys based on adaptive scaled neural radiation field., https://doi.org/10.7717/peerj-cs.3053, fetched 2026-10-26

# Transformers and Vision Transformers (ViT)

Also called: Vision Transformer

## Overview
Transformers and Vision Transformers (ViT) are neural architectures that compute pairwise attention over input tokens to capture long-range dependencies, addressing the limitations of local convolutions in volume super-resolution and denoising [S1, unofficial]. While standard Transformers operate on sequence tokens, ViT adapts this mechanism for image and volume data by treating fixed-size spatial patches as tokens, enabling the model to attend across the full spatial extent of a subvolume to recover large-scale structures [S1, unofficial]. This distinguishes ViT from convolutional approaches by explicitly modeling global context rather than relying on local receptive fields [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** An image or volume divided into fixed-size patches, which are linearly embedded to form the token sequence [S1, unofficial][G].
*   **Output:** A sequence of transformed tokens representing the encoded features, which can be used for downstream tasks such as reconstruction, super-resolution, or classification [G].

**Data Structures:**
*   **Tokens:** A sequence of vectors $\mathbf{z}_0, \mathbf{z}_1, \dots, \mathbf{z}_{N-1}$, where $N$ is the number of patches [G]. Each token $\mathbf{z}_i \in \mathbb{R}^{d_{model}}$ [G].
*   **Positional Encoding:** A vector $\mathbf{PE}$ added to the token embeddings to retain spatial information, as the self-attention mechanism is permutation-invariant [G].

**Steps:**
1.  **Patch Embedding:** The input volume or image is divided into non-overlapping patches of size $P \times P \times P$ (for 3D) or $P \times P$ (for 2D) [G]. Each patch is flattened and projected into a $d_{model}$-dimensional embedding space using a linear layer [G].
2.  **Add Positional Encoding:** Learnable or fixed positional encodings are added to the patch embeddings to provide spatial context [G].
3.  **Self-Attention:** Compute pairwise attention scores between all tokens [S1, unofficial]. For a token $i$, the attention weight $A_{ij}$ with token $j$ is computed as:
    $$ A_{ij} = \frac{\exp(\mathbf{q}_i^T \mathbf{k}_j / \sqrt{d_k})}{\sum_{l} \exp(\mathbf{q}_i^T \mathbf{k}_l / \sqrt{d_k})} $$
    where $\mathbf{q}_i$ and $\mathbf{k}_j$ are the query and key vectors for tokens $i$ and $j$, respectively, and $d_k$ is the dimension of the key vectors [G].
4.  **Weighted Sum:** The output for token $i$ is the weighted sum of value vectors $\mathbf{v}_j$:
    $$ \mathbf{z}_i' = \sum_{j} A_{ij} \mathbf{v}_j $$
    [G].
5.  **Feed-Forward Network:** Each token representation is passed through a position-wise feed-forward network (FFN), typically consisting of two linear layers with a non-linearity in between [G].
6.  **Residual Connections and Layer Normalization:** Residual connections and layer normalization are applied after the self-attention and FFN layers to stabilize training [G].

**Parameters:**
*   $d_{model}$: Model dimension (e.g., 768, 1024) [G].
*   $P$: Patch size [G].
*   $N$: Number of patches [G].
*   $h$: Number of attention heads [G].

**Edge Cases and Pitfalls:**
*   **Boundary Effects:** Patches at the boundaries of the volume may have less context [G]. Padding or specific boundary handling may be required [G].
*   **Computational Cost:** Self-attention scales quadratically with the number of tokens $N^2$, which can be prohibitive for high-resolution volumes [G].

## Subtopics

### [Fusion ViT](13080-fusion-vit.md)
Fusion ViT is a neural module designed to fuse multi-view features by performing all-to-all self-attention over encoded image patches or rendered feature vectors from multiple input views. It solves the problem of multi-view inconsistency and incomplete context in neural rendering and tomographic reconstruction by providing each view's features with full spatial and semantic context from all other views. It distinguishes itself from standard fusion methods by leveraging the Transformer's ability to model long-range dependencies across views, either at the patch level for global reconstruction or at the pixel level for lightweight synthesis.

### Task Dynamic Modulation Layer
A layer that adjusts self-attention weights according to task demands by computing a task relevance score for each feature, allowing the model to focus on information relevant to specific tasks (texture, shape, color, depth) in a multi-task learning environment [S2]. It optimizes the weight distribution of each head in the attention mechanism by analyzing task-related contextual information [S2]. The positional encoding is modulated by a task relevance score $TR$:
$$ PE(pos, 2i) = \sin\left(\frac{pos}{10,000^{2i/d_{model}}}\right) \cdot TR $$
$$ PE(pos, 2i + 1) = \cos\left(\frac{pos}{10,000^{2i/d_{model}}}\right) \cdot TR $$
where $pos$ is the position, $i$ is the index, $d_{model}$ is the model dimension, and $TR$ is the task relevance score [S2].

## Operating characteristics
*   **Time Complexity:** Self-attention scales as $O(N^2 d_{model})$, where $N$ is the number of tokens [G]. This can be a bottleneck for high-resolution volumes [G].
*   **Memory Complexity:** $O(N^2)$ to store the attention matrix [G].
*   **Strengths:** Captures long-range dependencies effectively; suitable for tasks requiring global context such as volume super-resolution and denoising [S1, unofficial].
*   **Limitations:** High computational cost for large inputs; requires significant data for training to avoid overfitting [G].
*   **When to Use:** When long-range spatial dependencies are critical and computational resources allow for quadratic scaling [G].
*   **When Not to Use:** For real-time applications with strict latency constraints or very high-resolution volumes where linear attention variants might be preferred [G].

## Background
The Transformer architecture was introduced by Vaswani et al. [146] for sequence modeling, computing pairwise attention over input tokens [S1, unofficial]. The Vision Transformer (ViT) [25] adapted this for images by treating fixed-size patches as tokens [S1, unofficial]. Transformers have been applied to volume super-resolution and denoising, where their ability to attend across the full spatial extent of a subvolume helps recover large-scale structures that local convolutions miss [S1, unofficial].

## Sources
[S1] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S2] 3D reconstruction of toys based on adaptive scaled neural radiation field., https://doi.org/10.7717/peerj-cs.3053, fetched 2026-10-26

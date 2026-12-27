# X-ray Reconstruction Transformer

Also called: X-former

## Overview
The X-ray Reconstruction Transformer is a transformer-based architecture designed to encode multi-view X-ray projections into latent tokens and fuse them across views to produce features for 3D volume reconstruction [S1, unofficial][S2]. It addresses the scaling limitations of CNN-based methods and the rigidity of fixed-view architectures by supporting an arbitrary number of input projections [S2]. Unlike sibling methods that rely on fixed projection counts or simpler encoders, the architecture employs a dual-stage design: an image tokenizer for variable-view processing and a Transformer-based encoder tailored for flexible token fusion [S2]. It distinguishes itself by employing Reference-Point Plücker Coordinates (RPPC) for camera conditioning and, in its DINO-based variant, leveraging a 16-layer Fusion ViT for high-quality reconstruction [S1, unofficial][S2].

## How it works
The method operates in two primary phases: tokenization of multi-view inputs and encoding/fusion of those tokens [S1, unofficial][S2]. Two distinct architectural configurations are described in the sources: the X-former (X-LRM) which uses an MLP-based image tokenizer and a custom Transformer encoder, and a DINO-based variant which uses a DINO encoder and a Fusion ViT [S1, unofficial][S2]. Both share the goal of mapping projections to a 3D volume representation [S1, unofficial][S2].

### Inputs and Outputs
*   **Inputs:** A set of $K$ X-ray projections $\mathbf{I}_i \in \mathbb{R}^{H \times W \times 1}$ for $i = 1, \dots, K$, and their corresponding camera conditions $\mathbf{C}_i$ [S2]. The number of views $K$ is variable [S2].
*   **Outputs:** The transformer outputs encoded feature tokens $\mathbf{F}$ or view-specific fused tokens $\{F_1, \dots, F_K\}$ [S1, unofficial][S2]. These tokens are subsequently passed to a downstream implicit neural field to predict the 3D CT volume $\hat{\mathbf{U}}$ [S2].

### Data Structures
*   **Input Tensor $\mathbf{X}_i$:** Concatenation of the projection and camera condition: $\mathbf{X}_i = [\mathbf{I}_i, \mathbf{C}_i] \in \mathbb{R}^{H \times W \times 7}$ [S2].
*   **Patch Tokens $\mathbf{H}$:** Initial patch-wise tokens derived from the tokenizer, shape $\mathbb{R}^{n \times d_E}$, where $n$ is the total number of patches across all views and $d_E$ is the hidden dimension [S2].
*   **Encoded Tokens $\mathbf{F}$:** Output of the image encoder, shape $\mathbb{R}^{n \times d_E}$ [S2].
*   **Fused Tokens $\{F_1, \dots, F_K\}$:** In the DINO/Fusion ViT variant, fused features for each view after the Fusion ViT [S1, unofficial].

### Camera Condition
The camera condition $\mathbf{C}_i$ encodes ray geometry [S1, unofficial][S2]. Two formulations are cited:
1.  **Reference-Point Plücker Coordinate (RPPC):** Used in X-former (X-LRM). It is computed as:
    $$ \mathbf{C}_i = (\mathbf{o}_i - (\mathbf{o}_i \cdot \mathbf{d}_i)\mathbf{d}_i, \mathbf{d}_i) $$
    where $\mathbf{o}_i$ and $\mathbf{d}_i$ are the origins and directions of pixel-aligned rays at the $i$-th view [S2]. This formulation encodes more ray position and relative depth information than standard Plücker coordinates [S2].
2.  **Plücker Ray Embedding:** Used in the DINO/Fusion ViT variant. It is derived from the cross product between the camera location and ray direction, offering a parameterization independent of scale, camera position, and focal length [S1, unofficial].

### Algorithm Steps

#### Variant 1: X-former (X-LRM)
1.  **Concatenate Inputs:** For each view $i$, form $\mathbf{X}_i = [\mathbf{I}_i, \mathbf{C}_i] \in \mathbb{R}^{H \times W \times 7}$ [S2].
2.  **Patchify:** Partition each input view $\mathbf{X}_i$ into non-overlapping patches [S2].
3.  **Tokenize:** Project each patch into a latent space of dimension $d_E$ via an MLP layer [S2].
4.  **Fuse Tokens:** Concatenate patchified tokens from all $K$ views to derive initial patch-wise tokens $\mathbf{H} \in \mathbb{R}^{n \times d_E}$ [S2].
5.  **Encode:** Process $\mathbf{H}$ through a Transformer-based image encoder with $N_e$ self-attention blocks to produce $\mathbf{F} \in \mathbb{R}^{n \times d_E}$ [S2].

#### Variant 2: DINO/Fusion ViT
1.  **Encode Projections:** Encode each X-ray projection $\mathbf{I}_i$ independently using a feature extractor $\mathcal{F}_{enc}$ (specifically DINO) to produce patch features $\mathbf{H}_i$:
    $$ \mathbf{H}_i = \mathcal{F}_{enc}(\mathbf{I}_i), \quad i = 1, \dots, K $$
    yielding a sequence of image patch features $\mathbf{H}_i = \{h_{i,j}\}_{j=1}^{HW/P^2}$ [S1, unofficial].
2.  **Modulate with Camera Geometry:** Inject camera geometry into encoded features using ModLN with Plücker ray embeddings $\mathbf{R}_i$:
    $$ \tilde{\mathbf{H}}_i = \text{ModLN}(\mathbf{H}_i, \mathbf{R}_i), \quad i = 1, \dots, K $$
    [S1, unofficial].
3.  **Concatenate and Fuse:** Concatenate modulated features $\{\tilde{\mathbf{H}}_i\}_{i=1}^K$ and process through a 16-layer Fusion ViT (similar to ViT-B) using all-to-all self-attention $\mathcal{F}_{fuse}$:
    $$ \{F_1, F_2, \dots, F_K\} = \mathcal{F}_{fuse}(\tilde{H}_1, \tilde{H}_2, \dots, \tilde{H}_K) $$
    where $F_i$ is the fused token of the $i$-th view [S1, unofficial].

### Self-Attention Block Details
The image encoder in X-former consists of $N_e$ self-attention blocks [S2]. For the $j$-th block:
1.  **Split Heads:** Split input $\mathbf{H}_{in}^j$ into $k_E$ heads:
    $$ \mathbf{H}_{in}^j = [\mathbf{H}_1^j, \mathbf{H}_2^j, \dots, \mathbf{H}_{k_E}^j] $$
    [S2].
2.  **Project to Q, K, V:** For the $i$-th head, project input $\mathbf{H}_i^j$ into $\mathbf{Q}_i^j, \mathbf{K}_i^j, \mathbf{V}_i^j \in \mathbb{R}^{n \times d_{k_E}}$:
    $$ \mathbf{Q}_i^j = \mathbf{H}_i^j \mathbf{W}_{\mathbf{Q}_i^j}, \quad \mathbf{K}_i^j = \mathbf{H}_i^j \mathbf{W}_{\mathbf{K}_i^j}, \quad \mathbf{V}_i^j = \mathbf{H}_i^j \mathbf{W}_{\mathbf{V}_i^j} $$
    where $\mathbf{W}_{\mathbf{Q}_i^j}, \mathbf{W}_{\mathbf{K}_i^j}, \mathbf{W}_{\mathbf{V}_i^j} \in \mathbb{R}^{d_E \times d_{k_E}}$ are learnable parameters and $d_{k_E} = d_E/k_E$ [S2].
3.  **Compute Attention:** Output of $i$-th head of $j$-th layer:
    $$ \mathbf{A}_i^j = \text{softmax} \left( \frac{\mathbf{Q}_i^j(\mathbf{K}_i^j)^\top}{\sqrt{d_{k_E}}} \right) \mathbf{V}_i^j + \mathbf{H}_i^j $$
    [S2].
4.  **Concatenate Heads:** Concatenate $k_E$ heads and pass through a fully connected layer:
    $$ \mathbf{H}_{mid}^j = [\mathbf{A}_1^j, \mathbf{A}_2^j, \dots, \mathbf{A}_{k_E}^j] \mathbf{W}_s^j $$
    where $\mathbf{W}_s^j \in \mathbb{R}^{d_E \times d_E}$ is learnable [S2].
5.  **MLP Layer:** Forward $\mathbf{H}_{mid}^j$ to an MLP layer with residual connection:
    $$ \mathbf{H}_{out}^j = \sigma(\mathbf{H}_{mid}^j \mathbf{W}_1 + \mathbf{b}_1) \mathbf{W}_2 + \mathbf{b}_2 + \mathbf{H}_{mid}^j $$
    where $\sigma$ is the activation function, and $\mathbf{W}_1, \mathbf{W}_2, \mathbf{b}_1, \mathbf{b}_2$ are learnable parameters [S2].
6.  **Final Output:** The output of the last layer is $\mathbf{F} = \mathbf{H}_{out}^{N_e} \in \mathbb{R}^{n \times d_E}$ [S2].

### Parameters
*   **Fusion ViT Depth:** 16 layers (DINO/Fusion ViT variant) [S1, unofficial].
*   **Encoder Backbone:** DINO transformer (DINO/Fusion ViT variant) [S1, unofficial].
*   **$N_e$:** Number of self-attention blocks in the image encoder (X-former) [S2].
*   **$d_E$:** Hidden dimension of the image encoder (X-former) [S2].
*   **$k_E$:** Number of heads in the multi-head self-attention layer (X-former) [S2].
*   **Camera Embedding:** Plücker ray embedding $\mathbf{R}_i$ (DINO/Fusion ViT variant) or RPPC $\mathbf{C}_i$ (X-former) [S1, unofficial][S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def softmax(x, dim=-1):
    """Numerically stable softmax along a specific dimension."""
    max_val = math.max(x, dim=dim, keepdim=True)
    e_x = math.exp(x - max_val)
    return e_x / math.sum(e_x, dim=dim, keepdim=True)

def split_heads(tensor, num_heads):
    """Splits the last dimension of a tensor into num_heads heads."""
    head_dim = tensor.shape[-1] // num_heads
    heads = []
    for h in range(num_heads):
        start = h * head_dim
        end = start + head_dim
        heads.append(tensor[:, start:end])
    return heads

def concat_heads(heads):
    """Concatenates a list of tensors along the last dimension."""
    return math.cat(heads, dim=-1)

def xformer_encoder(projections, camera_origins, camera_directions, patch_size, d_E, k_E, N_e, W_tokenizer, W_Q, W_K, W_V, W_s, W1, W2, b1, b2):
    """
    X-former (X-LRM) image encoder forward pass.
    projections: List of K tensors, each shape (H, W, 1)
    camera_origins: List of K tensors, each shape (H, W, 3)
    camera_directions: List of K tensors, each shape (H, W, 3)
    patch_size: Integer P for non-overlapping patch division
    d_E: Hidden dimension
    k_E: Number of attention heads
    N_e: Number of self-attention blocks
    W_tokenizer: Weight matrix for MLP tokenizer
    W_Q, W_K, W_V: Lists of weight matrices for Q, K, V projections per block/head
    W_s: List of weight matrices for head concatenation per block
    W1, W2, b1, b2: Weight matrices and biases for MLP per block
    """
    K = len(projections)
    H, W = projections[0].shape[0], projections[0].shape[1]
    P = patch_size
    n = K * (H // P) * (W // P)
    d_k = d_E // k_E

    # Step 1: Compute camera conditions (RPPC) and concatenate with projections
    inputs = []
    for i in range(K):
        o_i = camera_origins[i]  # (H, W, 3)
        d_i = camera_directions[i]  # (H, W, 3)
        dot_prod = math.sum(o_i * d_i, dim=-1, keepdim=True)  # (H, W, 1)
        proj_o = dot_prod * d_i  # (H, W, 3)
        r_ppc = o_i - proj_o  # (H, W, 3)
        c_i = math.cat([r_ppc, d_i], dim=-1)  # (H, W, 6)
        x_i = math.cat([projections[i], c_i], dim=-1)  # (H, W, 7)
        inputs.append(x_i)

    x_concat = math.cat(inputs, dim=0)  # (K*H, W, 7)

    # Step 2: Patchify and Tokenize via MLP
    # Reshape to patches: (K, H/P, P, W/P, P, 7) -> permute -> (N, P*P*7)
    patches = x_concat.reshape(K, H//P, P, W//P, P, 7).permute(0, 1, 3, 2, 4, 5).reshape(n, P*P*7)
    # MLP projection to d_E
    tokens = math.matmul(patches, W_tokenizer)  # (N, d_E)

    # Step 3: Transformer Encoder
    F = tokens
    for j in range(N_e):
        heads = split_heads(F, k_E)
        attn_outputs = []
        for i in range(k_E):
            H_i = heads[i]  # (N, d_k)
            # Project to Q, K, V
            Q = math.matmul(H_i, W_Q[j][i])
            K_mat = math.matmul(H_i, W_K[j][i])
            V = math.matmul(H_i, W_V[j][i])

            # Attention with residual
            attn_weights = softmax(math.matmul(Q, math.transpose(K_mat)) / math.sqrt(d_k))
            attn_out = math.matmul(attn_weights, V) + H_i
            attn_outputs.append(attn_out)

        # Concatenate heads and project
        H_mid = concat_heads(attn_outputs)
        H_mid = math.matmul(H_mid, W_s[j])

        # MLP with residual
        h_mlp = math.relu(math.matmul(H_mid, W1[j]) + b1[j])
        h_mlp = math.matmul(h_mlp, W2[j]) + b2[j]
        F = h_mlp + H_mid

    return F
```

## Operating characteristics
*   **Time Complexity:** The dominant computation occurs in the Fusion ViT (DINO variant) or Image Encoder (X-former), scaling quadratically with the number of tokens $n$ (proportional to $K \times H \times W / P^2$) due to self-attention [S1, unofficial][S2].
*   **Memory Complexity:** Requires storing tokens for all views simultaneously during the fusion/encoding stage [S1, unofficial][S2]. The Fusion ViT variant uses a 16-layer ViT-B architecture, implying significant memory usage for intermediate activations [S1, unofficial].
*   **Strengths:** Handles variable numbers of input views; leverages global context via self-attention; uses robust camera parameterizations (RPPC/Plücker) [S1, unofficial][S2].
*   **Limitations:** Large model size (ViT-B scale); requires significant computational resources for training and inference compared to lightweight CNNs; performance may degrade if the number of views is too small for the model's capacity to resolve ambiguities [S1, unofficial][S2].

## Background
The X-ray Reconstruction Transformer was introduced to address the limitations of existing feedforward CNN-based CT reconstruction methods, which face scaling limitations and struggle with varying numbers of projections [S1, unofficial][S2]. The DINO/Fusion ViT configuration was proposed in a preprint, leveraging DINO and a 16-layer Fusion ViT [S1, unofficial]. The X-former (X-LRM) configuration was presented in a paper focusing on variable-view processing with an MLP tokenizer and Transformer encoder [S2]. Both aim to enable large-scale training and flexible reconstruction for sparse-view tomography [S1, unofficial][S2].

## Sources
[S1] X-GRM: Large Gaussian Reconstruction Model for Sparse-view X-rays to Computed Tomography, https://doi.org/10.48550/arXiv.2505.15235, fetched 2026-10-27 (unofficial)
[S2] X-LRM: X-Ray Large Reconstruction Model for Extremely Sparse-View Computed Tomography Recovery in One Second, https://doi.org/10.1109/3DV69130.2026.00024, fetched 2026-10-28

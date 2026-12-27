# Fast Feedforward 3D Gaussian Splatting Compression

Also called: FCGS

## Overview
Fast Feedforward 3D Gaussian Splatting Compression (FCGS) is an autoencoder-based compression method for 3D Gaussian Splatting (3DGS) that addresses the fidelity drop caused by the non-invertibility of neural network transforms on geometry attributes [S1, unofficial]. Unlike methods that modify Gaussian locations via anchor quantization, FCGS creates context grids in a feed-forward manner without altering the original Gaussian positions, eliminating the need for finetuning [S1, unofficial]. It employs a Multi-Path Entropy Module (MEM) to bypass geometry attributes through the MLPs while adaptively masking color attributes, combined with autoregressive context models for inter- and intra-Gaussian dependencies [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians defined by geometry attributes $f_{geo} \in \mathbb{R}^8$ and color attributes $f_{col} \in \mathbb{R}^{48}$, concatenated as $f_{gau} \in \mathbb{R}^{56}$ [S1, unofficial].
*   **Output:** A compressed bitstream representing the quantized latent space $\hat{y}$ and hyperprior $\hat{z}$, which can be decoded to reconstruct Gaussian attributes $\hat{x}$ for rendering [S1, unofficial].

**Data Structures and Layout:**
*   **Gaussian Attributes:**
    *   $f_{geo}$: Opacity $\alpha$, diagonal scaling $S$, quaternion rotation $R$ (8 values) [S1, unofficial].
    *   $f_{col}$: 3-degree Spherical Harmonics (SH) coefficients (48 values) [S1, unofficial].
    *   $f_{gau}$: Concatenation of $f_{geo}$ and $f_{col}$ (56 values) [S1, unofficial].
*   **Transform Networks:**
    *   Analysis ($g_a$) and Synthesis ($g_s$) transforms: Multi-Layer Perceptrons (MLPs) with 4 layers each [S1, unofficial].
    *   Hyperprior Analysis ($h_a$) and Synthesis ($h_s$): MLPs with 3 layers each [S1, unofficial].
*   **Context Models:**
    *   Inter-Gaussian Context: Uses 3D and 2D grids at multiple resolutions to store features from previously decoded Gaussians [S1, unofficial].
    *   Intra-Gaussian Context: Splits latent chunks to model internal redundancies [S1, unofficial].

**Parameters:**
*   $N_s$: Number of batches for inter-Gaussian context decoding. Typical value: 2 [S1, unofficial].
*   $N_c$: Number of chunks for intra-Gaussian context. $N_c=4$ for path $m=1$ (color via MLP, split along channel); $N_c=3$ for path $m=0$ (color bypass, split along RGB) [S1, unofficial].
*   $q$: Quantization step size. $q=1$ if $m_i=1$ (latent space); $q$ is a trainable decimal parameter if $m_i=0$ (bypass) [S1, unofficial].
*   $\epsilon_m$: Hyperparameter threshold for binarizing the mask $m$ [S1, unofficial].
*   $\lambda_m$: Explicitly NOT used in FCGS to avoid complicating Rate-Distortion (RD) trade-off [S1, unofficial].

**Method Steps:**

1.  **Multi-Path Entropy Module (MEM) Initialization:**
    For each Gaussian $i$, determine the mask $m_i$ to decide whether to pass attributes through the MLPs or bypass them [S1, unofficial].
    *   Calculate mask:
        $$ m_i = \text{Sig}(\text{MLP}_m(f_{\text{gau},i})) > \epsilon_m $$
        where $\text{Sig}$ is the Sigmoid function and gradients are backpropagated using the Straight-Through Estimator (STE) [S1, unofficial].
    *   Generate latent $\hat{x}_i$:
        $$ \hat{x}_i = g_s(Q(g_a(x_i))) \times m_i + Q(x_i) \times (1 - m_i) $$
        where $x_i$ is the input attribute ($f_{geo}$ or $f_{col}$), $Q$ is quantization with step $q$, and $g_a, g_s$ are the analysis and synthesis transforms [S1, unofficial].
    *   **Note:** For geometry attributes ($f_{geo}$), $m_i$ is effectively 0 (bypass), ensuring $y_i = x_i$ to preserve exact geometry and avoid MLP non-invertibility misalignment [S1, unofficial]. For color attributes ($f_{col}$), $m_i$ is learned adaptively [S1, unofficial].

2.  **Hyperprior Generation:**
    Generate the hyperprior $\hat{z}_i$ using the hyperprior analysis transform $h_a$ [S1, unofficial]. The exact mathematical operation for computing $\hat{z}_i$ is not given in the sources.

3.  **Inter-Gaussian Context Decoding (Batched):**
    Split all Gaussians' latent representations $\hat{y}$ into $N_s$ batches [S1, unofficial]. Decode batches sequentially [S1, unofficial].
    *   For the current batch, use previously decoded $\hat{y}$ to create feature grids [S1, unofficial].
    *   For a target Gaussian $i$ at location $\mu_{gi}$, identify the set of voxels $V_{\mu_i}^g$ forming its minimum bounding box [S1, unofficial].
    *   Interpolate features from the grids to get $f_{i\mu}$:
        $$ f_{i\mu} = \sum_{k: v_k \in V_{\mu_i}^g} w_k f_{kv} $$
        where $w_k$ are interpolation weights [S1, unofficial].
    *   Compute inter-Gaussian context parameters using an MLP $\text{MLP}_s$:
        $$ \mu_{si}, \sigma_{is}, \pi_{is} = \text{MLP}_s(\oplus [f_{i\mu}, \text{emb}(\mu_{gi})]) $$
        where $\text{emb}$ is a sincos positional embedding and $\oplus$ is channel-wise concatenation [S1, unofficial].

4.  **Intra-Gaussian Context Decoding:**
    Split each $\hat{y}_i$ into $N_c$ chunks [S1, unofficial]. Decode chunks sequentially within the Gaussian [S1, unofficial].
    *   For chunk $n_c$, compute parameters from previously decoded chunks $\hat{y}_{i,[0, n_c-1]}$ using MLP $\text{MLP}_c$:
        $$ \mu_{i,n_c}, \sigma_{i,n_c}, \pi_{i,n_c} = \text{MLP}_c(\hat{y}_{i,[0, n_c-1]}) $$
    *   Aggregate intra-Gaussian context parameters:
        $$ \mu_{ci}, \sigma_{ic}, \pi_{ic} = \oplus_{n_c=1}^{N_c} \{\mu_{i,n_c}, \sigma_{i,n_c}, \pi_{i,n_c}\} $$
    *   For $m=1$, split along channel dimension ($N_c=4$) [S1, unofficial]. For $m=0$, split along RGB axis ($N_c=3$) [S1, unofficial].

5.  **Probability Estimation and Decoding:**
    Combine inter-Gaussian ($\mu_{si}, \sigma_{is}, \pi_{is}$), intra-Gaussian ($\mu_{ci}, \sigma_{ic}, \pi_{ic}$), and hyperprior ($\mu_{hi}, \sigma_{ih}, \pi_{ih}$) parameters using a Gaussian Mixture Model (GMM) to estimate the probability distribution of $\hat{y}_i$ [S1, unofficial].
    *   Perform Arithmetic Decoding (AD) to recover $\hat{y}_i$ [S1, unofficial].

6.  **Reconstruction:**
    Apply the synthesis transform $g_s$ to $\hat{y}_i$ to obtain the decoded attribute $\hat{x}_i$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fcgs_compress_decode(x_geo, x_col, mu_geo, num_s=2, num_c=4, epsilon_m=0.5, q_bypass=0.1):
    # 1. MEM: Mask calculation and latent generation
    f_gau = x_geo + x_col  # Concatenation along channel dimension
    mask_logits = mlp_m(f_gau)
    m = 1.0 if sigmoid(mask_logits) > epsilon_m else 0.0  # STE applied during training
    q = 1.0 if m == 1 else q_bypass

    # Geometry attributes bypass MLPs (y = x) to prevent non-invertibility misalignment
    y_geo = quantize(x_geo, 1.0)

    # Color attributes use adaptive masking
    y_col_mlp = g_a(x_col)
    y_col_bypass = x_col
    y_col = quantize(y_col_mlp * m + y_col_bypass * (1 - m), q)

    # 2. Hyperprior
    # The exact mathematical operation for computing z from y is not given in the sources.
    z = h_a(y_geo)

    # 3. Inter-Gaussian Context (Batched)
    y_decoded = [0.0] * len(mu_geo)
    batch_size = len(mu_geo) // num_s
    for i in range(num_s):
        start = i * batch_size
        end = (i + 1) * batch_size
        # Use previously decoded y to create grids
        grids = build_grids(y_decoded[:start])
        for j in range(start, end):
            mu_gi = mu_geo[j]
            # V_{mu_i}^g: set of voxels forming minimum bounding box
            voxels = get_voxels_in_bbox(mu_gi)
            # f_{i\mu} = sum_{k: v_k in V} w_k f_{kv}
            f_i_mu = sum(calc_interpolation_weight(mu_gi, v) * grids[v] for v in voxels)
            emb_mu = sincos_embedding(mu_gi)
            # \mu_{si}, \sigma_{is}, \pi_{is} = MLP_s(\oplus [f_{i\mu}, emb(\mu_{gi})])
            params_s = mlp_s(concat_channels([f_i_mu, emb_mu]))
            # Decode y_decoded[j] using params_s and z[j] via GMM and Arithmetic Decoding
            y_decoded[j] = arithmetic_decode(params_s, z[j])

    # 4. Intra-Gaussian Context
    y_final = [0.0] * len(mu_geo)
    for i in range(len(mu_geo)):
        y_i = y_decoded[i]
        chunks = split_into_chunks(y_i, num_c)
        for nc in range(num_c):
            prev_chunks = chunks[:nc]
            # \mu_{i,n_c}, \sigma_{i,n_c}, \pi_{i,n_c} = MLP_c(\hat{y}_{i,[0,n_c-1]})
            params_c = mlp_c(prev_chunks)
            # Aggregate intra params
            mu_ci, sigma_ic, pi_ic = aggregate_intra(params_c)
            # Decode chunk nc using params_c and aggregated params
            chunks[nc] = arithmetic_decode(params_c, mu_ci)
        y_final[i] = merge_chunks(chunks)

    # 6. Reconstruction
    x_hat = g_s(y_final)
    return x_hat, z

# Standard compression primitives and helper functions
def quantize(x, q): return math.floor(x / q) * q
def sigmoid(x): return 1.0 / (1.0 + math.exp(-x))
def sincos_embedding(pos): return pos  # Standard positional encoding
def concat_channels(tensors): return sum(tensors)  # Channel-wise concatenation
def build_grids(decoded_y): return {}  # Implementation details not specified in sources
def get_voxels_in_bbox(mu): return []  # Implementation details not specified in sources
def calc_interpolation_weight(mu, v_k): return 1.0  # Implementation details not specified in sources
def arithmetic_decode(params, z): return 0.0  # Implementation details not specified in sources
def split_into_chunks(y, num_c): return [y]  # Implementation details not specified in sources
def aggregate_intra(params_c): return 0.0, 0.0, 0.0  # Implementation details not specified in sources
def merge_chunks(chunks): return chunks[0]  # Implementation details not specified in sources
```

## Operating characteristics
*   **Time Complexity:** The method is feed-forward, allowing for fast inference compared to iterative optimization-based 3DGS [S1, unofficial]. The context models require sequential decoding of batches and chunks, adding some overhead but remaining efficient [S1, unofficial].
*   **Memory Complexity:** Requires storing 3D and 2D grids for inter-Gaussian context [S1, unofficial]. The grids are designed with multiple resolutions to capture varying levels of detail [S1, unofficial].
*   **Performance:** FCGS achieves high fidelity by preserving geometry attributes exactly (bypassing MLPs) and adaptively compressing color attributes [S1, unofficial]. It avoids the fidelity drop associated with MLP non-invertibility [S1, unofficial].
*   **Strengths:** No finetuning required; feed-forward nature; handles geometry sensitivity effectively [S1, unofficial].
*   **Limitations:** Relies on the accuracy of the context models and grid interpolation; performance may degrade if the scene structure is highly irregular or sparse [S1, unofficial].

## Background
3D Gaussian Splatting (3DGS) uses a large number of attributed Gaussians to represent 3D scenes, requiring significant storage for geometry and color attributes [S1, unofficial]. Standard autoencoder-based compression suffers from fidelity drops due to the non-invertibility of MLPs, particularly for geometry attributes which are sensitive to deviations [S1, unofficial]. FCGS was introduced to address these issues by combining a Multi-Path Entropy Module with autoregressive context models, building on the principles of feed-forward and generalizable prediction [S1, unofficial]. It differs from prior work like Wang et al. (2024b) by avoiding anchor location quantization, thus maintaining the original Gaussian positions [S1, unofficial].

## Sources

[S1] Fast Feedforward 3D Gaussian Splatting Compression, https://doi.org/10.48550/arxiv.2410.08017, fetched 2026-10-26 (unofficial)

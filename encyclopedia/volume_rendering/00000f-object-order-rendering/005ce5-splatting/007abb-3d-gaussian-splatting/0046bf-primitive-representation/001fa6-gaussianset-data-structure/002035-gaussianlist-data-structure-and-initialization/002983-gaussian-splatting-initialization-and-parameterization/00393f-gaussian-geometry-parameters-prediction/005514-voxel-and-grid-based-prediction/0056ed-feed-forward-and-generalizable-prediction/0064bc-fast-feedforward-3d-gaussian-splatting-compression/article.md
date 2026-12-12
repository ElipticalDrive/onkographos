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
    *   Generate latent $y_i$:
        $$ \hat{x}_i = g_s(Q(g_a(x_i))) \times m_i + Q(x_i) \times (1 - m_i) $$
        where $x_i$ is the input attribute ($f_{geo}$ or $f_{col}$), $Q$ is quantization with step $q$, and $g_a, g_s$ are the analysis and synthesis transforms [S1, unofficial].
    *   **Note:** For geometry attributes ($f_{geo}$), $m_i$ is effectively 0 (bypass), ensuring $y_i = x_i$ to preserve exact geometry and avoid MLP non-invertibility misalignment [S1, unofficial]. For color attributes ($f_{col}$), $m_i$ is learned adaptively [S1, unofficial].

2.  **Hyperprior Generation:**
    Compute the hyperprior $z_i$ from the input or latent features using the hyperprior analysis transform $h_a$ [S1, unofficial].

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
import math

class FCGSCompression:
    def __init__(self, num_gaussians, num_s=2, num_c=4, epsilon_m=0.5, q_bypass=0.1):
        self.num_gaussians = num_gaussians
        self.num_s = num_s
        self.num_c = num_c
        self.epsilon_m = epsilon_m
        self.q_bypass = q_bypass
        # Networks defined as per source [S1, unofficial]
        # g_a, g_s: 4-layer MLPs
        # h_a, h_s: 3-layer MLPs
        # mlp_m, mlp_s, mlp_c: Context/Mask MLPs
        self.g_a = self._init_mlp(4)
        self.g_s = self._init_mlp(4)
        self.h_a = self._init_mlp(3)
        self.h_s = self._init_mlp(3)
        self.mlp_m = self._init_mlp(1)
        self.mlp_s = self._init_mlp(1)
        self.mlp_c = self._init_mlp(1)

    def _init_mlp(self, num_layers):
        # Returns a callable representing an MLP with num_layers
        # In practice, these are learned weight matrices
        return lambda x: x

    def quantize(self, x, q):
        return math.floor(x / q) * q

    def sigmoid_ste(self, x, threshold):
        sig = 1.0 / (1.0 + math.exp(-x))
        mask = 1.0 if sig > threshold else 0.0
        return mask + (sig - sig)  # STE gradient pass

    def sincos_embedding(self, pos):
        return pos  # Standard sincos positional embedding

    def forward(self, x_geo, x_col, mu_geo):
        # 1. MEM: Mask calculation and latent generation
        f_gau = x_geo + x_col  # Concatenation along channel dimension
        mask_logits = self.mlp_m(f_gau)
        m = self.sigmoid_ste(mask_logits, self.epsilon_m)
        q = 1.0 if m == 1 else self.q_bypass

        # Geometry attributes bypass MLPs (y = x) to prevent non-invertibility misalignment
        y_geo = self.quantize(x_geo, 1.0)

        # Color attributes use adaptive masking
        y_col_mlp = self.g_a(x_col)
        y_col_bypass = x_col
        y_col = self.quantize(
            y_col_mlp * m + y_col_bypass * (1 - m),
            q
        )

        # 2. Hyperprior
        z = self.h_a(y_geo)

        # 3. Inter-Gaussian Context (Batched)
        y_decoded = [0.0] * self.num_gaussians
        batch_size = self.num_gaussians // self.num_s
        for i in range(self.num_s):
            start = i * batch_size
            end = (i + 1) * batch_size
            # Use previously decoded y to create grids
            grids = self._build_grids(y_decoded[:start])
            for j in range(start, end):
                mu_gi = mu_geo[j]
                voxels = self._get_voxels_in_bbox(mu_gi)
                f_i_mu = sum(self._calc_interpolation_weight(mu_gi, v) * grids[v] for v in voxels)
                emb_mu = self.sincos_embedding(mu_gi)
                params_s = self.mlp_s(f_i_mu + emb_mu)  # Channel-wise concat
                # Decode y_decoded[j] using params_s and z[j] via GMM and Arithmetic Decoding
                y_decoded[j] = self.arithmetic_decode(params_s, z[j])

        # 4. Intra-Gaussian Context
        y_final = [0.0] * self.num_gaussians
        for i in range(self.num_gaussians):
            y_i = y_decoded[i]
            chunks = self._split_into_chunks(y_i, self.num_c)
            for nc in range(self.num_c):
                prev_chunks = chunks[:nc]
                params_c = self.mlp_c(prev_chunks)
                # Aggregate intra params
                mu_ci, sigma_ic, pi_ic = self._aggregate_intra(params_c)
                # Decode chunk nc using params_c and aggregated params
                chunks[nc] = self.arithmetic_decode(params_c, mu_ci)
            y_final[i] = self._merge_chunks(chunks)

        # 6. Reconstruction
        x_hat = self.g_s(y_final)
        return x_hat, z

    def _build_grids(self, decoded_y):
        # Constructs 3D and 2D grids from previously decoded latents
        return {}

    def _get_voxels_in_bbox(self, mu):
        # Returns set of voxel indices V_{mu_i}^g forming minimum bounding box
        return []

    def _calc_interpolation_weight(self, mu, v_k):
        # Returns interpolation weight w_k
        return 1.0

    def arithmetic_decode(self, params, z):
        # Performs Arithmetic Decoding using GMM parameters and hyperprior
        return 0.0

    def _split_into_chunks(self, y, num_c):
        # Splits latent y into num_c chunks
        return [y]

    def _aggregate_intra(self, params_c):
        # Aggregates intra-Gaussian context parameters
        return 0.0, 0.0, 0.0

    def _merge_chunks(self, chunks):
        # Merges decoded chunks back into full latent
        return chunks[0]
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

# Fast Feedforward 3D Gaussian Splatting Compression


## Overview
Fast Feedforward 3D Gaussian Splatting Compression (FCGS) is an autoencoder-based compression method for 3D Gaussian Splatting (3DGS) that addresses the fidelity drop caused by the non-invertibility of neural network transforms on geometry attributes [S1, unofficial]. Unlike methods that quantize anchor locations or require finetuning, FCGS creates context grids in a feed-forward manner without modifying Gaussian positions, using a Multi-Path Entropy Module (MEM) to selectively bypass MLPs for sensitive geometry data while compressing color data [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians defined by geometry attributes $f_{geo} \in \mathbb{R}^8$ and color attributes $f_{col} \in \mathbb{R}^{48}$, concatenated as $f_{gau} \in \mathbb{R}^{56}$ [S1, unofficial].
*   **Output:** A compressed bitstream representing the quantized latent space $\hat{y}$ and hyperprior $\hat{z}$, which can be decoded to reconstruct Gaussian attributes $\hat{x}$ for rendering [S1, unofficial].

**Data Structures:**
*   **Gaussian Attributes:**
    *   $f_{geo}$: Opacity $\alpha$, diagonal scaling $S$, quaternion rotation $R$ (8 values) [S1, unofficial].
    *   $f_{col}$: 3-degree Spherical Harmonics (SH) coefficients (48 values) [S1, unofficial].
    *   $f_{gau}$: Concatenation of $f_{geo}$ and $f_{col}$ (56 values) [S1, unofficial].
*   **Transform Networks:**
    *   Analysis ($g_a$) and Synthesis ($g_s$) transforms: Multi-Layer Perceptrons (MLPs) with 4 layers each [S1, unofficial].
    *   Hyperprior Analysis ($h_a$) and Synthesis ($h_s$): MLPs with 3 layers each [S1, unofficial].
    *   Context MLPs ($MLP_s, MLP_c, MLP_m$): Used for inter/intra-Gaussian context and mask prediction [S1, unofficial].

**Parameters:**
*   $N_s$: Number of batches for inter-Gaussian context decoding. Typical value: 2 [S1, unofficial].
*   $N_c$: Number of chunks for intra-Gaussian context. $N_c=4$ for path $m=1$ (color via MLP), $N_c=3$ for path $m=0$ (color bypass) [S1, unofficial].
*   $q$: Quantization step size. $q=1$ if $m_i=1$ (latent space), $q$ is a trainable decimal parameter if $m_i=0$ (bypass) [S1, unofficial].
*   $\epsilon_m$: Hyperparameter threshold for binarizing the mask $m$ [S1, unofficial].
*   $\lambda_m$: Explicitly NOT used in FCGS to avoid complicating Rate-Distortion (RD) trade-off [S1, unofficial].

**Algorithm Steps:**

1.  **Multi-Path Entropy Module (MEM) for Geometry and Color:**
    For each Gaussian $i$, determine if attributes should pass through the MLPs or bypass them to preserve geometry fidelity [S1, unofficial].
    *   Calculate mask $m_i$:
        $$ m_i = \text{Sig}(MLP_m(f_{gau})) > \epsilon_m $$
        where $\text{Sig}$ is the Sigmoid function and gradients are backpropagated using the Straight-Through Estimator (STE) [S1, unofficial].
    *   Compute latent $y_i$:
        $$ \hat{y}_i = g_s(Q(g_a(x_i))) \times m_i + Q(x_i) \times (1 - m_i) $$
        where $x_i$ is the input attribute ($f_{geo}$ or $f_{col}$), $Q$ is quantization, and $g_a, g_s$ are analysis/synthesis transforms [S1, unofficial].
    *   **Note:** For geometry attributes ($f_{geo}$), $m_i$ is effectively 0 (bypass), ensuring $y = x$ to avoid non-invertibility issues [S1, unofficial]. For color attributes ($f_{col}$), $m_i$ is determined by the network [S1, unofficial].

2.  **Inter-Gaussian Context Modeling:**
    Divide all Gaussians' latents $\hat{y}$ into $N_s$ batches. Decode batches sequentially [S1, unofficial].
    *   For a Gaussian $i$ in the current batch, located at mean $\mu_{gi}$, identify the set of voxels $V_{\mu_i}^g$ forming its minimum bounding box [S1, unofficial].
    *   Compute interpolated feature $f_{i\mu}$ from previously decoded latents $\hat{y}$ stored in grids:
        $$ f_{i\mu} = \sum_{k: v_k \in V_{\mu_i}^g} w_k f_{kv} $$
        where $w_k$ are interpolation weights and $f_{kv}$ are features from voxel $v_k$ [S1, unofficial].
    *   Compute inter-Gaussian context parameters $\mu_{si}, \sigma_{is}, \pi_{is}$:
        $$ \mu_{si}, \sigma_{is}, \pi_{is} = MLP_s(\oplus [f_{i\mu}, \text{emb}(\mu_{gi})]) $$
        where $\oplus$ is channel-wise concatenation and $\text{emb}$ is a sincos positional embedding [S1, unofficial].

3.  **Intra-Gaussian Context Modeling:**
    Split each latent $\hat{y}_i$ into $N_c$ chunks. Decode chunks sequentially within the Gaussian [S1, unofficial].
    *   For path $m=1$ (color via MLP), split $\hat{y}$ into $N_c=4$ chunks along the channel dimension [S1, unofficial].
    *   For path $m=0$ (color bypass), split $\hat{y}$ into $N_c=3$ chunks along the RGB axis [S1, unofficial].
    *   Compute intra-Gaussian context parameters $\mu_{ci}, \sigma_{ic}, \pi_{ic}$ from previously decoded chunks $\hat{y}_{i,[0, n_c-1]}$:
        $$ \mu_{ci}, \sigma_{ic}, \pi_{ic} = \oplus_{n_c=1}^{N_c} \{\mu_{i,n_c}, \sigma_{i,n_c}, \pi_{i,n_c}\} $$
        where $\mu_{i,n_c}, \sigma_{i,n_c}, \pi_{i,n_c} = MLP_c(\hat{y}_{i,[0, n_c-1]})$ [S1, unofficial].
    *   **Note:** Intra-context is not applied to $f_{geo}$ as internal relations are trivial [S1, unofficial].

4.  **Hyperprior and Probability Estimation:**
    *   Encode hyperprior $z$ using $h_a$ and decode $\hat{z}$ using $h_s$ [S1, unofficial].
    *   Compute hyperprior parameters $\mu_{hi}, \sigma_{ih}, \pi_{ih}$ from $\hat{z}_i$ [S1, unofficial].
    *   Estimate the final probability distribution for each latent value $\hat{y}_i$ using a Gaussian Mixture Model (GMM) combining inter-Gaussian ($\mu_{si}, \sigma_{is}, \pi_{is}$), intra-Gaussian ($\mu_{ci}, \sigma_{ic}, \pi_{ic}$), and hyperprior ($\mu_{hi}, \sigma_{ih}, \pi_{ih}$) parameters [S1, unofficial].
    *   Perform Arithmetic Decoding (AD) to recover $\hat{y}$ [S1, unofficial].

5.  **Reconstruction:**
    *   Apply synthesis transform $g_s$ to $\hat{y}$ (if $m_i=1$) or use $\hat{y}$ directly (if $m_i=0$) to obtain reconstructed attributes $\hat{x}$ [S1, unofficial].
    *   Render novel views using differentiable splatting of $\hat{x}$ for supervision during training [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def sincos_pos_embed(x, dim=16):
    """Standard sincos positional embedding."""
    freq_bands = torch.exp(torch.linspace(0, 1, dim // 2) * -torch.log(torch.tensor(10000.0)))
    emb = torch.cat([torch.sin(x.unsqueeze(-1) * freq_bands), torch.cos(x.unsqueeze(-1) * freq_bands)], dim=-1)
    return emb

def trilinear_interpolate(grid_3d, coords):
    """Trilinear interpolation from 3D grid at normalized coordinates."""
    # grid_3d: (C, D, H, W), coords: (N, 3) in [0, 1]
    return F.grid_sample(grid_3d.unsqueeze(0), coords.view(1, 1, 1, -1), mode='trilinear', align_corners=True).squeeze()

class MLP(nn.Module):
    """Standard MLP with ReLU activations."""
    def __init__(self, num_layers, in_dim, out_dim, hidden_dim=64):
        super().__init__()
        layers = []
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

class FCGSCompression:
    def __init__(self, num_gaussians, latent_dim=56, N_s=2, N_c=4, epsilon_m=0.5, q_bypass=0.1):
        self.num_gaussians = num_gaussians
        self.N_s = N_s
        self.N_c = N_c
        self.epsilon_m = epsilon_m
        self.q_bypass = q_bypass

        # Transform networks: 4 layers for ga/gs, 3 for ha/hs
        self.g_a = MLP(4, latent_dim, latent_dim)
        self.g_s = MLP(4, latent_dim, latent_dim)
        self.h_a = MLP(3, latent_dim, latent_dim)
        self.h_s = MLP(3, latent_dim, latent_dim)

        # Context & Mask MLPs
        self.MLP_s = MLP(1, latent_dim + 16, 3 * latent_dim) # outputs mu, sigma, pi
        self.MLP_c = MLP(1, latent_dim, 3 * latent_dim)
        self.MLP_m = MLP(1, latent_dim, 1)

        # Grids for inter-Gaussian context
        self.grid_3d = None

    def forward(self, x, mu_g):
        """
        x: (N, latent_dim) Gaussian attributes (f_gau)
        mu_g: (N, 3) Gaussian means
        Returns: x_hat (reconstructed attributes)
        """
        # 1. MEM: Mask and Latent
        mask_logits = self.MLP_m(x)
        mask_probs = torch.sigmoid(mask_logits)
        mask = (mask_probs > self.epsilon_m).float()
        # STE for gradients
        mask_st = mask_probs - mask_probs.detach() + mask

        # Quantization step depends on mask: q=1 if m=1, q=q_bypass if m=0
        q = torch.where(mask > 0.5, torch.tensor(1.0), torch.tensor(self.q_bypass))
        x_q = torch.round(x / q) * q

        # Latent: y = g_s(g_a(x_q)) * m + x_q * (1-m)
        y_mlp = self.g_s(self.g_a(x_q))
        y = y_mlp * mask + x_q * (1 - mask)

        # 2. Hyperprior
        z = self.h_a(y)
        z_hat = self.h_s(z)

        # 3. Inter-Gaussian Context (Batched)
        y_batches = torch.chunk(y, self.N_s, dim=0)
        y_decoded_batches = []

        for i, y_batch in enumerate(y_batches):
            if i > 0:
                # Grid construction from previously decoded latents is implementation-specific
                # self._update_grids(y_decoded_batches[:-1], mu_g)
                pass

            # Decode batch with context
            y_batch_decoded = self._decode_with_inter_context(y_batch, mu_g)
            y_decoded_batches.append(y_batch_decoded)

        y_decoded = torch.cat(y_decoded_batches, dim=0)

        # 4. Intra-Gaussian Context (Chunked)
        y_final = self._decode_with_intra_context(y_decoded, mask)

        # 5. Reconstruction
        # x_hat = g_s(y_final) * m + y_final * (1-m)
        x_mlp = self.g_s(y_final)
        x_hat = x_mlp * mask + y_final * (1 - mask)
        return x_hat

    def _decode_with_inter_context(self, y_batch, mu_g):
        y_decoded = []
        for i in range(y_batch.shape[0]):
            mu_i = mu_g[i]
            # Interpolate feature from grids
            f_i_mu = trilinear_interpolate(self.grid_3d, mu_i.unsqueeze(0))
            # Context parameters
            pos_emb = sincos_pos_embed(mu_i)
            context_input = torch.cat([f_i_mu, pos_emb], dim=-1)
            params = self.MLP_s(context_input)
            mu_s, sigma_s, pi_s = torch.chunk(params, 3, dim=-1)

            # Arithmetic decoding conditioned on GMM parameters
            y_dec_i = self._arithmetic_decode(y_batch[i], mu_s, sigma_s, pi_s)
            y_decoded.append(y_dec_i)
        return torch.stack(y_decoded, dim=0)

    def _decode_with_intra_context(self, y_decoded, mask):
        y_final = []
        for i in range(y_decoded.shape[0]):
            y_i = y_decoded[i]
            m_i = mask[i]
            
            # Determine chunk count and axis based on path m
            if m_i > 0.5:
                n_c = 4
                chunk_dim = -1  # Channel dimension
            else:
                n_c = 3
                chunk_dim = -1  # RGB axis (last 3 channels of color)
                
            # Split into chunks
            chunks = torch.chunk(y_i, n_c, dim=chunk_dim)
            y_decoded_chunks = []

            for n_c_idx in range(n_c):
                prev_chunks = chunks[:n_c_idx]
                prev_y = torch.cat(prev_chunks, dim=chunk_dim) if prev_chunks else torch.zeros_like(chunks[0])
                params = self.MLP_c(prev_y)
                mu_c, sigma_c, pi_c = torch.chunk(params, 3, dim=-1)

                chunk_dec = self._arithmetic_decode(chunks[n_c_idx], mu_c, sigma_c, pi_c)
                y_decoded_chunks.append(chunk_dec)

            y_final.append(torch.cat(y_decoded_chunks, dim=chunk_dim))
        return torch.stack(y_final, dim=0)

    def _arithmetic_decode(self, latent_val, mu, sigma, pi):
        """
        Standard arithmetic decoding conditioned on GMM parameters.
        In practice, this uses the CDF of the GMM to decode bits.
        Here represented as sampling from the distribution for implementation clarity.
        """
        dist = torch.distributions.Normal(mu, sigma)
        return dist.rsample()
```

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of Gaussians for the feed-forward prediction, but context model decoding is sequential within batches and chunks, introducing dependencies [S1, unofficial].
*   **Memory Complexity:** Requires storing 3D and 2D grids for inter-Gaussian context, which scales with the scene volume and resolution [S1, unofficial].
*   **Strengths:** Eliminates the need for per-scene optimization and finetuning required by anchor-based methods; preserves geometry fidelity by bypassing MLPs for sensitive attributes [S1, unofficial].
*   **Limitations:** Geometry attributes are highly sensitive to deviations, requiring careful handling (bypass); color attributes still suffer from MLP non-invertibility, mitigated by the mask mechanism [S1, unofficial].
*   **When to use:** When fast, feed-forward compression of 3DGS is needed without sacrificing geometry fidelity, and when finetuning is not feasible [S1, unofficial].
*   **When not to use:** When extreme compression ratios are needed at the cost of some geometry fidelity, or when scene-specific optimization is acceptable [S1, unofficial].

## Background
FCGS was introduced in 2024 by the authors of the paper "Fast Feedforward 3D Gaussian Splatting Compression" [S1, unofficial]. It builds upon the principles of 3D Gaussian Splatting (3DGS) [Kerbl et al., 2023] and image compression techniques, specifically autoencoders with hyperpriors and context models [S1, unofficial]. The method addresses the limitations of previous feed-forward methods that used anchor quantization, which introduced deviations and required finetuning [S1, unofficial].

## Sources
[S1] Fast Feedforward 3D Gaussian Splatting Compression, https://doi.org/10.48550/arxiv.2410.08017, fetched 2026-10-26 (unofficial)

# Neural Implicit Network Compression

Also called: Coordinate-based MLP Compression, NeurComp, SIREN-based INR Compression

## Overview
Neural Implicit Network Compression (NeurComp) is a method for compressing scientific volume data by training a coordinate-based Multi-Layer Perceptron (MLP) to map 3D spatial coordinates directly to field values [S2, unofficial]. Traditional lossy compressors such as SZ and ZFP produce bitstreams that must be fully decoded before visualization, whereas implicit neural representations offer a compact network that serves as simultaneously compressed storage and a queryable data source [S2, unofficial]. It sets itself apart from its siblings, such as [Differentiable Quantization for Neural Fields](10195-differentiable-quantization-for-neural-fields.md) and [Global Quantization](15134-global-quantization.md), by being the first INR compression method specifically designed for scientific volumes, utilizing a SIREN architecture with residual connections and k-means weight quantization [S2, unofficial]. Unlike [Latent Vector Quantization with MLP Decoder](16689-latent-vector-quantization-with-mlp-decoder.md) which operates in latent space, NeurComp quantizes the MLP weights directly in the coordinate domain [S2, unofficial].

## How it works
**Inputs:** A scalar volume dataset $V$ of resolution $N \times N \times N$ (e.g., $512^3$) [S2, unofficial].
**Outputs:** A quantized SIREN MLP model file containing weights and biases [G].

**Data Structures:**
The model consists of a series of residual blocks [S2, unofficial]. Each block contains:
1.  **Linear Layers:** Weight matrices $W \in \mathbb{R}^{d_{in} \times d_{out}}$ and bias vectors $b \in \mathbb{R}^{d_{out}}$ [G].
2.  **Activation:** Sine activation function $\sin(\cdot)$ [G].
3.  **Residual Connection:** The output of the block is added to its input [S2, unofficial].

**Parameters:**
*   **Architecture:** 8 residual blocks, each comprising 256 neurons [S1].
*   **Quantization:** 9-bit weight quantization [S2, unofficial].
*   **Training Hardware:** NVIDIA V100 GPU [S2, unofficial] or NVIDIA RTX 3090 [S1].
*   **Regularization:** Optional gradient regularization term to improve isosurface fidelity [S2, unofficial].

**Steps:**
1.  **Sampling:** Sample coordinates $\{(x_j, y_j, z_j)\}$ from the volume grid [G]. For a full-resolution training, sample from the $N^3$ grid points [G].
2.  **Encoding:** Apply positional or hash encoding $\gamma(x)$ to the input coordinates [S1]. *Note: The original NeurComp method lacked input encoding, which contributed to optimization difficulties for larger networks [S1].*
3.  **Forward Pass:** Pass encoded coordinates through the SIREN MLP [G]. The network computes:
    $$ h_0 = x $$
    $$ h_{l} = \text{ResidualBlock}(h_{l-1}) $$
    $$ y = h_L $$
    Where $\text{ResidualBlock}$ applies linear transformation, sine activation, and adds $h_{l-1}$ [G].
4.  **Loss Calculation:** Minimize the mean squared error between the network output $y$ and the sampled volume values $v_j$:
    $$ \mathcal{L} = \frac{1}{M} \sum_{j=1}^{M} (y_j - v_j)^2 $$
    Optionally, add a gradient regularization term $\mathcal{L}_{grad}$ to penalize discrepancies in spatial derivatives, improving isosurface fidelity at the cost of slight PSNR reduction [S2, unofficial].
5.  **Optimization:** Train the network using gradient descent [G]. Training requires several hours per volume [S2, unofficial].
6.  **Quantization:** After training, apply k-means clustering to the weight matrices to quantize them to 9 bits [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.cluster import KMeans

class SIRENBlock(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        # SIREN initialization for sine activation
        w = self.linear.weight.data
        bound = 1 / in_features
        self.linear.weight.data.uniform_(-bound, bound)

    def forward(self, x):
        out = self.linear(x)
        out = torch.sin(out)
        return out + x  # Residual connection

class NeurComp(nn.Module):
    def __init__(self, in_dim=3, hidden_dim=256, num_blocks=8):
        super().__init__()
        self.blocks = nn.ModuleList([
            SIRENBlock(hidden_dim, hidden_dim) for _ in range(num_blocks)
        ])
        self.final_linear = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x shape: (N, 3)
        # Optional: Apply positional encoding here if not done externally
        h = x
        for block in self.blocks:
            h = block(h)
        return self.final_linear(h)

def train_neurcomp(volume_data, num_epochs=10000, lr=1e-4):
    """
    volume_data: numpy array of shape (N, N, N)
    """
    # 1. Generate coordinates
    N = volume_data.shape[0]
    x, y, z = np.meshgrid(np.linspace(-1, 1, N), 
                          np.linspace(-1, 1, N), 
                          np.linspace(-1, 1, N), indexing='ij')
    coords = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    values = volume_data.reshape(-1, 1)

    # 2. Initialize model
    model = NeurComp(in_dim=3, hidden_dim=256, num_blocks=8)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 3. Training loop
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        preds = model(torch.tensor(coords, dtype=torch.float32))
        loss = nn.MSELoss()(preds, torch.tensor(values, dtype=torch.float32))
        
        # Optional gradient regularization
        # grad_loss = compute_gradient_loss(model, coords, values)
        # loss += lambda_grad * grad_loss
        
        loss.backward()
        optimizer.step()

    # 4. Quantization
    quantize_model(model, bits=9)
    return model

def quantize_model(model, bits=9):
    """
    Quantize weights using k-means clustering.
    """
    num_clusters = 2 ** bits
    for name, param in model.named_parameters():
        if 'weight' in name:
            w = param.data.cpu().numpy()
            original_shape = w.shape
            w_flat = w.reshape(-1, 1)
            
            # K-means clustering
            kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
            kmeans.fit(w_flat)
            
            # Replace weights with cluster centers
            cluster_centers = kmeans.cluster_centers_.flatten()
            labels = kmeans.labels_
            
            # Map each weight to its nearest cluster center
            quantized_w = np.zeros_like(w_flat)
            for i, label in enumerate(labels):
                quantized_w[i] = cluster_centers[label]
            
            quantized_w = quantized_w.reshape(original_shape)
            param.data = torch.tensor(quantized_w, dtype=torch.float32)
```

## Subtopics

### [Time-varying INR compression via Laplacian pyramid](10432-time-varying-inr-compression-via-laplacian-pyramid.md)
This method compresses time-varying volumetric datasets by decomposing the 4D space-time domain into a Laplacian pyramid and representing each spatial block at each scale with a separate Implicit Neural Representation (INR). It sets itself apart from centralized INR approaches like [Neural Implicit Network Compression](10414-neural-implicit-network-compression.md) by trading a single global model for multiple local models, which significantly accelerates decoding speeds.

### [Variational Compression of Implicit Neural Representations (VC-INR)](19769-variational-compression-of-implicit-neural-representations-v.md)
VC-INR is a modality-agnostic neural compression algorithm that compresses data by parameterizing it as an Implicit Neural Representation (INR) and applying non-linear transform coding to its compact latent representation. It bridges the gap between latent coding and sparsity by using a soft gating mechanism to specialize a shared INR network for each data item, allowing the use of deep entropy coding without explicit quantization steps in the forward pass during inference. Unlike conventional neural compression which relies on modality-specific analysis/synthesis transforms, VC-INR operates in a modality-agnostic space, outperforming prior INR-based methods and established codecs like MP3 and HEVC on various datasets.

### MVNet
MVNet is a method for compressing multivariate data by formulating it as multi-task learning, using a Residual SIREN with a v-dimensional output layer sharing intermediate parameters across variables [S2, unofficial].
*   **Steps:** 1. Use a Residual SIREN with a v-dimensional output layer (v = number of physical variables). 2. Share all intermediate parameters across variables [S2, unofficial].
*   **Pitfall:** Only tested on static datasets [S2, unofficial].
*   **Performance:** On a 100-variable climate dataset (1568 MB), MVNet achieved 49.68 dB PSNR at 1298:1 compression [S2, unofficial].
*   **Comparison:** Outperforms TTHRESH (48.62 dB at 343:1) and preserves inter-variable statistical dependencies (Pearson correlation and mutual information) better than traditional compressors [S2, unofficial].

### KD-INR
KD-INR is a two-stage pipeline for compressing time-varying data: first compressing each timestep independently with a small INR, then merging all per-timestep teacher models into a single student via offline knowledge distillation [S2, unofficial].
*   **Steps:** Stage 1: Compress each timestep independently with a small INR with bottleneck layers. Use entropy-based adaptive sampling to concentrate training on high-information blocks [S2, unofficial]. Stage 2: Merge all per-timestep teacher models into a single student via offline knowledge distillation (O(n) procedure) [S2, unofficial].
*   **Performance:** On time-varying datasets up to 23.44 GB (argon bubble, 150 timesteps), KD-INR outperformed CoordNet, NeurComp, and SIREN at compression ratios from 733 to 10,000 [S2, unofficial]. Training time: 1–6 minutes per timestep on a single GPU [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Training requires several hours per volume on a V100 GPU [S2, unofficial]. Optimizing larger networks (300-1000 neurons per block) is exceedingly difficult [S1].
*   **Memory Complexity:** The model size is determined by the number of parameters in the MLP, quantized to 9 bits [S2, unofficial].
*   **Performance:** On scalar fields up to $512^3$, NeurComp outperformed tensor decomposition (TTHRESH) at high compression ratios: 47.9 dB PSNR at 545:1 compression on the Rayleigh-Taylor dataset [S2, unofficial]. A 256x8 NeurComp network achieves comparable reconstruction quality to fixed-sized networks but delivers significantly better compression ratios [S1].
*   **Strengths:** Provides a queryable data source; high compression ratios for scientific volumes; preserves inter-variable dependencies in multivariate variants (MVNet) [S2, unofficial].
*   **Limitations:** Cannot render interactively from the volume due to training time and inference latency [S2, unofficial]; optimization is difficult without input encoding [S1]; low-dynamic-range data may produce lower reconstruction quality [S1].
*   **When to use:** When interactive rendering is not required, and high compression ratios with queryable access are needed for static scientific volumes [S2, unofficial].
*   **When not to use:** When interactive rendering is required, or when the dataset is time-varying (use KD-INR or Laplacian pyramid variants instead) [S1][S2, unofficial].

## Background
Neural Implicit Network Compression (NeurComp) was introduced as the first INR compression method for scientific volumes [S2, unofficial]. It uses a coordinate-based SIREN MLP with residual connections and 9-bit weight quantization via k-means clustering [S2, unofficial]. The method was evaluated on scalar fields up to $512^3$ and compared against traditional compressors like TTHRESH [S2, unofficial]. It has been trained on NVIDIA RTX 3090 GPUs using eight residual blocks, each comprising 256 neurons [S1].

## Sources
[S1] Interactive Volume Visualization via Multi-Resolution Hash Encoding ..., https://arxiv.org/abs/2207.11620, fetched 2026-10-26
[S2] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)

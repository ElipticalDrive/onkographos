# LVAC (Learned Volumetric Attribute Compression)
Also called: LVAC framework, Learned volumetric attribute compression

## Overview
LVAC is a volumetric point cloud attribute compression framework that models attributes as samples of a vector-valued volumetric function, tiles space into hierarchical blocks, and represents each block using a coordinate-based neural network (CBN) conditioned on a latent vector [S1]. It sets itself apart from its siblings by jointly optimizing the latent vectors and CBN parameters end-to-end via backpropagation through a differentiable compression pipeline, whereas [Variational Autoencoder-based Compression](10442-variational-autoencoder-based-compression.md) typically relies on probabilistic latent spaces and [Feature Encoder and Decoder with Hyperprior](16607-feature-encoder-and-decoder-with-hyperprior.md) uses explicit hyperpriors for entropy modeling without the specific hierarchical block-based CBN conditioning [S1]. LVAC exceeds the rate-distortion performance of classic RAHT by 2–4 dB by introducing non-linear volumetric functions, whereas RAHT uses linear transforms [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A point cloud with geometry positions $\{x_i\}$ and attributes $\{y_i\}$ (e.g., color). The geometry is voxelized with 10-bit resolution [S1].
*   **Output:** A bitstream containing the quantized transform coefficients $\hat{V}$, entropy model parameters (or indices), and CBN parameters $\theta$ (if not pre-trained/shared) [S1].
*   **Reconstruction:** Given a query position $x \in \mathbb{R}^3$, the decoder outputs the reconstructed attribute $\hat{y} = f_{\hat{\theta}}(x - n; \hat{z}_n)$ [S1].

**Data Structures:**
1.  **Binary Space Partition Tree:** Represents the hierarchical partition of the 3D volume [S1].
    *   Root (Level $\ell=0$): Entire point cloud bounding box [S1].
    *   Leaves (Level $\ell=L$): Occupied blocks $B_n$ [S1].
    *   Internal Nodes: Split blocks along x, y, or z axis depending on $\ell \mod 3$ (0, 1, or 2 respectively) [S1].
    *   Depth: For 10-bit voxel resolution, the binary tree has depth 30 (equivalent to an octree of depth 10) [S1].
2.  **Transform Coefficients $V$:** Learnable coefficients associated with the tree nodes [S1].
3.  **Latent Vectors $Z = [z_n]$:** One vector $z_n \in \mathbb{R}^C$ per leaf block $B_n$ [S1].
4.  **Coordinate Based Network (CBN) Parameters $\theta$:** Weights of the neural network [S1].
5.  **Entropy Model Parameters $\phi$:** Parameters for the Continuous Batched Entropy (cbe) model, indexed by channel $c$ and tree level $\ell$ [S1].
6.  **Quantizer Step Sizes $\Delta$:** Diagonal matrix $\Delta = \text{diag}(\Delta_1, \dots, \Delta_C)$, constant across coefficients but varying by channel [S1].

**Numbered Steps:**

1.  **Tree Construction:** Partition the bounding box of the point cloud into cube blocks hierarchically using a binary tree [S1]. The root is level 0; leaves are at level $L$ [S1]. Split axis is determined by $\ell \mod 3$ [S1].
2.  **Learnable Coefficients Initialization:** Initialize learnable transform coefficients $V$ for the tree nodes [S1]. These coefficients are optimized end-to-end rather than computed via a fixed analysis transform [S1].
3.  **Orthonormalization:** Ensure coefficients $V$ are orthonormalized prior to quantization to prevent quantization error accumulation across channels [S1].
4.  **Quantization Proxy:**
    *   Normalize coefficients: $\tilde{V} = S^{-1} V$, where $S$ is a scaling factor [S1].
    *   Apply channel-specific step sizes: $U = \tilde{V} \Delta^{-1}$ [S1].
    *   Differentiable Quantization Proxy: $Q(U) = U + W$, where $W \sim \text{Uniform}(-0.5, 0.5)$ is added to simulate rounding noise for backpropagation [S1].
    *   Actual Quantization (for bitstream): $\hat{U} = \lfloor U \rceil$ (rounding to nearest integer) [S1].
5.  **De-orthonormalization:** De-orthonormalize the quantized coefficients to prepare for synthesis [S1].
6.  **Synthesis Transform:** Reconstruct the quantized latent vectors $\hat{Z}$ by transforming $\hat{U}$ through $\Delta$, $S$, and $T_s$ in sequence: $\hat{Z} = T_s S \hat{U} \Delta$, where $T_s = T_a^{-1}$ is the linear synthesis matrix [S1].
7.  **CBN Query:** For a query point $x$, identify the block $B_n(x)$ at level $L$ by traversing the binary tree [S1]. Compute the reconstructed attribute $\hat{y} = f_\theta(x - n; \hat{z}_n)$, where $n$ is the block offset [S1].
8.  **Rate Estimation:** Compute the rate proxy $R(U)$ using the entropy model CDFs:
    $$ R(U) = -\sum_{m,c} \log_2 p_{\phi_{\ell,c}}(u_{m,c}) $$
    where $p_{\phi_{\ell,c}}(u) = \text{CDF}_{\phi_{\ell,c}}(u+0.5) - \text{CDF}_{\phi_{\ell,c}}(u-0.5)$ [S1].
9.  **Distortion Calculation:** Compute distortion $D(\theta, Z)$ between original attributes $y$ and reconstructed attributes $\hat{y}$ at a target level of detail $L$ (coarser than voxel level, e.g., querying multiple voxels per block) [S1].
10. **Optimization:** Minimize the Lagrangian loss:
    $$ \mathcal{L}(\theta, Z) = D(\theta, Z) + \lambda R(\theta, Z) $$
    Jointly optimize $\tilde{V}$, $\Delta$, entropy model parameters $\phi$, and CBN parameters $\theta$ via backpropagation [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class LVAC:
    def __init__(self, num_blocks, latent_dim, hidden_units, tree_depth=30):
        """
        Initialize LVAC framework.
        :param num_blocks: Number of leaf blocks (N) in the binary tree.
        :param latent_dim: Dimension of the latent vector z_n per block (C).
        :param hidden_units: Number of hidden units in the CBN MLP.
        :param tree_depth: Depth of the binary space partition tree.
        """
        self.num_blocks = num_blocks
        self.latent_dim = latent_dim
        self.tree_depth = tree_depth
        
        # CBN: Two-layer MLP y = sigma(b3 + W3 * sigma(bH + WH * [x, z])) [S1]
        self.cbn = nn.Sequential(
            nn.Linear(3 + latent_dim, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, 3) # Output 3 channels (e.g., RGB)
        )
        
        # Learnable transform coefficients V [S1]
        self.V = nn.Parameter(torch.randn(num_blocks, latent_dim))
        
        # Quantizer step sizes per channel [S1]
        self.step_sizes = nn.Parameter(torch.ones(latent_dim))
        
        # Entropy model parameters phi (simplified) [S1]
        self.entropy_params = nn.Parameter(torch.randn(latent_dim))
        
        # Scaling factor S [S1]
        self.S = nn.Parameter(torch.ones(latent_dim))
        
        # T_s is a fixed linear operator derived from the binary tree topology (synthesis transform T_s = T_a^{-1}) [S1]
        self.T_s = torch.eye(num_blocks)

    def orthonormalize(self, V):
        # Orthonormalize coefficients prior to quantization to prevent error accumulation [S1]
        # Sources do not specify the exact linear algebra routine; standard QR decomposition is used [G].
        Q, R = torch.linalg.qr(V)
        return Q

    def de_orthonormalize(self, V):
        # De-orthonormalize after quantization [S1]
        # Sources do not specify the exact inverse routine; standard QR inverse is used [G].
        return V @ torch.linalg.inv(torch.linalg.qr(V)[1])

    def quantize_proxy(self, U):
        # Differentiable proxy: Q(U) = U + W, W ~ Uniform(-0.5, 0.5) [S1]
        W = torch.rand_like(U) - 0.5
        return U + W

    def entropy_rate(self, U):
        # Rate proxy using CDF difference [S1]
        # Neural CDF parameters phi_{l,c} are not given in sources; using a standard Gaussian CDF proxy [G].
        cdf_plus = torch.sigmoid(U + 0.5)
        cdf_minus = torch.sigmoid(U - 0.5)
        p = cdf_plus - cdf_minus
        p = torch.clamp(p, min=1e-7)
        return -torch.sum(torch.log2(p))

    def forward(self, points, attributes, lambda_param):
        # 1. Orthonormalize V [S1]
        V_ortho = self.orthonormalize(self.V)
        # 2. Normalize: V_tilde = S^{-1} V [S1]
        V_tilde = V_ortho / self.S
        # 3. Apply step sizes: U = V_tilde * Delta^{-1} [S1]
        U = V_tilde / self.step_sizes
        # 4. Differentiable quantization proxy [S1]
        U_quant = self.quantize_proxy(U)
        # 5. De-orthonormalize and scale back: V_hat = S * U_quant * Delta [S1]
        V_hat = self.S * U_quant * self.step_sizes
        # 6. Synthesis transform: Z_hat = T_s * V_hat [S1]
        Z_hat = torch.matmul(self.T_s, V_hat.t()).t()
        # 7. CBN reconstruction [S1]
        input_vec = torch.cat([points, Z_hat], dim=1)
        Y_hat = self.cbn(input_vec)
        # 8. Distortion D [S1]
        D = torch.mean((Y_hat - attributes) ** 2)
        # 9. Rate R [S1]
        R = self.entropy_rate(U)
        # 10. Loss L = D + lambda * R [S1]
        loss = D + lambda_param * R
        return loss, D, R

    def query(self, x_query, block_indices):
        # Decode quantized coefficients from bitstream [S1]
        # Sources do not specify bitstream decoding routine; assume V_hat is provided [G].
        V_hat = torch.zeros_like(self.V)
        # Synthesis transform [S1]
        Z_hat = torch.matmul(self.T_s, V_hat.t()).t()
        # Gather latents for query points [S1]
        z_n = Z_hat[block_indices]
        # CBN query [S1]
        input_vec = torch.cat([x_query, z_n], dim=1)
        return self.cbn(input_vec)

# Training loop snippet
def train_lvac(model, points, attributes, epochs=25000, lr=0.01, lambda_val=0.1):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss, D, R = model.forward(points, attributes, lambda_val)
        loss.backward()
        optimizer.step()
        if epoch % 1000 == 0:
            print(f"Epoch {epoch}: Loss={loss.item()}, D={D.item()}, R={R.item()}")
```

**Parameters:**
*   $\lambda$: Lagrange multiplier. Typical value: $\lambda > 0$, matched to target bit rate $R_0$ [S1].
*   $\theta$: CBN parameters. Typical size: 250–10 K parameters [S1].
*   $Z$: Latent vectors. Typical size: 500 K–8 M parameters [S1].
*   $\Delta$: Channel-specific step sizes [S1].
*   $\phi$: Entropy model parameters (Continuous Batched Entropy) [S1].
*   Training Steps: ~25 K steps using Adam optimizer with learning rate 0.01 [S1].

**Edge Cases and Pitfalls:**
*   **Quantization Error Accumulation:** Quantization errors in latents can map into large quantization errors in reconstructions if orthonormalization is not applied before quantization and de-orthonormalization after [S1].
*   **Non-differentiability:** Quantization and entropy coding are non-differentiable [S1]. Differentiable proxies (e.g., adding uniform noise for quantization, CDF-based rate estimation) must be used during training [S1].
*   **Geometry Dependency:** The transform $T_s$ is a fixed function of the geometry [S1]. Changes in geometry require updates to the transform matrices [S1].

## Subtopics

### LVAC Nonlinear Components
A method to jointly optimize the latent vectors $z_n$ and CBN parameters $\theta$ by back-propagating through a differentiable compression pipeline to minimize the rate-distortion Lagrangian loss $D + \lambda R$ [S1]. It differs from the linear components by using a CBN to model non-linear volumetric functions within blocks, allowing for higher fidelity reconstruction at lower bitrates compared to piecewise constant approximations [S1]. It is chosen when high-fidelity attribute reconstruction is required and the computational cost of neural network inference is acceptable [S1]. Key steps include querying points at a target level of detail $L$, applying channel-specific step sizes $\Delta$, and computing the rate proxy using the Continuous Batched Entropy (cbe) model [S1].

### LVAC Linear Components (Hierarchical Transform)
A method to compress latent vectors $z_n$ for point cloud blocks by transforming them into a hierarchical difference domain $V$ using an analysis transform $T_a$, quantizing, and reconstructing via synthesis transform $T_s$ [S1]. It sets itself apart by using a fixed, geometry-dependent binary tree structure (splitting along x, y, z axes cyclically) to define the transform, similar to RAHT but integrated into the learned framework [S1]. It is chosen for its simplicity and low computational overhead during inference, serving as a baseline or fallback for very low bitrates [S1]. The tree depth is typically 30 for 10-bit voxel resolution, resulting in an octree of depth 10 [S1].

## Operating characteristics
*   **Time Complexity:** Training is computationally intensive, taking 0.5–3.0 seconds per step on an NVIDIA P100 GPU for a full point cloud batch [S1]. Inference (querying) is fast, as it involves a single tree traversal and a small MLP evaluation per query point [S1].
*   **Memory Complexity:** The latent vectors $Z$ dominate memory usage (500 K–8 M parameters), while the CBN parameters $\theta$ are small (250–10 K) [S1]. The tree structure adds minimal overhead [S1].
*   **Measured Performance:** LVAC exceeds the rate-distortion performance of classic RAHT by 2–4 dB [S1]. It also outperforms recent non-volumetric methods [S1].
*   **Strengths:** High rate-distortion performance, ability to model non-linear attributes, scalable resolution via tree depth [S1].
*   **Limitations:** High training cost (0.5–3.0 s/step on P100) [S1], dependency on geometry for the fixed synthesis transform $T_s$ [S1], and complexity of implementing differentiable proxies for quantization and entropy coding [S1].

## Background
LVAC was introduced by Isik et al. in 2022 in the paper "LVAC: Learned volumetric attribute compression for point clouds using coordinate based networks" [S1]. It builds on the concept of Coordinate Based Networks (CBNs) used in implicit neural representations and integrates them with transform coding techniques from point cloud compression standards like MPEG G-PCC (specifically RAHT) [S1]. The work addresses the challenge of compressing point cloud attributes by treating them as samples of a volumetric function, allowing for efficient compression through learned non-linear interpolation [S1].

## Sources
[S1] LVAC: Learned volumetric attribute compression for point clouds using coordinate based networks, https://doi.org/10.3389/frsip.2022.1008812, fetched 2026-10-26

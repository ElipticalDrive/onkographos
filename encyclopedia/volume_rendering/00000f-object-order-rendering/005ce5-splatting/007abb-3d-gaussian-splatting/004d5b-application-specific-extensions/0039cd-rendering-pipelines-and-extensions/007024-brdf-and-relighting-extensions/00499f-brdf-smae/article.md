# BRDF-SMAE

Also called: Smooth Material Auto-Encoder

## Overview
BRDF-SMAE encodes a single BRDF per point in a neural volume to enable spatially varying BRDF decomposition [S1, unofficial]. It distinguishes itself from siblings like [3D Gaussian Splatting with BRDF Embedding](1174-3d-gaussian-splatting-with-brdf-embedding.md) by using an encoder-decoder architecture to enforce a smooth latent space, rather than storing raw parameters directly [S1, unofficial]. This solves noisy material estimation by clustering similar appearances into shared latent codes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A neural volume where each point stores a BRDF embedding; training data consisting of images and corresponding environment maps (for Light-SMAE variants) or material datasets (for BRDF-SMAE) [S1, unofficial].
*   **Output:** A spatially varying BRDF decomposition, where each point in the volume is associated with a decoded BRDF parameter set [S1, unofficial].

**Data Structures:**
*   **Neural Volume:** A 3D grid or implicit representation where each location $(x, y, z)$ stores a latent code or embedding vector [S1, unofficial].
*   **MLP Architectures:** Three distinct Multi-Layer Perceptrons (MLPs) are used: Encoder, Decoder, and Discriminator [S1, unofficial].
    *   **Encoder:** Maps input BRDF parameters or surface properties to a latent code $z$.
    *   **Decoder:** Maps latent code $z$ back to BRDF parameters.
    *   **Discriminator:** Evaluates the realism of the decoded BRDFs [S1, unofficial].
    *   **Layout:** Each MLP consists of 3 linear layers with 32 output features per layer [S1, unofficial].

**Steps:**
1.  **Encoding:** For each point in the neural volume, the current BRDF parameters (or input representation) are passed through the Encoder MLP to produce a latent code $z$ [S1, unofficial].
2.  **Decoding:** The latent code $z$ is passed through the Decoder MLP to reconstruct the BRDF parameters [S1, unofficial].
3.  **Discrimination:** The decoded BRDF parameters are evaluated by the Discriminator MLP to ensure they lie within the manifold of realistic materials [S1, unofficial].
4.  **Loss Calculation:** The total loss is computed as a weighted sum of reconstruction loss, discriminator loss, and regularization terms [S1, unofficial].
5.  **Optimization:** The network parameters are updated using the Adam optimizer [S1, unofficial].

**Formulas:**
*   **Reconstruction Loss:** Mean Absolute Error (MAE) on the BRDF parameters [S1, unofficial]:
    $$ L_{rec} = \| \text{BRDF}_{pred} - \text{BRDF}_{target} \|_1 $$
*   **Total Loss:**
    $$ L_{total} = \lambda_1 L_{rec} + \lambda_2 L_{disc} + \lambda_3 L_{other} $$
    Where $\lambda_1 = 0.01$, $\lambda_2 = 0.01$, and $\lambda_3 = 0.001$ [S1, unofficial].

**Parameters:**
*   **MLP Depth/Width:** 3 layers, 32 output features [S1, unofficial].
*   **Loss Weights:** $\lambda_1 = 0.01$, $\lambda_2 = 0.01$, $\lambda_3 = 0.001$ [S1, unofficial].
*   **Latent Interpolation:** 64 steps used for latent space interpolation [S1, unofficial].
*   **Training Steps:** 1.5 million steps [S1, unofficial].
*   **Batch Size:** 256 [S1, unofficial].
*   **Optimizer:** Adam, learning rate $10^{-4}$ [S1, unofficial].
*   **Hardware:** NVIDIA 1080 Ti GPU [S1, unofficial].
*   **Light-SMAE Specifics:** Environment maps are augmented by rotating each 10 times and randomly blending two maps during training; maps are downscaled to $128 \times 256$ [S1, unofficial]. Loss weights change to $\lambda_1 = 0.01$, $\lambda_2 = 0.0001$, $\lambda_3 = 0.05$ with 5 interpolation steps [S1, unofficial]. High dynamic range requires careful handling to ensure smooth training [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Convergence Time:** Training takes approximately 3.5 hours to converge on the specified hardware [S1, unofficial].
*   **High Dynamic Range:** Light-SMAE requires specific care to prevent training instability when handling high dynamic range environment maps [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

class BRDF_SMAE:
    def __init__(self, input_dim: int):
        # Encoder, Decoder, Discriminator: 3 MLP layers, 32 output features each [S1, unofficial]
        self.encoder = self._build_mlp(input_dim, 32)
        self.decoder = self._build_mlp(32, 32)
        self.discriminator = self._build_mlp(32, 1)

        # Parameters [S1, unofficial]
        self.lambda1 = 0.01
        self.lambda2 = 0.01
        self.lambda3 = 0.001
        self.lr = 1e-4
        self.batch_size = 256
        self.total_steps = 1500000

        self.optimizer = optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()) + list(self.discriminator.parameters()),
            lr=self.lr
        )

    def _build_mlp(self, in_dim: int, out_dim: int) -> nn.Module:
        # 3 MLP layers with 32 output features [S1, unofficial]
        return nn.Sequential(
            nn.Linear(in_dim, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, out_dim)
        )

    def forward(self, brdf_params: torch.Tensor):
        z = self.encoder(brdf_params)
        reconstructed_brdf = self.decoder(z)
        disc_output = self.discriminator(reconstructed_brdf)
        return reconstructed_brdf, disc_output, z

    def compute_loss(self, reconstructed_brdf: torch.Tensor, target_brdf: torch.Tensor, disc_output: torch.Tensor):
        # MAE on BRDF parameters [S1, unofficial]
        l_rec = torch.mean(torch.abs(reconstructed_brdf - target_brdf))

        # Discriminator loss: sources do not specify the exact formulation [S1, unofficial]
        # Standard GAN training uses MSE; implemented here as standard knowledge [G]
        l_disc = torch.mean((disc_output - 1.0) ** 2)

        # Total loss [S1, unofficial]
        l_total = self.lambda1 * l_rec + self.lambda2 * l_disc + self.lambda3 * 0.0
        return l_total

    def train_step(self, batch: torch.Tensor):
        self.optimizer.zero_grad()
        reconstructed_brdf, disc_output, z = self.forward(batch)
        loss = self.compute_loss(reconstructed_brdf, batch, disc_output)
        loss.backward()
        self.optimizer.step()
        return loss
```

## Subtopics

### SVBRDF with Sparse Latent Space
This variant represents Spatially Varying BRDF (SVBRDF) using an encoder-decoder network with a sparse latent space to impose a prior that real-world objects consist of limited types of materials [S2]. It alleviates noisy roughness from insufficient supervision by transforming input surface point $x$ to latent code $z$, then decoding $z$ to diffuse albedo $a$ and roughness $r$ [S2]. The decoder is a 2-layer network with 32-dimensional input and 128 hidden units [S2]. Sparsity is enforced via Kullback-Leibler divergence: $\ell_{\text{KL}} = \sum_{j=1}^n \text{KL}(\rho \parallel \hat{\rho}_j)$, where $\rho = 0.05$, $n$ is the latent code length, and $\hat{\rho}_j$ is the average of the $j$-th channel over the batch [S2]. The KL term is defined as $\text{KL}(\rho \parallel \hat{\rho}_j) = \rho \log(\rho/\hat{\rho}_j) + (1-\rho) \log((1-\rho)/(1-\hat{\rho}_j))$ [S2]. A smooth loss $\ell_s = \| D(z) - D(z + \xi) \|_1$ clusters close latent codes, where $\xi \sim \mathcal{N}(0, 0.01^2)$ [S2]. The BRDF model uses the Simplified Disney formulation with fixed $F_0 = 0.02$ [S2].

## Operating characteristics
*   **Time Complexity:** Training requires 1.5 million steps, taking approximately 3.5 hours on an NVIDIA 1080 Ti GPU [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The method converges in roughly 3.5 hours with a batch size of 256 [S1, unofficial].
*   **Strengths:** Enables spatially varying BRDF decomposition with a smooth latent space [S1, unofficial].
*   **Limitations:** Requires significant training time and specific hardware (NVIDIA 1080 Ti) for the reported results [S1, unofficial].
*   **When to use:** When spatially varying material decomposition is required and a smooth latent space is beneficial [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The method stores a BRDF embedding in a neural volume at each point to enable spatially varying decomposition [S1, unofficial]. It is trained on the material dataset of Boss et al. [S1, unofficial].

## Sources
[S1] Neural-PIL: Neural Pre-Integrated Lighting for Reflectance Decomposition, https://doi.org/10.48550/arxiv.2110.14373, fetched 2026-10-26 (unofficial)
[S2] Modeling Indirect Illumination for Inverse Rendering, https://doi.org/10.1109/cvpr52688.2022.01809, fetched 2026-10-26

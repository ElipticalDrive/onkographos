# Deformation Field MLP

Also called: Coordinate MLP

## Overview
The Deformation Field MLP is a coordinate-based neural network that predicts spatial offsets for 3D Gaussian primitives to model dynamic motion or geometric corrections [S1, S2][S3, unofficial]. Unlike static scene representations, it explicitly decouples geometry from motion by mapping canonical coordinates and time to deviations in position, rotation, and scaling [S1, S2]. It is chosen when dynamic scenes exhibit high-rank complexity that makes grid-based structures inefficient [S1, S2], or when a smooth spatial prior is needed to prevent overfitting to sparse views [S3, unofficial].

## How it works
**Inputs and Outputs:**
The network takes canonical 3D Gaussian coordinates ($\mu$ or $x_c$) and, in dynamic scenarios, a time parameter ($t$) [S1, S2]. It outputs offsets for position ($\delta x$ or $\Delta \mu$), rotation ($\delta q$ or $\delta r$), and scaling ($\delta s$) [S1, S2]. Opacity ($\alpha$) and color ($c$) are not predicted by this network as they are intrinsic properties independent of motion [S2].

**Data Structures:**
The network is a Multi-Layer Perceptron (MLP) with the following configuration:
*   **Depth:** 8 fully connected layers [S1][S3, unofficial].
*   **Width:** 256 hidden units per layer [S1][S3, unofficial].
*   **Activation:** ReLU for hidden layers; linear (no activation) for output layers [S1][S3, unofficial].
*   **Positional Encoding:** Sinusoidal positional encoding $\gamma(\cdot)$ is applied to inputs [S1, S2][S3, unofficial]. The frequency bands are set to 10 [S3, unofficial].
*   **Skip Connection:** The encoded input is concatenated with the hidden features at the middle layer (Layer 4) [S1][S3, unofficial].

**Numbered Steps:**
1.  **Encode Inputs:** Apply sinusoidal positional encoding $\gamma(\cdot)$ to the canonical position $\mu$ (and time $t$ if applicable) [S1, S2][S3, unofficial].
2.  **Hidden Layers 1–4:** Pass the encoded input through four linear layers with ReLU activations, each with width $W=256$ [S3, unofficial].
3.  **Skip Connection:** Concatenate the original encoded input $\gamma(\mu)$ with the output of Layer 4 [S1][S3, unofficial].
4.  **Hidden Layers 5–8:** Pass the concatenated features through four additional linear layers with ReLU activations, each with width $W=256$ [S3, unofficial].
5.  **Output Heads:** Pass the final feature vector through linear layers to predict the specific offsets [S1].
    *   For dynamic scenes (S1, S2): Three separate linear heads output $\delta x$, $\delta r$, and $\delta s$ [S1].
    *   For static/corrective scenes (S3): A single linear head outputs $\Delta \mu$ [S3, unofficial].

**Formulas:**
The deformation is defined as:
$$ \Delta \mu = D_\theta(\gamma(\mu)) $$
where $D_\theta$ is the 8-layer MLP [S3, unofficial].

For dynamic scenes, the observation space properties are derived from canonical properties $G_c = \{x_c, s_c, q_c, \alpha, c\}$ as [S2]:
$$ x_o = x_c + \delta x $$
$$ s_o = s_c \cdot \exp(\delta s) $$
$$ q_o = q_c \cdot \delta q $$
Note: The operation $\cdot$ on quaternion vectors is equivalent to multiplying the corresponding rotation matrices [S2].

**Parameters:**
*   Hidden dimension: 256 [S1][S3, unofficial].
*   MLP depth: 8 layers [S1][S3, unofficial].
*   PE frequency bands: 10 [S3, unofficial].
*   Deformation learning rate: $1.6 \times 10^{-5}$ [S3, unofficial].
*   Additional storage: ~2MB compared to standard 3D Gaussians [S1].

**Edge Cases and Pitfalls:**
*   **Initialization:** The output head must be initialized such that $\Delta \mu \approx 0$ (identity) to prevent the network from absorbing pose errors at initialization [S3, unofficial].
*   **Pose Accuracy:** Excessively inaccurate camera poses can lead to convergence failure [S1].
*   **Rank Complexity:** Grid/plane-based structures are avoided because dynamic scenes have higher rank than static scenes, and explicit point-based rendering exacerbates this rank [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
import torch.nn as nn

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, num_bands=10):
        super().__init__()
        self.num_bands = num_bands

    def forward(self, x):
        # x shape: (..., 3) for 3D coordinates
        freq_bands = torch.linspace(1, self.num_bands, self.num_bands, device=x.device)
        scaled_x = x.unsqueeze(-1) * freq_bands * math.pi
        pe = torch.cat([torch.sin(scaled_x), torch.cos(scaled_x)], dim=-1)
        return pe

class DeformationFieldMLP(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=256, num_bands=10, output_dim=3):
        super().__init__()
        self.pe = SinusoidalPositionalEncoding(num_bands)
        self.pe_dim = input_dim * 2 * num_bands
        
        # Layers 1-4: Linear + ReLU
        self.layers_1_4 = nn.Sequential(
            nn.Linear(self.pe_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )
        
        # Layers 5-8: Linear + ReLU (input is concat of prev output and PE)
        self.layers_5_8 = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )
        
        # Output head: Linear (no activation)
        self.output_head = nn.Linear(hidden_dim, output_dim)
        
        # Initialize output to zero to prevent absorbing pose errors
        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)

    def forward(self, x, t=None):
        # x: (..., 3) canonical coordinates
        # t: (..., 1) time (optional, for dynamic scenes)
        
        # Encode position
        pe_x = self.pe(x)
        
        # Encode time if provided
        if t is not None:
            pe_t = self.pe(t)
            combined_pe = torch.cat([pe_x, pe_t], dim=-1)
        else:
            combined_pe = pe_x
            
        # Layers 1-4
        h = self.layers_1_4(combined_pe)
        
        # Skip connection: Concatenate original PE
        h = torch.cat([h, combined_pe], dim=-1)
        
        # Layers 5-8
        h = self.layers_5_8(h)
        
        # Output
        delta = self.output_head(h)
        
        return delta
```

## Subtopics

### Dynamic Deformation
Predicts offsets for position, rotation, and scaling based on time. Sets it apart by modeling explicit temporal motion fields rather than static geometry. Choose for high-fidelity dynamic scene reconstruction where motion is complex. Link: [Dynamic Deformation](16422-hfgaussian.md)

### Geometric Correction
Predicts only position offsets to correct CAD models or sparse views. Sets it apart by enforcing a smooth spatial prior over a shared canonical mesh shape. Choose when a strong geometric prior exists and motion is minimal or static. Link: [Geometric Correction](16514-shape-completion-training.md)

## Operating characteristics
*   **Complexity:** Time complexity is linear with respect to the number of Gaussians and MLP depth [S1]. Memory overhead is minimal (~2MB) [S1].
*   **Strengths:** Injects a spatial smoothness prior, avoiding overfitting to sparse views [S3, unofficial]. Decouples motion and geometry [S2].
*   **Limitations:** Does not use grid/plane structures, which may be less efficient for static scenes [S1]. Sensitive to inaccurate camera poses [S1].
*   **When to use:** Dynamic scenes with high-rank complexity [S1, S2] or sparse-view reconstruction requiring geometric smoothing [S3, unofficial].

## Background
The Deformation Field MLP was introduced in the context of Deformable 3D Gaussians for dynamic scene reconstruction [S1]. It was later adapted for surgical scene reconstruction [S2] and sparse-view reconstruction aided by CAD models [S3, unofficial]. The approach draws inspiration from coordinate-based MLPs used in NeRF [S1][S3, unofficial].

## Sources
[S1] Deformable 3D Gaussians for High-Fidelity Monocular Dynamic Scene Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01922, fetched 2026-10-26
[S2] SurgicalGaussian: Deformable 3D Gaussians for High-Fidelity Surgical Scene Reconstruction, https://doi.org/10.1007/978-3-031-72089-5_58, fetched 2026-10-26
[S3] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)

# Deformation Field MLP

Also called: Coordinate MLP

## Overview
The Deformation Field MLP is a coordinate-based neural network that predicts spatial offsets for 3D Gaussian primitives to model dynamic motion or geometric corrections [S1, S2][S3, unofficial]. It solves the problem of representing time-varying geometry or correcting static canonical shapes by decoupling motion and appearance, allowing the network to learn smooth deformations without overfitting to sparse views [S2][S3, unofficial]. Unlike grid-based or plane-based representations used in static scenes, this MLP approach is chosen for dynamic scenes because explicit point-based rendering exacerbates the high rank of dynamic data, making coordinate-based MLPs more effective [S1, S2].

## How it works
**Inputs and Outputs:**
The network takes canonical 3D Gaussian coordinates $\mu$ (or $x_c$) as input, with time $t$ added only when modeling dynamic scenes [S1, S2][S3, unofficial]. It outputs position offsets $\Delta\mu$ for geometric correction [S3, unofficial], or position, rotation, and scale offsets $(\delta_x, \delta_r, \delta_s)$ or $(\delta_x, \delta_s, \delta_q)$ for dynamic motion [S1, S2]. Opacity $\alpha$ and color $c$ are not predicted by this network, as they are treated as intrinsic properties that do not change with motion [S2].

**Data Structures:**
The network is a Multi-Layer Perceptron (MLP) with 8 fully connected layers and a hidden width of 256 neurons [S1][S3, unofficial]. Hidden layers use ReLU activation, while output layers use no activation [S1][S3, unofficial]. Inputs are encoded using sinusoidal positional encoding [S3, unofficial] or Gaussian positional encoding [S2], typically with 10 frequency bands [S3, unofficial]. A skip connection concatenates the encoded input to the hidden features at Layer 4, with [S1] specifying the raw input and [S3, unofficial] specifying the positional encoding [S1][S3, unofficial]. The output head consists of linear layers that predict the offsets [S1][S3, unofficial].

**Numbered Steps:**
1.  **Encode Input:** Apply positional encoding $\gamma(\cdot)$ to the canonical position $\mu$ (and time $t$ if modeling dynamics) [S2][S3, unofficial].
2.  **Forward Pass (Layers 1–4):** Pass the encoded input through the first four linear layers with ReLU activations [S3, unofficial].
3.  **Skip Connection:** Concatenate the encoded input to the hidden feature vector at Layer 4 [S1][S3, unofficial].
4.  **Forward Pass (Layers 5–8):** Pass the concatenated features through the remaining four linear layers with ReLU activations [S3, unofficial].
5.  **Predict Offsets:** Pass the final feature vector through linear output heads (no activation) to predict the offsets [S1][S3, unofficial].

**Formulas:**
For geometric correction (e.g., CADSplat) [S3, unofficial]:
$$ \Delta\mu = D_\theta(\gamma(\mu)) $$
$$ \mu' = \mu + \Delta\mu $$
Where $D_\theta$ is the 8-layer MLP, $\gamma(\cdot)$ is the positional encoding, $\mu$ is the canonical splat position, and $\mu'$ is the deformed position.

For dynamic scene reconstruction (e.g., Deformable 3DGS, SurgicalGaussian) [S1, S2]:
$$ (\delta_x, \delta_s, \delta_q) = F_\theta(\gamma(x_c), \gamma(t)) $$
$$ x_o = x_c + \delta_x $$
$$ s_o = s_c \cdot \exp(\delta_s) $$
$$ q_o = q_c \otimes \delta_q $$
Where $x_c, s_c, q_c$ are canonical position, scale, and rotation; $\delta_x, \delta_s, \delta_q$ are the predicted offsets; $x_o, s_o, q_o$ are the observation space properties; and $\otimes$ denotes quaternion multiplication [S2].

**Parameters:**
*   **Hidden Width:** 256 [S1][S3, unofficial].
*   **Depth:** 8 layers [S1][S3, unofficial].
*   **PE Frequency Bands:** 10 [S3, unofficial].
*   **Deformation Learning Rate:** $1.6 \times 10^{-5}$ [S3, unofficial].
*   **Storage Overhead:** Approximately 2MB compared to standard 3D Gaussians [S1].

**Edge Cases and Pitfalls:**
*   **Initialization:** The output head must be initialized such that the predicted offset $\Delta\mu \approx 0$ (identity) to prevent the network from absorbing pose errors or noise at the start of training [S3, unofficial].
*   **Opacity/Color:** Do not include $\alpha$ and $c$ in the network output; they are static or handled separately [S2].
*   **Pose Errors:** Inaccurate camera poses can lead to convergence failure, as the deformation network may fail to correct for large misalignments [S1].
*   **Dynamic Rank:** Grid/plane structures are avoided for dynamic scenes because they assume low-rank tensors, whereas dynamic scenes have higher rank, which is exacerbated by explicit point-based rendering [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import math

def sinusoidal_pe(x, num_bands=10):
    """Standard sinusoidal positional encoding [G]."""
    freq_bands = torch.linspace(1, num_bands, num_bands, device=x.device)
    scaled_time = freq_bands * math.pi
    pe = torch.cat([torch.sin(x[..., None] * scaled_time), 
                    torch.cos(x[..., None] * scaled_time)], dim=-1)
    return pe

class DeformationFieldMLP(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=256, num_bands=10, predict_time=False, output_dim=3):
        super().__init__()
        self.predict_time = predict_time
        self.num_bands = num_bands
        self.input_dim = input_dim
        
        # Input dimension after PE: input_dim * 2 * num_bands
        pe_dim = input_dim * 2 * num_bands
        if predict_time:
            pe_dim += 1 * 2 * num_bands  # time is 1D
            
        # Layers 1-4: Linear + ReLU [S1][S3, unofficial]
        self.layers_1_4 = nn.Sequential(
            nn.Linear(pe_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )
        
        # Skip connection dimension: hidden_dim + pe_dim
        skip_dim = hidden_dim + pe_dim
        
        # Layers 5-8: Linear + ReLU [S1][S3, unofficial]
        self.layers_5_8 = nn.Sequential(
            nn.Linear(skip_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )
        
        # Output head: Linear, no activation [S1][S3, unofficial]
        # S1/S2 predict 3 offsets (pos, scale, rot). S3 predicts 1 offset (pos).
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        
        # Initialize output layer to zero for identity start [S3, unofficial]
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x, t=None):
        """
        x: canonical position (..., 3)
        t: time (..., 1), optional
        """
        # 1. Encode Input
        pe_x = sinusoidal_pe(x, self.num_bands)
        if self.predict_time and t is not None:
            pe_t = sinusoidal_pe(t, self.num_bands)
            input_enc = torch.cat([pe_x, pe_t], dim=-1)
        else:
            input_enc = pe_x
            
        original_enc = input_enc.clone()
        
        # 2. Forward Pass Layers 1-4
        h = self.layers_1_4(input_enc)
            
        # 3. Skip Connection at Layer 4 [S1][S3, unofficial]
        h = torch.cat([h, original_enc], dim=-1)
        
        # 4. Forward Pass Layers 5-8
        h = self.layers_5_8(h)
            
        # 5. Predict Offsets
        offsets = self.output_layer(h)
        
        return offsets
```

## Operating characteristics
*   **Time Complexity:** Inference is $O(L \cdot W^2)$ per Gaussian, where $L$ is depth and $W$ is width, making per-primitive evaluation very fast [G].
*   **Memory Complexity:** The network weights are shared across all Gaussians, resulting in a small storage overhead of approximately 2MB compared to storing per-Gaussian deformation parameters [S1].
*   **Strengths:** Injects a spatial smoothness prior, helping to avoid overfitting to sparse views [S3, unofficial]. Decouples motion and geometry [S2].
*   **Limitations:** Cannot represent opacity or color changes with motion [S2]. Sensitive to inaccurate camera poses [S1].
*   **When to use:** Dynamic scenes where grid/plane structures fail due to high rank [S1, S2]. Sparse-view reconstruction with strong geometric priors (CAD) [S3, unofficial].
*   **When not to use:** Static scenes where grid-based methods are superior [S1]. Scenes with complex, non-smooth local deformations that an MLP might underfit [G].

## Background
The Deformation Field MLP was introduced in the context of Deformable 3D Gaussians for high-fidelity monocular dynamic scene reconstruction [S1]. It was subsequently adapted for surgical scene reconstruction (SurgicalGaussian) [S2] and for sparse-view reconstruction aided by CAD models (CADSplat) [S3, unofficial]. The approach draws inspiration from coordinate-based MLPs like NeRF, utilizing skip connections and positional encoding to model continuous functions [S1][S3, unofficial].

## Sources
[S1] Deformable 3D Gaussians for High-Fidelity Monocular Dynamic Scene Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01922, fetched 2026-10-26
[S2] SurgicalGaussian: Deformable 3D Gaussians for High-Fidelity Surgical Scene Reconstruction, https://doi.org/10.1007/978-3-031-72089-5_58, fetched 2026-10-26
[S3] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)

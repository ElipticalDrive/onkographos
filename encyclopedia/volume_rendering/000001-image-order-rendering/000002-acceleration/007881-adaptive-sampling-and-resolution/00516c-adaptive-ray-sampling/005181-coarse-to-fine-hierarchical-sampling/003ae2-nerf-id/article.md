# NeRF-ID

Also called: NeRF in detail

## Overview
NeRF-ID (NeRF in detail) is a method that replaces the heuristic coarse-to-fine sampling strategy of NeRF with a differentiable 'proposer' module, enabling end-to-end training of the entire system (coarse network, proposer, and fine network) to improve view synthesis quality [S1, unofficial]. Unlike the original NeRF which uses a handcrafted procedure involving coarse densities to define a piece-wise constant PDF [S1, unofficial], NeRF-ID uses a learnable proposer that takes coarse features and positions as input to directly output fine sample locations [S1, unofficial]. It builds on [Coarse-to-Fine Hierarchical Sampling](14488-coarse-to-fine-hierarchical-sampling.md).

## How it works
**Inputs and Outputs:**
*   **Input:** A ray defined by near and far planes. The coarse network outputs $N_c$ features and densities for equally spaced samples.
*   **Output:** A rendered color $\hat{\mathbf{C}}$ for the ray, computed using $N_c + N_f$ samples.

**Data Structures:**
*   **Coarse Features:** A sequence of $N_c$ feature vectors $\mathbf{f}_i \in \mathbb{R}^D$, where $D$ is the feature dimension of the coarse network's last layer before the density projection.
*   **Coarse Positions:** A sequence of $N_c$ scalars $t_i \in [0, 1]$, normalized such that 0 corresponds to the near plane and 1 to the far plane.
*   **Proposer Output:** A sequence of $N_f$ scalars $p_j \in [0, 1]$, representing the normalized positions for the fine samples.

**Numbered Steps:**
1.  **Coarse Sampling:** Query the coarse network on $N_c$ equally spaced samples along the ray to obtain features $\mathbf{f}_i$ and densities $\sigma_i$ for $i=1 \dots N_c$.
2.  **Proposer Input Preparation:** Construct the input for the proposer module by pairing each coarse feature $\mathbf{f}_i$ with its normalized position $t_i$.
3.  **Proposer Execution:** Pass the sequence of $(\mathbf{f}_i, t_i)$ pairs through the chosen proposer architecture to generate $N_f$ proposed positions.
4.  **Fine Sampling:** Query the fine network on the union of the original $N_c$ coarse samples and the $N_f$ proposed fine samples.
5.  **Rendering:** Compute the final ray color using the rendering equation with all $N_c + N_f$ samples.

**Formulas:**
The rendering equation for ray color $\hat{\mathbf{C}}$ is:
$$ \hat{\mathbf{C}} = \sum_{i=1}^N w_i \mathbf{c}_i $$
where $N = N_c + N_f$, $\mathbf{c}_i$ is the color at the $i$-th sample, and the weight $w_i$ and transmittance $T_i$ are:
$$ w_i = T_i \left( 1 - \exp(-\sigma_i(t_{i+1} - t_i)) \right) $$
$$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j(t_{i+1} - t_i)\right) $$
Here, $\sigma_i$ is the density, $t_i$ is the location along the ray for the $i$-th sample, and $t_{i+1}$ is the location of the next sample in the sorted sequence of all $N$ samples [S1, unofficial].

The proposer outputs a new set of $N_f$ positions along the ray in $[0, 1]$, obtained by passing the scalar output through a sigmoid function $\sigma(x) = \frac{1}{1+e^{-x}}$ [S1, unofficial].

**Parameters:**
*   $N_c$: Number of equally spaced samples queried from the coarse network. Typical values are not explicitly given in the sources, but standard NeRF uses small integers (e.g., 48-64).
*   $N_f$: Number of additional samples proposed by the proposer for the fine network. Typical values are not explicitly given in the sources, but standard NeRF uses larger integers (e.g., 48-64).
*   $D$: Feature dimension of the coarse network. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Training Instability:** Training the proposer from scratch can be unstable due to lack of supervision. A two-stage training strategy is required [S1, unofficial].
*   **Feature-Position Association:** Simply average pooling features and positional encodings linearly loses the feature-position association. A non-linearity (ReLU) is required before pooling in the Pool architecture [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class NeRFID:
    def __init__(self, coarse_net, fine_net, proposer, N_c, N_f):
        self.coarse_net = coarse_net
        self.fine_net = fine_net
        self.proposer = proposer
        self.N_c = N_c
        self.N_f = N_f

    def render_ray(self, ray_origin, ray_direction, near, far):
        # Step 1: Coarse Sampling
        t_coarse = torch.linspace(0, 1, self.N_c, device=ray_origin.device)
        t_coarse = near + t_coarse * (far - near)
        
        # Query coarse network
        # Assume coarse_net returns (features, densities)
        # features: (N_c, D), densities: (N_c,)
        features_coarse, densities_coarse = self.coarse_net(t_coarse, ray_origin, ray_direction)
        
        # Step 2 & 3: Proposer
        # Proposer input: features and normalized positions [0, 1]
        # Proposer output: N_f normalized positions [0, 1]
        t_fine_norm = self.proposer(features_coarse, t_coarse)
        
        # Convert normalized positions to actual ray coordinates
        t_fine = near + t_fine_norm * (far - near)
        
        # Step 4: Fine Sampling
        # Union of coarse and fine samples
        t_all = torch.cat([t_coarse, t_fine], dim=0)
        t_all, indices = torch.sort(t_all)
        
        # Query fine network
        # Assume fine_net returns (colors, densities)
        # colors: (N_c + N_f, 3), densities: (N_c + N_f,)
        colors, densities = self.fine_net(t_all, ray_origin, ray_direction)
        
        # Step 5: Rendering
        # Compute rendering equation
        # Intervals
        dt = t_all[1:] - t_all[:-1]
        # Pad dt to match number of samples (last interval is 0 or handled by formula)
        # Standard NeRF formula uses t_{i+1} - t_i for weight calculation
        # For the last sample, the interval is effectively 0 or handled by transmittance
        dt_padded = torch.cat([dt, torch.zeros(1, device=dt.device)])
        
        # Transmittance T_i = exp(-sum_{j=1}^{i-1} sigma_j * dt_j)
        # alpha_i = 1 - exp(-sigma_i * dt_i)
        # w_i = T_i * alpha_i
        
        # Cumulative sum of sigma * dt for transmittance
        # sigma * dt
        sigma_dt = densities * dt_padded
        # Cumulative sum excluding current element for T_i
        # T_i = exp(-sum_{j=0}^{i-1} sigma_j * dt_j)
        # Using cumsum, T_i = exp(-cumsum(sigma_dt)[i-1]) if i>0 else 1.0
        cum_sigma_dt = torch.cumsum(sigma_dt, dim=0)
        T = torch.exp(torch.cat([torch.zeros(1, device=cum_sigma_dt.device), cum_sigma_dt[:-1]]))
        
        # Alpha
        alpha = 1.0 - torch.exp(-densities * dt_padded)
        
        # Weights
        w = T * alpha
        
        # Color
        color = torch.sum(w.unsqueeze(-1) * colors, dim=0)
        
        return color

class TransformerProposer(nn.Module):
    def __init__(self, D, N_f, hidden_dim=256, num_heads=4, num_layers=2):
        super().__init__()
        self.N_f = N_f
        self.D = D
        
        # Positional encoding for input features
        self.input_pos_enc = nn.Linear(D, hidden_dim)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Transformer Decoder
        # Learnable queries
        self.queries = nn.Parameter(torch.randn(1, N_f, hidden_dim))
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=num_heads, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, 1)
        
    def forward(self, features, positions):
        # features: (N_c, D)
        # positions: (N_c,)
        
        # Add positional encoding to features
        # Simple linear projection as per description "summed up with positional encoding"
        # But Transformer encoder expects sequence. 
        # The description says "transformer encoder processes the input features"
        # Let's assume features are projected to hidden_dim
        x = self.input_pos_enc(features) # (N_c, hidden_dim)
        
        # Encode
        encoded = self.encoder(x) # (N_c, hidden_dim)
        
        # Decode with learned queries
        # Queries: (1, N_f, hidden_dim)
        # Key/Value: encoded
        proposals = self.decoder(self.queries, encoded) # (1, N_f, hidden_dim)
        
        # Output scalar positions
        proposals = self.fc(proposals).squeeze(-1) # (1, N_f)
        
        # Sigmoid to [0, 1]
        proposals = torch.sigmoid(proposals)
        
        return proposals

class PoolProposer(nn.Module):
    def __init__(self, D, N_f, hidden_dim=256):
        super().__init__()
        self.N_f = N_f
        self.D = D
        self.fc1 = nn.Linear(D, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, N_f)
        
    def forward(self, features, positions):
        # features: (N_c, D)
        # positions: (N_c,)
        
        # Positional encoding (sinusoidal or learned)
        # Assuming simple linear projection for positional encoding as per "summed up"
        # The text says "summed up with the positional encoding of its location"
        # Let's assume a simple linear projection for pos enc to match D
        pos_enc = positions.unsqueeze(-1) # (N_c, 1)
        # This step is ambiguous in text: "summed up with the positional encoding"
        # If pos_enc is scalar, it needs broadcasting or projection.
        # Let's assume pos_enc is projected to D or features are projected first.
        # Text: "Each point feature is summed up with the positional encoding... passed through FC"
        # This implies pos_enc has same dim as feature or is broadcastable.
        # Let's assume pos_enc is a scalar added to each feature dim? No, that's weird.
        # More likely: pos_enc is a vector of size D, or features are projected to a scalar?
        # "summed up with the positional encoding of its location along the ray"
        # Let's assume a learned embedding for position or simple sin/cos.
        # For simplicity in pseudocode, let's assume pos_enc is a vector of size D.
        # But positions is (N_c,). 
        # Let's assume a simple linear projection of position to D.
        pos_proj = torch.sin(positions.unsqueeze(-1) * 1000) # Simple PE
        pos_proj = pos_proj.expand(-1, self.D) # (N_c, D)
        
        x = features + pos_proj # (N_c, D)
        x = F.relu(self.fc1(x)) # (N_c, hidden_dim)
        
        # Average pooling
        ray_repr = torch.mean(x, dim=0, keepdim=True) # (1, hidden_dim)
        
        # FC to N_f
        proposals = self.fc2(ray_repr) # (1, N_f)
        
        # Sigmoid
        proposals = torch.sigmoid(proposals)
        
        return proposals

class MLPMixProposer(nn.Module):
    def __init__(self, D, N_f, hidden_dim=256):
        super().__init__()
        self.N_f = N_f
        self.D = D
        # MLPMix block is complex. Simplified as a single MLP layer for pseudocode
        # Text: "Apply a single MLPMix block... followed by average pooling... decode via FC"
        # Assuming MLPMix is a permutation-invariant or position-aware mixer.
        # For pseudocode, we'll use a simple MLP that processes the sequence.
        self.fc1 = nn.Linear(D, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, N_f)
        
    def forward(self, features, positions):
        # features: (N_c, D)
        # positions: (N_c,)
        
        # Sort features by position
        sorted_indices = torch.argsort(positions)
        features_sorted = features[sorted_indices]
        
        # Apply MLPMix (simplified as MLP)
        x = F.relu(self.fc1(features_sorted))
        x = F.relu(self.fc2(x))
        
        # Average pooling
        ray_repr = torch.mean(x, dim=0, keepdim=True) # (1, hidden_dim)
        
        # FC to N_f
        proposals = self.fc3(ray_repr) # (1, N_f)
        
        # Sigmoid
        proposals = torch.sigmoid(proposals)
        
        return proposals
```

## Operating characteristics
*   **Time Complexity:** The proposer adds negligible computational overhead as it is designed to be small relative to the coarse and fine networks [S1, unofficial]. The total computation is dominated by the coarse and fine network queries.
*   **Memory Complexity:** The proposer adds minimal memory overhead due to its small size [S1, unofficial].
*   **Measured Performance:** NeRF-ID achieves superior view synthesis quality over NeRF and state-of-the-art on the synthetic Blender benchmark and on par or better performance on the real LLFF-NeRF scenes [S1, unofficial].
*   **Scaling:** By leveraging the predicted sample importance, a 25% saving in computation can be achieved without significantly sacrificing rendering quality [S1, unofficial].
*   **Strengths:** End-to-end training allows the system to learn optimal sampling strategies. Superior view synthesis quality.
*   **Limitations:** Training from scratch can be unstable without the two-stage pre-training strategy [S1, unofficial].
*   **When to use:** When high-quality view synthesis is required and computational resources allow for the additional proposer module.
*   **When not:** When computational resources are extremely limited and the overhead of the proposer is prohibitive, or when the two-stage training is not feasible.

## Background
NeRF-ID was introduced in the paper "NeRF in detail: Learning to sample for view synthesis" [S1, unofficial]. It addresses the limitation of the vanilla coarse-to-fine approach in NeRF, which is based on a heuristic and not trained end-to-end [S1, unofficial]. The method was developed to improve view synthesis quality by learning a differentiable proposer module [S1, unofficial].

## Sources
[S1] NeRF in detail: Learning to sample for view synthesis, https://doi.org/10.48550/arxiv.2106.05264, fetched 2026-10-27 (unofficial)

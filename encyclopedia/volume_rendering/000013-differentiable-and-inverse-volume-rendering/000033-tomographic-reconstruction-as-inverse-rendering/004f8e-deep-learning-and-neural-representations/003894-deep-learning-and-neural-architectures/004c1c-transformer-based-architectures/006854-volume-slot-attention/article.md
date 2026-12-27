# Volume Slot Attention
Also called: Slot Attention with GRU
## Overview
Volume Slot Attention maps input feature vectors to a fixed set of $K$ latent slots via iterative attention, enabling object-centric decomposition of volumetric scenes [S1, unofficial][S2]. It differs from standard transformer attention by enforcing competitive slot assignment and integrating a Gated Recurrent Unit (GRU) to maintain temporal consistency across timestamps [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: A sequence of input feature vectors $H = \{h_t\}_{t=1}^T$ at each timestamp $t$, where $h_t \in \mathbb{R}^{N \times d}$ ($N$ features, dimension $d$) [S1, unofficial].
- Input: Previous slot features $S_{t-1} \in \mathbb{R}^{K \times d}$ (for $t>1$); random initialization for $t=1$ [S1, unofficial][S2].
- Output: Updated slot features $S_t \in \mathbb{R}^{K \times d}$ representing the object-centric decomposition at timestamp $t$ [S1, unofficial].

**Data Structures:**
- $S_t$: Tensor of shape $(K, d)$ storing slot features [S1, unofficial].
- $A_t$: Attention matrix of shape $(K, N)$ [S1, unofficial].
- $W_t$: Normalized attention weights of shape $(K, N)$ [S1, unofficial].
- $U_t$: Aggregated feature vector of shape $(K, d)$ [S1, unofficial].

**Parameters:**
- $D$: Fixed softmax temperature scaling factor [S1, unofficial].
- $K$: Number of slots (objects) to extract [S1, unofficial].
- Iteration count: 3 repetitions of the attention/GRU update per timestamp [S1, unofficial].
- Linear projections: $q(\cdot), k(\cdot), v(\cdot)$ mapping $\mathbb{R}^d \rightarrow \mathbb{R}^d$ [S1, unofficial][S2].

**Algorithm:**
For each timestamp $t$:
1. Initialize $S_{temp} = S_{t-1}$ (or random for $t=1$) [S1, unofficial][S2].
2. Repeat 3 times:
   a. Compute query and key projections: $Q = q(S_{temp}) \in \mathbb{R}^{K \times d}$, $K_{feat} = k(h_t) \in \mathbb{R}^{N \times d}$ [S1, unofficial][S2].
   b. Compute attention scores: $E = \frac{Q K_{feat}^T}{D} \in \mathbb{R}^{K \times N}$ [S1, unofficial].
   c. Normalize to get attention matrix: $A = \mathrm{softmax}(E) \in \mathbb{R}^{K \times N}$ [S1, unofficial][S2].
   d. Compute normalized weights: $W_{i,j} = \frac{A_{i,j}}{\sum_{m=1}^N A_{m,j}}$ [S1, unofficial][S2].
   e. Aggregate features: $U = W^T v(h_t) \in \mathbb{R}^{K \times d}$ [S1, unofficial][S2].
   f. Update slots: $S_{temp} = \mathrm{GRU}(U, S_{temp})$ [S1, unofficial].
3. Set $S_t = S_{temp}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class VolumeSlotAttention(nn.Module):
    def __init__(self, dim, num_slots, temperature, num_iterations=3):
        super().__init__()
        self.num_slots = num_slots
        self.temperature = temperature
        self.num_iterations = num_iterations
        # Linear projections for q, k, v
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        # GRU for slot update
        self.gru = nn.GRUCell(dim, dim)

    def forward(self, features, prev_slots=None):
        """
        features: (N, D) input feature vectors at current timestamp
        prev_slots: (K, D) slot features from previous timestamp, or None for init
        """
        N, D = features.shape
        K = self.num_slots
        
        # Initialize slots if not provided
        if prev_slots is None:
            # Random initialization as per Slot-Attention background [S2]
            slots = torch.randn(K, D, device=features.device)
        else:
            slots = prev_slots.clone()

        # Iterative attention and GRU update
        for _ in range(self.num_iterations):
            # 1. Projections
            Q = self.q(slots)  # (K, D)
            K_feat = self.k(features)  # (N, D)
            V_feat = self.v(features)  # (N, D)

            # 2. Attention Scores
            # Scale by fixed softmax temperature D as per [S1, unofficial]
            scores = torch.matmul(Q, K_feat.T) / self.temperature  # (K, N)
            
            # 3. Softmax Attention Matrix
            A = F.softmax(scores, dim=1)  # (K, N)
            
            # 4. Normalized Weights W
            # W_ij = A_ij / sum_m(A_mj) -> column-wise normalization [S1, unofficial][S2]
            A_sum = A.sum(dim=0, keepdim=True)  # (1, N)
            # Avoid division by zero
            A_sum = torch.clamp(A_sum, min=1e-9)
            W = A / A_sum  # (K, N)
            
            # 5. Aggregate Features U = W^T @ V
            U = torch.matmul(W.T, V_feat)  # (K, D)
            
            # 6. GRU Update
            slots = self.gru(U, slots)  # (K, D)
            
        return slots
```

**Edge Cases and Pitfalls:**
- Gradient instability: The iterative update process is susceptible to instability when propagating gradients back through the iterations [S2].
- Initialization: Random initialization of slots can lead to suboptimal convergence; learnable initialization (e.g., BO-QSA) is an alternative [S2].
- Temperature: $D$ acts as a fixed softmax temperature; incorrect scaling can lead to uniform or peaked attention distributions [S1, unofficial].

## Subtopics

### Slot-Attention
Slot-Attention is the foundational iterative attention mechanism that Volume Slot Attention builds upon [S2]. It maps $N$ input features to $K$ slots via competitive attention, where slots are updated using an iterative function $\mathcal{U}_\theta$ (often a GRU) [S2]. It is chosen when object-centric decomposition is required without temporal recurrence [S2]. Its key limitation is gradient instability during iterative updates [S2]. Link: [Slot-Attention](https://arxiv.org/abs/2006.09358).

## Operating characteristics
- Iterative nature: The method repeats the attention and GRU update 3 times per timestamp, increasing computational cost per step [S1, unofficial].
- Temporal consistency: Integration of the GRU allows the model to maintain state across timestamps, supporting dynamic scene reconstruction [S1, unofficial].
- Memory usage: Requires storing slot features $S_t$, attention matrices $A_t$, and normalized weights $W_t$ for each iteration [S1, unofficial].

## Background
Volume Slot Attention extends Slot-Attention to volumetric representations, integrating a GRU for temporal consistency across timestamps [S1, unofficial][S2]. It is used in dynamic radiance field reconstruction to decouple scene representation into interpretable objects via slot features [S1, unofficial].

## Sources
[S1] DynaVol: Unsupervised Learning for Dynamic Scenes through Object-Centric Voxelization, https://doi.org/10.48550/arxiv.2305.00393, fetched 2026-10-26 (unofficial)
[S2] SlotLifter: Slot-Guided Feature Lifting for Learning Object-Centric Radiance Fields, https://doi.org/10.1007/978-3-031-72673-6_15, fetched 2026-10-29

# Mixture-of-Experts Implicit Neural Representation

Also called: MoE-INR

## Overview
Mixture-of-Experts Implicit Neural Representation (MoE-INR) is an implicit neural representation architecture that uses a mixture-of-experts framework to automatically subdivide spatiotemporal fields and dynamically assign input coordinates to specialized expert networks for time-varying volumetric data compression [S1]. Unlike conventional INRs that use a single network for the entire field or grid-based INRs that manually decompose the field into spatial blocks (causing boundary discontinuity), MoE-INR automates irregular subdivisions and uses a shared encoder to maintain cross-boundary continuity [S1]. It serves as a unified framework that can function as a conventional INR ($k=1$), a grid-based INR (with spatial pre-training), or an ensemble INR (by averaging multiple experts) [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A spatiotemporal coordinate $c = (x, y, z, t)$ and a set of training coordinates with ground truth voxel values $v$ [S1].
- **Output:** A predicted scalar voxel value $\hat{v}$ for the input coordinate [S1].

**Data Structures and Layout:**
The architecture consists of three components [S1]:
1. **Policy Network:** A sequence of fully connected (FC) layers with $\sin(\cdot)$ activation, followed by a final FC layer with softmax activation [S1]. It outputs logits that are converted to a probability vector via softmax [S1].
2. **Shared Encoder:** Takes the input coordinate, applies positional encoding (learnable Fourier transformation), passes through FC layers with $\sin(\cdot)$ activation to increase dimensionality, and refines the representation using a residual block with a bottleneck into a compact high-dimensional feature vector [S1].
3. **Expert Decoders:** A set of $k$ expert decoders, each with the same architecture but distinct parameters [S1]. Each consists of FC layers with $\sin(\cdot)$ activation and a final FC layer without activation [S1]. Each decoder takes the high-dimensional representation as input and outputs a scalar value [S1].

**Numbered Steps:**
1. **Pre-training (Initialization):** Optimize only the Policy Network and Shared Encoder to provide good initialization for expert assignment and feature representation [S1].
2. **Pre-training Assignment Generation:** Generate ground truth expert assignments $y_c$ for supervised pre-training using one of: spatial partition ($k$ non-overlapping spatial blocks), temporal partition ($k$ non-overlapping time intervals), or voxel clustering ($k$-means on voxels) [S1]. Random partition is also possible but yields inferior results [S1].
3. **Pre-training Optimization:** Minimize the supervised cross-entropy loss or unsupervised load-balancing loss to guide the policy network [S1].
4. **Training (Joint Optimization):** Jointly optimize Policy Network, Shared Encoder, and all Expert Decoders [S1].
5. **Forward Pass:** For a coordinate $c$, the Policy Network computes assignment probabilities [S1]. The Shared Encoder computes the high-dimensional representation [S1]. The single expert $j^* = \arg\max_j p_j$ is activated to predict $\hat{v}$ from the representation [S1].

**Formulas:**
- **Supervised Pre-training Loss (Cross-Entropy):** $\mathcal{L}_{\text{pre}} = -\log \left( \frac{e^{p_{y_c}}}{\sum_{j=1}^k e^{p_j}} \right)$, where $p_j$ is the logit for expert $j$ outputted by the policy network, and $y_c$ is the ground truth expert index [S1].
- **Unsupervised Pre-training Loss (Load Balancing):** $\mathcal{L}_{\text{lb}} = \frac{1}{N^2} \sum_{j=1}^k c_j s_j$, where $c_j$ is the number of coordinates assigned to expert $j$, $s_j$ is the sum of assignment probabilities to expert $j$ across all coordinates, and $N$ is the total number of coordinates [S1].
- **Training Loss (MSE weighted by policy probabilities):** $\mathcal{L}_{\text{train}} = \sum_{j=1}^k p_j \|v_j - v\|^2$, where $p_j$ is the probability of assigning to expert $j$, $v_j$ is the predicted value from expert $j$, and $v$ is the ground truth voxel value [S1].

**Parameters:**
- $M$: Number of initial neurons specified by users [S1].
- $k$: Number of expert decoders. Optimal value is 7 for the ionization (PD) dataset (CR 10,078) [S1].
- Parameter Allocation: The "Larger encoder" strategy is optimal, allocating most parameters to the shared encoder to assist policy assignment and provide compact representation [S1].
- Total Parameters: $\text{Params} = \underbrace{4M + M + M^2 + M + 9M \times k + k}_{\text{Policy}} + \underbrace{4M + M + 8M^2 + 4M + 32M^2 + 8M + 36M^2 + 12M}_{\text{Encoder}} + \underbrace{k \times (8M + 1)}_{\text{Experts}}$ [S1].

**Edge Cases and Pitfalls:**
- **Too many experts:** Using more than 7 experts degrades performance because the policy network struggles to correctly classify and assign coordinates, leading to misclassifications [S1].
- **Pre-training schemes:** Random partition and load balancing pre-training schemes fail to produce meaningful assignments, resulting in inferior performance compared to no pre-training [S1].
- **Boundary continuity:** Grid-based INRs cause boundary discontinuity; MoE-INR avoids this by using a shared encoder across all blocks [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    """Learnable Fourier transformation mapping coordinates to high-dimensional space [S1]."""
    def __init__(self, in_dim=4, out_dim=64):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.proj(x)

class ResidualBlock(nn.Module):
    """Residual block with bottleneck to refine representation [S1]."""
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim // 2)
        self.fc2 = nn.Linear(dim // 2, dim)
        self.act = torch.sin

    def forward(self, x):
        return x + self.fc2(self.act(self.fc1(x)))

class PolicyNetwork(nn.Module):
    def __init__(self, in_dim, hidden_dim, k):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, k)

    def forward(self, x):
        x = torch.sin(self.fc1(x))
        x = torch.sin(self.fc2(x))
        return self.fc_out(x)

class SharedEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.pe = PositionalEncoding(in_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.fc3 = nn.Linear(hidden_dim * 2, hidden_dim * 4)
        self.res = ResidualBlock(hidden_dim * 4)
        self.fc_final = nn.Linear(hidden_dim * 4, out_dim)

    def forward(self, x):
        h = self.pe(x)
        h = torch.sin(self.fc1(h))
        h = torch.sin(self.fc2(h))
        h = torch.sin(self.fc3(h))
        h = self.res(h)
        return self.fc_final(h)

class ExpertDecoder(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 1)

    def forward(self, h):
        h = torch.sin(self.fc1(h))
        h = torch.sin(self.fc2(h))
        return self.fc_out(h).squeeze(-1)

class MoEINR(nn.Module):
    def __init__(self, k, M):
        super().__init__()
        self.k = k
        self.policy = PolicyNetwork(in_dim=4, hidden_dim=M, k=k)
        self.encoder = SharedEncoder(in_dim=4, hidden_dim=M, out_dim=M * 4)
        self.experts = nn.ModuleList([ExpertDecoder(in_dim=M * 4, hidden_dim=M) for _ in range(k)])

    def forward(self, coords):
        # coords: (N, 4)
        logits = self.policy(coords)
        probs = F.softmax(logits, dim=-1)
        h = self.encoder(coords)
        expert_idx = torch.argmax(probs, dim=-1)
        preds = torch.zeros(coords.shape[0], device=coords.device)
        for i in range(coords.shape[0]):
            preds[i] = self.experts[expert_idx[i].item()](h[i])
        return preds, probs

    def compute_loss(self, coords, ground_truth):
        h = self.encoder(coords)
        all_preds = torch.stack([exp(h) for exp in self.experts], dim=1)
        probs = F.softmax(self.policy(coords), dim=-1)
        errors = (all_preds - ground_truth.unsqueeze(1)) ** 2
        return torch.mean(torch.sum(probs * errors, dim=1))

    def pretrain_supervised(self, coords, gt_assignments):
        logits = self.policy(coords)
        return F.cross_entropy(logits, gt_assignments)
```

## Subtopics

### MIMO-NeRF-self-R2
A sibling method focusing on multi-input multi-output NeRF architectures [G]. MoE-INR differs by using a mixture-of-experts framework for automatic spatiotemporal subdivision rather than a fixed multi-input structure [S1]. [Link](11400-mimo-nerf-self-r2.md)

## Operating characteristics
- **Time and Memory Complexity:** Memory Usage (MU) increases with the number of experts $k$ [S1]. For the ionization (PD) dataset (CR 10,078), MU ranges from 8,177 MB ($k=2$) to 21,745 MB ($k=9$) [S1]. Compression Time (CT) also increases with $k$, ranging from 11.83 hours ($k=2$) to 25.36 hours ($k=9$) [S1]. Visualization cost for conventional INRs is highest due to reliance on matrix multiplications; MoE-INR with $k=1$ reduces to a conventional INR [S1].
- **Measured Performance:** On the vortex dataset (CR 5,065), the larger encoder allocation achieved 96.90% of parameters in the encoder, 0.82% in experts, and 2.28% in the policy network, yielding the best PSNR and LPIPS [S1]. On the ionization (PD) dataset (CR 10,078), 7 experts yielded the best PSNR (58.76 dB) and LPIPS (0.024) [S1]. On the ionization (T) dataset (CR 5,033, 7 experts), voxel clustering pre-training achieved the best PSNR (56.71 dB) and LPIPS (0.047) [S1].
- **Strengths:** Automates irregular subdivisions of spatiotemporal fields, maintains cross-boundary continuity via a shared encoder, and serves as a unified framework accommodating conventional, grid-based, and ensemble INRs [S1]. It significantly outperforms existing non-MoE and MoE-based INRs and traditional lossy compression methods across quantitative and qualitative metrics [S1].
- **Limitations:** Performance degrades if the number of experts is too high (e.g., $>7$ in tested scenarios) due to policy network misclassification [S1]. Requires careful selection of pre-training scheme, as random partition and load balancing yield inferior results [S1].
- **When to use:** Time-varying volumetric data compression and representation in scientific visualization, particularly for datasets with complex spatiotemporal patterns [S1].
- **When not to use:** When computational resources are extremely limited and a single conventional INR is insufficient but $k$ experts are too heavy, or when boundary artifacts are not a concern and a simpler grid-based approach suffices [G].

## Background
- **Origin:** The mixture-of-experts (MoE) paradigm was originally proposed by Nowlan and Hinton, applying supervision to a system of separate networks where each handles a subset of training samples and specializes in a different part of the data space [S1].
- **History and Development:** MoE-INR was developed to address limitations in existing INRs for scientific data compression, specifically the inability of conventional INRs to preserve complex features and the boundary discontinuity of grid-based INRs [S1]. It automates field subdivision and uses a shared encoder to preserve continuity [S1].
- **Usage:** Used for time-varying volumetric data compression and representation in scientific datasets including argon bubble, combustion, ionization, Tangaroa, and vortex [S1].

## Sources
[S1] MoE-INR: Implicit Neural Representation with Mixture-of-Experts for ..., https://academicweb.nd.edu/~cwang11/papers/vis25-moeinr.pdf, fetched 2026-10-29

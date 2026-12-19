# Switch-NeRF

Also called: HMoHE, Heterogeneous Mixture of Hash Experts

## Overview
Switch-NeRF++ is a large-scale Neural Radiance Field (NeRF) method that scales to massive scenes (e.g., >6.5 km²) by learning a heterogeneous decomposition of the 3D space and representing it with a Mixture of Experts (MoE) [S1]. Unlike its predecessor Switch-NeRF, which uses homogeneous MLP experts and an MLP gating network, Switch-NeRF++ employs a hash-based gating network and heterogeneous hash experts with varying resolution ranges to capture multi-scale scene details efficiently [S1]. It solves the problem of modeling heterogeneous large-scale scenes in an end-to-end trainable manner without heuristic decomposition rules or separate training phases [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D point coordinates $\mathbf{x} \in \mathbb{R}^3$, viewing direction $\mathbf{d} \in \mathbb{R}^3$, and an appearance embedding vector $\mathbf{a}$ [S1].
*   **Outputs:** Density $\sigma \in \mathbb{R}$ and RGB color $\mathbf{c} \in \mathbb{R}^3$ [S1].

**Data Structures:**
1.  **Gating Network ($G$):** Implemented as a multi-resolution hash encoding following Instant-NGP defaults [S1]. It maps $\mathbf{x}$ to gate values $G(\mathbf{x})$ [S1].
2.  **Hash Experts ($E_i$):** A set of $N$ distinct hash experts [S1]. Each expert $E_i$ is a multi-resolution hash encoding with a specific resolution range [S1].
    *   **Heterogeneous Configuration:** $N=8$ experts [S1]. Minimum resolutions range logarithmically from 16 to 512; maximum resolutions range from 2048 to 16384 [S1].
    *   **Homogeneous Configuration (Baseline):** All experts use identical default Instant-NGP settings [S1].
3.  **Prediction Heads:** Small Multi-Layer Perceptrons (MLPs) for density and color [S1].
4.  **Hash Map Size:** For baseline comparisons (e.g., INGP), a foreground hash map size of $2^{22}$ entries is used [S1].

**Numbered Steps:**
1.  **Gating:** Compute gate values for input point $\mathbf{x}$ using the hash-based gating network $G$. Apply Softmax to obtain probabilities $G = \text{Softmax}(f_g)$ [S1].
2.  **Selection:** Perform a Top-1 operation to select the expert index $i = \arg\max(G)$ [S1].
3.  **Expert Encoding:** Encode $\mathbf{x}$ using the selected expert $E_i$ to get feature $E_i(\mathbf{x})$. The features are scaled by the gate value: $\hat{E}_i(\mathbf{x}) = G_i \cdot E_i(\mathbf{x})$ [S1]. This multiplication connects the gating network to the experts, allowing gradient back-propagation through the non-differentiable selection [S1].
4.  **Direction Encoding:** Compute spherical harmonics of the viewing direction: $\text{SH}_d = \text{SphericalHarmonics}(\mathbf{d})$ [S1].
5.  **Feature Concatenation:** Concatenate the expert features, direction encoding, and appearance embedding: $\mathbf{f}_{\text{final}} = [\hat{E}_i(\mathbf{x}), \text{SH}_d, \mathbf{a}]$ [S1].
6.  **Density Prediction:** Pass $\hat{E}_i(\mathbf{x})$ through a small MLP head to predict density $\sigma = \text{MLP}_{\text{density}}(\hat{E}_i(\mathbf{x}))$ [S1].
7.  **Color Prediction:** Pass $\hat{E}_i(\mathbf{x})$ through a small MLP head to predict color $\mathbf{c} = \text{MLP}_{\text{color}}(\hat{E}_i(\mathbf{x}))$ [S1]. *Note: The source explicitly defines the color head input as $\hat{E}_i(\mathbf{x})$, though $\mathbf{f}_{\text{final}}$ is constructed for view-dependent alignment [S1].*
8.  **Rendering:** Integrate samples along rays using volume rendering [S1].
9.  **Loss Calculation:** Compute rendering loss and gate balance loss [S1].

**Formulas:**
*   **Transmittance:** $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ [S1].
*   **Rendered Color:** $\hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i$ [S1].
*   **Rendering Loss:** $L_r = \sum_{\mathbf{r} \in \mathcal{R}} \|\hat{C}(\mathbf{r}) - C(\mathbf{r})\|^2$ [S1].
*   **Gate Balance Loss:** $L_b = \sum_n f_i g_i$ [S1]. (Where $f_i$ is the frequency of points routed to expert $i$ and $g_i$ is the gate value [G]).
*   **Overall Loss:** $L_o = L_r + \lambda L_b$ [S1].

**Parameters:**
*   **Number of Experts ($N$):** 8 [S1].
*   **Learning Rate:** $5 \times 10^{-4}$, exponentially decreasing [S1].
*   **Balance Loss Weight ($\lambda$):** $5 \times 10^{-4}$ [S1].
*   **Optimizer:** Adam [S1].
*   **Precision:** Half-precision (FP16) training and testing [S1].

**Edge Cases and Pitfalls:**
*   **Non-differentiable Selection:** The discrete Top-1 selection of experts is not differentiable. Gradients cannot back-propagate through it directly. The method addresses this by multiplying gate values to the expert outputs ($\hat{E}_i(\mathbf{x}) = G_i \cdot E_i(\mathbf{x})$), creating a continuous connection for gradient flow [S1].
*   **Memory/Compute Cost:** Using multiple gating networks increases memory and computation cost significantly. The method uses a single gating network to avoid this [S1].
*   **Hash Dispatching Efficiency:** Naive dispatching can impact training efficiency. The method integrates hash dispatching into the CUDA implementation of hash encoding to avoid extra memory allocation and reduce overhead [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class SwitchNeRFPlusPlus:
    def __init__(self, num_experts=8, hash_map_size=2**18, 
                 min_res_log_scale=4, max_res_log_scale=14):
        self.num_experts = num_experts
        self.lambda_balance = 5e-4
        self.lr = 5e-4
        
        # Gating Network: Multi-resolution hash encoding
        self.gate_hash = HashEncoding(num_levels=16, level_size=2, 
                                      base_resolution=16, 
                                      desired_resolution=hash_map_size)
        self.gate_mlp = nn.Sequential(
            nn.Linear(16 * 2, 64),
            nn.ReLU(),
            nn.Linear(64, num_experts)
        )
        
        # Heterogeneous Hash Experts
        self.experts = nn.ModuleList()
        for i in range(num_experts):
            min_res = 16 * (2 ** (i * 2))
            max_res = 2048 * (2 ** (i * 2))
            min_res = min(min_res, 512)
            max_res = min(max_res, 16384)
            expert_hash = HashEncoding(num_levels=16, level_size=2,
                                       base_resolution=min_res,
                                       desired_resolution=max_res)
            self.experts.append(expert_hash)
            
        # Prediction Heads
        self.density_head = nn.Sequential(
            nn.Linear(16 * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        self.color_head = nn.Sequential(
            nn.Linear(16 * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )
        
        self.appearance_embedding = nn.Embedding(100, 16)

    def forward(self, x, d, appearance_idx):
        # 1. Gating
        gate_features = self.gate_hash(x)
        gate_logits = self.gate_mlp(gate_features)
        gate_values = torch.softmax(gate_logits, dim=-1)
        
        # 2. Selection (Top-1)
        # Gradients flow through gate_values multiplication in training
        
        # 3. Expert Encoding
        expert_features_list = []
        for i in range(self.num_experts):
            e_feat = self.experts[i](x)
            expert_features_list.append(e_feat)
        all_expert_features = torch.stack(expert_features_list, dim=0)
        gate_values_expanded = gate_values.T.unsqueeze(-1)
        weighted_expert_features = all_expert_features * gate_values_expanded
        expert_feature = torch.sum(weighted_expert_features, dim=0)
        
        # 4. Direction Encoding
        sh_d = spherical_harmonics(d, degree=4)
        
        # 5. Concatenation
        ae = self.appearance_embedding(appearance_idx)
        f_final = torch.cat([expert_feature, sh_d, ae], dim=-1)
        
        # 6. Density Prediction
        sigma = self.density_head(expert_feature).squeeze(-1)
        
        # 7. Color Prediction
        color = self.color_head(expert_feature)
        
        return sigma, color, gate_values

    def compute_loss(self, sigma, color, gt_color, gate_values):
        rendering_loss = torch.mean((color - gt_color) ** 2)
        # Gate Balance Loss: Lb = sum_n f_i g_i
        balance_loss = torch.mean(gate_values, dim=0).sum()
        overall_loss = rendering_loss + self.lambda_balance * balance_loss
        return overall_loss

def spherical_harmonics(d, degree=4):
    d = d / torch.norm(d, dim=-1, keepdim=True)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    y00 = 0.282095
    y1m1 = 0.488603 * y
    y10 = 0.488603 * z
    y11 = 0.488603 * x
    y2m2 = 1.092548 * x * y
    y2m1 = 1.092548 * y * z
    y20 = 0.315392 * (3 * z**2 - 1)
    y21 = 1.092548 * x * z
    y22 = 0.546274 * (x**2 - y**2)
    y3m3 = 0.590044 * y * (x**2 - y**2)
    y3m2 = 2.890611 * x * y * z
    y3m1 = 0.457046 * y * (5 * z**2 - 1)
    y30 = 0.373177 * z * (5 * z**2 - 3)
    y31 = 0.457046 * x * (5 * z**2 - 1)
    y32 = 1.445306 * z * (x**2 - y**2)
    y33 = 0.590044 * x * (x**2 - 3 * y**2)
    y4m4 = 2.503343 * x * y * (x**2 - y**2)
    y4m3 = 1.770131 * y * z * (x**2 - y**2)
    y4m2 = 0.948472 * z * (x**2 - y**2)
    y4m1 = 0.669854 * y * (7 * z**2 - 1)
    y40 = 0.473143 * z * (7 * z**2 - 3)
    y41 = 0.669854 * x * (7 * z**2 - 3)
    y42 = 0.473143 * z * (x**2 - y**2)
    y43 = 0.669854 * y * (x**2 - 3 * y**2)
    y44 = 0.443033 * (x**4 - 6 * x**2 * y**2 + y**4)
    return torch.stack([y00, y1m1, y10, y11, y2m2, y2m1, y20, y21, y22,
                        y3m3, y3m2, y3m1, y30, y31, y32, y33,
                        y4m4, y4m3, y4m2, y4m1, y40, y41, y42, y43, y44], dim=-1)

class HashEncoding(nn.Module):
    def __init__(self, num_levels, level_size, base_resolution, desired_resolution):
        super().__init__()
        self.num_levels = num_levels
        self.level_size = level_size
        self.base_resolution = base_resolution
        self.desired_resolution = desired_resolution
        self.embeddings = nn.ParameterList([
            nn.Parameter(torch.randn(desired_resolution, level_size * 3))
            for _ in range(num_levels)
        ])
    def forward(self, x):
        features = []
        for i in range(self.num_levels):
            resolution = self.base_resolution * (2 ** (i * 2))
            x_scaled = x * resolution
            indices = (x_scaled * 1000).long() % self.desired_resolution
            emb = self.embeddings[i][indices]
            features.append(emb)
        return torch.cat(features, dim=-1)
```

## Operating characteristics
*   **Time Complexity:** Training is significantly faster than previous methods. Switch-NeRF++ achieves an 8x acceleration in training and 16x acceleration in rendering compared to Switch-NeRF [S1]. It trains in 5.5 hours for 50k steps, compared to 44 hours for Switch-NeRF (500k steps) and 30 hours for Mega-NeRF (500k steps) [S1].
*   **Memory Complexity:** The hash-based dispatching uses less GPU memory than MoE dispatching (2857M vs 2981M test memory, 8707M vs 10386M train memory) [S1].
*   **Measured Performance:** On the UrbanBIS scene (6.5 km², 13k images), Switch-NeRF++ achieved a PSNR of 20.76, compared to 19.58 for INGP [S1]. On the Mega-NeRF dataset, it outperforms Mega-NGP and 3D-GS in PSNR [S1].
*   **Scaling:** The method scales to very large scenes (>6.5 km²) [S1].
*   **Strengths:** End-to-end training, no heuristic decomposition, efficient hash-based gating and dispatching, heterogeneous representation for multi-scale details [S1].
*   **Limitations:** Requires careful tuning of hash map sizes and resolution ranges for heterogeneous experts. The non-differentiable selection requires the gate-value multiplication trick, which may affect convergence if not balanced properly [S1].

## Background
Switch-NeRF++ was introduced as an extension of Switch-NeRF [S1]. Switch-NeRF was the first large-scale NeRF framework to automatically learn scene decomposition in an end-to-end manner using a sparse network structure with a gating network and MLP experts [S1]. Switch-NeRF++ improves upon this by replacing the MLP gating network with a hash-based one and using heterogeneous hash experts to model scene heterogeneity [S1]. It was evaluated on datasets including Mega-NeRF, UrbanBIS, Block-NeRF, and MatrixCity [S1]. The method addresses the limitations of previous large-scale NeRF methods like Mega-NeRF and Block-NeRF, which use handcrafted decomposition rules and separate training phases [S1].

## Sources
[S1] Learning Heterogeneous Mixture of Scene Experts for Large-Scale Neural Radiance Fields., https://doi.org/10.1109/tpami.2025.3603305, fetched 2026-10-26

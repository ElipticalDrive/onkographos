# NeDF Intersection Network
Also called: Intersection Network, Neural Distance Field

## Overview
The NeDF Intersection Network is a multi-level classifier that predicts the signed distance parameter $\mu$ and a binary intersection indicator $\hat{\alpha}$ for a given ray $\mathbf{r}$, replacing direct regression to avoid depth discontinuity artifacts and floating artifacts at object edges [S1]. It differs from standard NeRF depth regression by discretizing the distance range into coarse and fine bins, enabling stable surface intersection estimation for fast NeRF composition [S1].

## How it works
**Inputs and Outputs**
* **Input:** An oriented ray $\mathbf{r}$, represented by a set of 16 points sampled along the ray within a specific local range [S1].
* **Output:** A tuple $(\hat{v}_c, \hat{v}_f, \hat{\alpha})$, where $\hat{v}_c \in \mathbb{R}^{N_c}$ and $\hat{v}_f \in \mathbb{R}^{N_f}$ are 1D vectors representing coarse- and fine-level target bins, and $\hat{\alpha}$ is a binary indicator for surface intersection [S1].

**Data Structures**
The network is an MLP with the following layout [S1]:
* **Head:** A single linear layer [S1].
* **Body:** 16 residual blocks [S1]. Each block consists of two fully connected layers followed by ReLU activation [S1].
* **Tail:** Two branches producing the outputs [S1].
* **Dimensions:** Exact input and hidden layer dimensions are not given in the sources [G].

**Parameters**
* **Classifier Resolution:** $N_c = 64$ (coarse bins), $N_f = 128$ (fine bins) [S1].
* **Distance Range:** $\mu \in [-l, l]$, centered at the tangency point $p_\perp$ [S1].
* **Optimizer:** Adam [S1].
* **Learning Rate:** $5 \times 10^{-4}$ [S1].
* **Batch Size:** 4,096 rays [S1].
* **Training Iterations:** 60,000 (60W) [S1].
* **Supervision Views:** 500 random views [S1].

**Numbered Steps**
1. Sample 16 points along the ray within a local range to form the input tensor [S1].
2. Pass the tensor through the MLP head, body, and tail to obtain raw logits for $\hat{\alpha}$, $\hat{v}_c$, and $\hat{v}_f$ [S1].
3. During inference, apply sigmoid to $\hat{\alpha}$ and softmax to $\hat{v}_c$ and $\hat{v}_f$ to obtain probabilities [S1].
4. Compute $\mu$ by taking the argmax of the bin probabilities, normalizing by bin counts, and applying scaling factors [S1].
5. Compute depth $D(\mathbf{r})$ using the ray origin and tangency point [S1].
6. During training, compute BCE loss against one-hot ground truth bins and mask [S1].

**Formulas**
The network maps the ray to the bin indicators:
$$ \mathcal{F}_\Phi : \mathbf{r} \mapsto (\hat{v}_c, \hat{v}_f, \hat{\alpha}) $$
where $\hat{v}_c \in \mathbb{R}^{N_c}$ and $\hat{v}_f \in \mathbb{R}^{N_f}$ [S1].

The distance parameter $\mu$ is calculated from the predicted bins as [S1]:
$$ \mu = \lambda_1 p_c(\hat{v}_c) + \lambda_2 p_f(\hat{v}_f) - l $$
where:
* $p_c(\hat{v}_c) = \text{argmax}(\hat{v}_c) / N_c$ [S1]
* $p_f(\hat{v}_f) = \text{argmax}(\hat{v}_f) / N_f$ [S1]
* $\lambda_1 = 2l$ [S1]
* $\lambda_2 = 2l / N_c$ [S1]

The depth $D(\mathbf{r})$ from the ray origin $\mathbf{o}$ to the intersection point is calculated as [S1]:
$$ D(\mathbf{r}) = |\mathbf{o} - \mathbf{p}_\perp| - \mu $$
where $\mathbf{p}_\perp$ is the tangency point of the ray to the object [S1].

**Ground Truth Generation**
Ground truth depth is measured from a pre-trained NeRF model using the render equation [S1]:
$$ D(\mathbf{r}) = \sum_{i=1}^N w_i (t_i \mathbf{d}) $$
where $w_i$ is the weight of the $i$-th sample, $t_i \in [t_n, t_f]$ are the near and far clip ranges, and $\mathbf{d}$ is the ray direction [S1]. This depth is converted to $\mu$ using the inverse of the depth formula for supervision [S1].

**Training Loss**
The total training loss uses Binary Cross-Entropy (BCE) to handle the non-differentiable argmax operation during training [S1]:
$$ \mathcal{L}_{NeDF} = \text{BCE}(\hat{v}_c, v_c) + \text{BCE}(\hat{v}_f, v_f) + 0.1 \times \text{BCE}(\hat{\alpha}, \alpha) $$
where $v_c$ and $v_f$ are one-hot vectors derived from the ground truth $\mu$ via the segment operator, and $\alpha$ is the ground truth intersection mask [S1].

**Pitfalls**
Direct regression of $\mu$ causes depth discontinuity issues and floating artifacts at edges [S1]. The multi-level classifier with BCE loss resolves this [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class NeDFIntersectionNetwork(nn.Module):
    def __init__(self, in_dim, hidden_dim, N_c=64, N_f=128, l=1.0):
        super().__init__()
        self.N_c = N_c
        self.N_f = N_f
        self.l = l
        # Exact input and hidden dimensions are not given in the sources [G]
        self.head = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(16)])
        self.alpha_head = nn.Linear(hidden_dim, 1)
        self.coarse_head = nn.Linear(hidden_dim, N_c)
        self.fine_head = nn.Linear(hidden_dim, N_f)

    def forward(self, ray_points):
        """ray_points: Tensor of shape (B, 16, 3)"""
        x = ray_points.view(ray_points.size(0), -1)
        x = F.relu(self.head(x))
        for block in self.blocks:
            x = block(x)
        alpha_logit = self.alpha_head(x)
        v_c_logit = self.coarse_head(x)
        v_f_logit = self.fine_head(x)
        alpha_hat = torch.sigmoid(alpha_logit)
        v_c_hat = F.softmax(v_c_logit, dim=-1)
        v_f_hat = F.softmax(v_f_logit, dim=-1)
        return v_c_hat, v_f_hat, alpha_hat

    def predict_mu(self, v_c_hat, v_f_hat):
        """Calculate mu from predicted bin probabilities during inference [S1]."""
        idx_c = torch.argmax(v_c_hat, dim=-1)
        idx_f = torch.argmax(v_f_hat, dim=-1)
        p_c = idx_c.float() / self.N_c
        p_f = idx_f.float() / self.N_f
        lambda_1 = 2 * self.l
        lambda_2 = 2 * self.l / self.N_c
        mu = lambda_1 * p_c + lambda_2 * p_f - self.l
        return mu

    def compute_loss(self, v_c_hat, v_f_hat, alpha_hat, v_c_gt, v_f_gt, alpha_gt):
        """Compute training loss [S1]."""
        loss_c = F.binary_cross_entropy(v_c_hat, v_c_gt)
        loss_f = F.binary_cross_entropy(v_f_hat, v_f_gt)
        loss_alpha = F.binary_cross_entropy(alpha_hat, alpha_gt)
        return loss_c + loss_f + 0.1 * loss_alpha

class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
    def forward(self, x):
        out = F.relu(self.fc1(x))
        out = self.fc2(out)
        return x + out
```

## Operating characteristics
* **Time Complexity:** Not given in the sources [S1].
* **Memory Complexity:** Not given in the sources [S1].
* **Measured Performance:** Trained on a single Nvidia A100 GPU [S1].
* **Strengths:** Avoids depth discontinuity issues and floating artifacts at edges that occur with direct regression [S1].
* **Limitations:** Requires a pre-trained NeRF model to generate supervision data (depth and masks) [S1].
* **When to use:** When fast NeRF composition is required and accurate surface intersection estimation is needed to avoid rendering artifacts [S1].

## Background
The NeDF Intersection Network was introduced in "A General Implicit Framework for Fast NeRF Composition and Rendering" (2024) [S1]. It addresses the issue of inaccurate depth estimation around edges in NeRF composition, which leads to floating artifacts [S1]. The method replaces direct regression of the distance parameter $\mu$ with a multi-level classifier supervised by a pre-trained NeRF [S1].

## Sources
[S1] A General Implicit Framework for Fast NeRF Composition and Rendering, https://doi.org/10.1609/aaai.v38i3.27952, fetched 2026-10-29

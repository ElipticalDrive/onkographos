# DONeRF

Also called: Depth Oracle Neural Radiance Fields, DONeRF Training Configuration, DONeRF training setup, Depth Oracle Network, DoNeRF

## Overview
DONeRF is a training configuration and architectural variant of Neural Radiance Fields (NeRF) that replaces standard uniform or hierarchical raymarching with a dual-network approach: a depth oracle network predicts sample locations, and a shading network renders the image using only those few samples [S4]. It solves the prohibitive computational cost of NeRF by drastically reducing the number of MLP evaluations per ray (from 256 to 2–16), enabling real-time rendering (20+ fps) on a single GPU [S4]. Unlike standard NeRF, which learns a continuous density field, DONeRF relies on a depth oracle that learns a classification task over discretized depth ranges, requiring ground truth depth maps for training [S1, unofficial][S4].

## How it works
DONeRF consists of two distinct neural networks trained sequentially: a depth oracle network and a shading network [S2]. The method operates within a "view cell," defined as a bounding box with a primary orientation and maximum viewing angle, capturing rays that originate within the box and stay within rotation limits [S4].

### Inputs and Outputs
*   **Inputs:** Camera pose (origin and direction), view direction $\mathbf{d} \in S^2$, and 3D positions $\mathbf{x} \in \mathbb{R}^3$ [S2, S4].
*   **Outputs:**
    *   Depth Oracle: Discretized depth classification probabilities [S4].
    *   Shading Network: RGB color $\mathbf{c} \in \mathbb{R}^3$ and volume density $\sigma \in \mathbb{R}^+$ [S2].
    *   Final Render: Pixel color $\hat{C}$ via volume rendering integration [G].

### Data Structures and Network Layouts

**1. Depth Oracle Network**
*   **Architecture:** 8-layer MLP [S2, S4].
*   **Hidden Units:** 256 per layer [S2, S4].
*   **Activation:** ReLU for hidden layers; linear for output [S2, S4].
*   **Input Encoding:** Positional encoding (PE) is applied to the shading network inputs [S2]. The depth oracle network explicitly does not use PE [S4].
*   **Input Vector:** Concatenation of view direction $\mathbf{d}$ and $I$ sample positions $\mathbf{x}_i$ along the ray [S4].
    *   The 3D positions are placed at the centers of discretized depth ranges [S4].
    *   The number of input positions $I$ is a hyperparameter (default $I=128$) [S4].
*   **Output:** Probabilities over $K$ discretized depth bins (classification task) [S4]. The depth bins are logarithmically spaced to match the shading network's sampling strategy [S4].

**2. Shading Network**
*   **Architecture:** 8-layer MLP [S2, S4].
*   **Hidden Units:** 256 per layer [S2, S4].
*   **Activation:** ReLU for hidden layers; linear for output [S2, S4].
*   **Input Processing:**
    *   $\gamma(\mathbf{x})$: 63-dimensional positional encoding vector from $\mathbf{x}$ [S2].
    *   $\gamma(\mathbf{d})$: 27-dimensional positional encoding vector from $\mathbf{d}$ [S2].
    *   $\gamma(\mathbf{x})$ is fed into the first layer [S2].
    *   $\gamma(\mathbf{d})$ is concatenated to the feature vector before the last layer [S2].
*   **Output:** $\mathbf{c} \in \mathbb{R}^3$ (RGB) and $\sigma \in \mathbb{R}^+$ (density) [S2].

### Numbered Steps

1.  **Ray Unification:** Transform ray origins and directions into a unified space relative to the view cell. This ensures that identical rays have identical depth values regardless of the camera's absolute position [S4].
2.  **Depth Oracle Inference:**
    *   Construct the input vector by concatenating $\mathbf{d}$ and $I$ sample positions $\mathbf{x}_i$ along the ray [S4].
    *   The positions $\mathbf{x}_i$ are centered in logarithmically spaced depth bins [S4].
    *   Pass the input through the Depth Oracle MLP to get classification probabilities over $K$ bins [S4].
    *   Select the top $N_s$ bins (samples) with the highest probabilities. $N_s$ is the number of samples per ray (e.g., 2, 4, 8, 16) [S4].
3.  **Space Warping:** Warp the selected sample positions from the unified space back to the original camera space. This warping aligns the samples with the high-frequency details in the foreground and background [S4].
4.  **Shading Network Query:**
    *   For each of the $N_s$ selected positions, query the Shading Network with $\mathbf{x}$ and $\mathbf{d}$ (using PE) to obtain $\sigma$ and $\mathbf{c}$ [S2].
5.  **Volume Rendering:**
    *   Sort the $N_s$ samples along the ray direction to ensure correct ordering for integration [G].
    *   Compute the distance $\delta_i$ between adjacent samples along the ray direction [G].
    *   Calculate opacity $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ [G].
    *   Render the pixel color $\hat{C}$ using standard volume rendering integration:
        $$ \hat{C} = \sum_{i=1}^{N_s} T_i \alpha_i \mathbf{c}_i, \quad \text{where } T_i = \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    *   Add a background color $\mathbf{c}_b$ weighted by the remaining transparency $T_{N_s}$:
        $$ \hat{C} = \sum_{i=1}^{N_s} T_i \alpha_i \mathbf{c}_i + T_{N_s} \mathbf{c}_b $$

### Formulas

**Opacity Loss ($\text{loss}_O$):**
To prevent dark pixel artifacts caused by low sample counts failing to accumulate to full opacity for opaque surfaces, an opacity loss is applied [S4]:
$$
\text{loss}_O = 
\begin{cases} 
0, & \text{if } \sum_{i=1}^{X} \delta_i \geq 1 \\
\left( \left( \sum_{i=1}^{X} \delta_i \right) - 1 \right)^2, & \text{otherwise}
\end{cases}
$$
Where $X$ is the number of samples per ray [S4].

**Total Loss:**
$$ \text{loss} = \alpha \cdot \text{loss}_{\text{MSE}} + \beta \cdot \text{loss}_O $$
Where $\text{loss}_{\text{MSE}}$ is the Mean Squared Error between $\hat{C}$ and ground truth $C_{gt}$ [S4].

**# Run Metric:**
Used to measure efficiency relative to NeRF:
$$ \# \text{Run} = 1 + \frac{N_s}{N_p} $$
Where $N_s$ is the number of samples selected by the oracle, and $N_p$ is the number of grouped samples (in standard DONeRF, $N_p=1$) [S2].

### Parameters and Typical Values
*   **Network Depth/Width:** 8 hidden layers, 256 hidden units [S4].
*   **Samples per Ray ($N_s$):** 2, 4, 8, or 16. DONeRF-4 is a common configuration [S4].
*   **Input Positions ($I$):** 128 [S4].
*   **Filter Sizes:** Neighborhood filter $K=5$, Depth smoothing filter $Z=5$ [S4].
*   **Optimizer:** Adam [KB15].
*   **Learning Rate:** 0.0005 [S4].
*   **Batch Size:** 4096 samples per iteration [S4].
*   **Loss Weights:** $\alpha = 1.0$ (MSE), $\beta = 10.0$ (Opacity) [S4].
*   **Training Iterations:** 300,000 iterations for the oracle, followed by 300,000 iterations for the shading network [S4].

### Edge Cases and Pitfalls
*   **Dark Pixel Artifacts:** At low sample counts, rays may not accumulate to opacity 1, causing darkening. Remedied by the opacity loss term [S4].
*   **Cheating:** Shading networks with low sample counts may "cheat" by relying on opacity outputs to mix background color. The opacity loss mitigates this [S4].
*   **Reflective/Transparent Surfaces:** Low sample counts and single depth estimates are insufficient for perfect replication of view-dependent phenomena like mirrors or refractive water [S4].
*   **No Ground Truth Depth:** If GT depth is unavailable, a dense NeRF (12 layers, 512 units, 128 samples) is trained first to extract depth maps, which are then used to train the DONeRF oracle. This results in ~1 dB PSNR loss [S4].
*   **Background Noise:** NeRF may output high-frequency depth values in the background, creating zero-contribution samples. Background detection during oracle training is suggested as a fix [S4].
*   **End-to-End Trainability:** The architecture is not end-to-end trainable; the oracle must be trained first [S3].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def positional_encoding(x, num_frequencies=10, include_input=True):
    """Standard positional encoding for NeRF [G]."""
    if include_input:
        x = x.unsqueeze(-1)
        scales = torch.tensor([2**i for i in range(num_frequencies)], dtype=x.dtype, device=x.device)
        pe = torch.cat([x, torch.sin(x * scales), torch.cos(x * scales)], dim=-1)
        return pe.view(x.shape[0], -1)
    return x

class DepthOracle(nn.Module):
    def __init__(self, num_bins=32, num_input_positions=128):
        super().__init__()
        self.num_input_positions = num_input_positions
        # 8 hidden layers, 256 units, ReLU [S2, S4]
        self.layers = nn.ModuleList([nn.Linear(6, 256) for _ in range(8)])
        self.output_layer = nn.Linear(256, num_bins)

    def forward(self, ray_directions, depth_bins_centers):
        """
        ray_directions: (B, 3)
        depth_bins_centers: (B, num_input_positions, 3)
        Returns: (B, num_bins) probabilities
        """
        # Concatenate direction and positions [S4]
        d_expanded = ray_directions.unsqueeze(1).expand(-1, self.num_input_positions, -1)
        inputs = torch.cat([d_expanded, depth_bins_centers], dim=-1) # (B, I, 6)
        x = inputs
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < 7:
                x = F.relu(x)
        logits = self.output_layer(x) # (B, I, num_bins)
        # Aggregate over input positions to get ray-level probabilities [S4]
        probs = F.softmax(logits.mean(dim=1), dim=-1)
        return probs

class ShadingNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # 8 hidden layers, 256 units [S2, S4]
        self.layers = nn.ModuleList([nn.Linear(63, 256)])
        for _ in range(7):
            self.layers.append(nn.Linear(256, 256))
        self.output_layer = nn.Linear(256 + 27, 4) # 3 RGB + 1 sigma

    def forward(self, x, d):
        """
        x: (B, 3)
        d: (B, 3)
        Returns: (B, 3) RGB, (B, 1) sigma
        """
        gamma_x = positional_encoding(x, num_frequencies=10, include_input=True) # 63 dim
        gamma_d = positional_encoding(d, num_frequencies=3, include_input=True) # 27 dim
        h = gamma_x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < 7:
                h = F.relu(h)
        # Concatenate gamma(d) before last layer [S2]
        h = torch.cat([h, gamma_d], dim=-1)
        out = self.output_layer(h)
        return out[:, :3], out[:, 3:4]

def volume_render(sigma, color, delta):
    """
    sigma: (B, N) or (N,)
    color: (B, N, 3) or (N, 3)
    delta: (B, N) or (N,)
    Returns: (B, 3) or (3,) color, (B, 1) or (1,) opacity
    """
    alpha = 1.0 - torch.exp(-sigma * delta)
    T = torch.cumprod(1.0 - alpha + 1e-10, dim=-1)
    T = torch.cat([torch.ones_like(T[..., :1]), T[..., :-1]], dim=-1)
    weights = alpha * T
    color_rendered = torch.sum(weights.unsqueeze(-1) * color, dim=-2)
    opacity = torch.sum(weights, dim=-1, keepdim=True)
    return color_rendered, opacity

def train_step(oracle, shading, ray_origins, ray_directions, gt_color, depth_bins_centers):
    # 1. Oracle Forward
    oracle_probs = oracle(ray_directions, depth_bins_centers)

    # 2. Sample Selection (Top N_s bins) [S4]
    N_s = 4
    top_bins = torch.topk(oracle_probs, N_s, dim=-1).indices # (B, N_s)

    # 3. Get Sample Positions from Bins
    # Map bin indices back to 3D positions along the ray [S4]
    sample_positions = depth_bins_centers[:, top_bins, :] # (B, N_s, 3)

    # 4. Sort samples along the ray direction for correct volume rendering [G]
    dot_products = torch.sum(sample_positions * ray_directions.unsqueeze(1), dim=-1)
    sorted_indices = torch.argsort(dot_products, dim=1)
    sample_positions = torch.gather(sample_positions, 1, sorted_indices.unsqueeze(-1).expand_as(sample_positions))

    # 5. Shading Forward
    rgb_samples, sigma_samples = shading(sample_positions, ray_directions)

    # 6. Volume Render
    # Compute distance delta between adjacent samples along the ray direction [G]
    deltas = torch.sum((sample_positions[:, 1:, :] - sample_positions[:, :-1, :]) * ray_directions.unsqueeze(1), dim=-1)
    deltas = torch.cat([deltas, deltas[:, -1:]], dim=1)
    rendered_color, opacity = volume_render(sigma_samples, rgb_samples, deltas)

    # 7. Loss Calculation
    mse_loss = F.mse_loss(rendered_color, gt_color)

    # Opacity Loss [S4]
    sum_deltas = torch.sum(deltas, dim=1, keepdim=True)
    opacity_loss = torch.where(
        sum_deltas >= 1.0,
        torch.zeros_like(sum_deltas),
        (sum_deltas - 1.0)**2
    )
    opacity_loss = torch.mean(opacity_loss)

    total_loss = 1.0 * mse_loss + 10.0 * opacity_loss
    return total_loss
```

## Subtopics

### [DONeRF* (360-degree variant)](8834-donerf-360-degree-variant.md)
DONeRF* is a re-implementation of the DONeRF method adapted for 360-degree scenes. It omits the logarithmic sampling and warping techniques used in the original forward-facing implementation. It differs from standard NeRF by using a discrete classification-based volume representation derived from ground truth depth maps, rather than continuous density fields.

## Operating characteristics
*   **Time Complexity:** Inference cost is reduced by up to 48x compared to NeRF [S4]. DONeRF requires approximately 4.35 MFLOP per pixel [S4].
*   **Memory Complexity:** Compact. Uses only two MLPs (approx. 4 MB total), similar to NeRF [S4]. Does not require explicit caching or acceleration structures like NSVF [S4].
*   **Performance:** Renders at 22 ms per frame on a single GPU (NVIDIA RTX 3090) at 400x400 pixels resolution [S4]. At 800x800 with 2 samples/ray, total time is 51.3 ms (~20 fps) [S4].
*   **Quality:** Achieves an average PSNR of 31.14 dB compared to NeRF's 30.52 dB [S4]. At 16 samples, DONeRF can achieve up to 7 dB higher PSNR than NeRF [S4].
*   **Strengths:** Real-time rendering capability, high quality for forward-facing scenes, compact memory footprint, no need for complex acceleration structures [S4].
*   **Limitations:** Requires ground truth depth maps for optimal training (though no-GT variant exists with quality loss) [S4]. Struggles with reflective/transparent surfaces [S4]. Not end-to-end trainable [S3]. Performance scales linearly with the number of samples per ray [S4].

## Background
DONeRF was introduced by Nüchter et al. in 2021 [S4]. It was developed to address the computational bottleneck of NeRF, which requires dozens of petaFLOPS for high-quality rendering, making it unsuitable for real-time applications like games or VR [S4]. The method builds on the concept of depth supervision in NeRF [S1, unofficial] but introduces a dedicated depth oracle network to guide sampling, enabling interactive rendering rates [S4].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] MIMO-NeRF: Fast Neural Rendering with Multi-input Multi-output Neural Radiance Fields, https://arxiv.org/abs/2310.01821v1, fetched 2026-10-26
[S3] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S4] DONeRF: Towards Real‐Time Rendering of Compact Neural Radiance Fields using Depth Oracle Networks, https://doi.org/10.1111/cgf.14340, fetched 2026-10-26

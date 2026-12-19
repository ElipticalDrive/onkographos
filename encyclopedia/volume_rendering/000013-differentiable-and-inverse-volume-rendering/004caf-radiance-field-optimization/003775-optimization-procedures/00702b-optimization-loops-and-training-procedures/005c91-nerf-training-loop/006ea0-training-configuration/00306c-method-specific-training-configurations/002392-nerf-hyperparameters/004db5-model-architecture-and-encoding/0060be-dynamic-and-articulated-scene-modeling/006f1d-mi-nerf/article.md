# MI-NeRF

Also called: Multi-Identity NeRF

## Overview
MI-NeRF is a dynamic neural radiance field method that models complex non-rigid facial motion for multiple identities using only monocular videos of arbitrary length [S1, unofficial]. It solves the problem of expensive per-identity optimization in dynamic NeRFs by learning a single unified implicit representation $F_\Theta$ conditioned on identity, expression, latent codes, position, and view direction [S1, unofficial]. Unlike previous generic NeRF models that require static settings and multiple input views during training, MI-NeRF works for monocular videos captured in the wild, reducing total training time by up to 90% compared to standard single-identity NeRFs [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Monocular RGB video frames of multiple subjects; extracted head pose $P \in \mathbb{R}^{4 \times 4}$ and expression parameters $\mathbf{e} \in \mathbb{R}^{79}$ per frame; randomly initialized identity code $\mathbf{i} \in \mathbb{R}^{79}$ per video; randomly initialized latent code $\mathbf{l} \in \mathbb{R}^{32}$ per frame [S1, unofficial].
*   **Outputs:** Rendered RGB image frames for novel viewpoints and expressions [S1, unofficial].

**Data Structures:**
*   **Identity Code ($\mathbf{i}$):** Vector of size 79. Randomly initialized per video. Captures time-invariant identity information [S1, unofficial].
*   **Latent Code ($\mathbf{l}$):** Vector of size 32. Randomly initialized per frame per video. Captures time-varying information such as appearance and illumination variations independent of facial expressions [S1, unofficial].
*   **Expression Parameters ($\mathbf{e}$):** Vector of size 79. Extracted via 3DMM fitting. Based on learned axes from Guo et al. (2018b), using the Basel Face Model for shape/texture and FaceWarehouse for expression [S1, unofficial].
*   **Head Pose ($P$):** $4 \times 4$ matrix composed of rotation $R \in \mathbb{R}^{3 \times 3}$ and translation $t \in \mathbb{R}^{3 \times 1}$. Used to transform sampled 3D points to canonical space [S1, unofficial].
*   **Network Parameters ($\Theta$):** Weights of the MLP [S1, unofficial].

**Numbered Steps:**
1.  **Preprocessing:** For each video frame, segment the head from the background using an automatic parsing method [S1, unofficial]. Fit a 3DMM to extract head pose $P$ and expression parameters $\mathbf{e}$ by minimizing an objective function with photo-consistency and landmark terms [S1, unofficial].
2.  **Initialization:** Randomly initialize one identity code $\mathbf{i} \in \mathbb{R}^{79}$ per video and one latent code $\mathbf{l} \in \mathbb{R}^{32}$ per frame per video [S1, unofficial].
3.  **Ray Sampling:** March camera rays through the scene and sample 3D points $\mathbf{x}$ along each ray [S1, unofficial].
4.  **Coordinate Transformation:** Transform the sampled 3D points $\mathbf{x}$ to the canonical space using the extracted head pose $P = [R; t]$ [S1, unofficial].
5.  **Interaction Module:** Compute the interaction between expression $\mathbf{e}$ and identity $\mathbf{i}$ using a multiplicative module $M(\mathbf{e}, \mathbf{i})$ (e.g., Hadamard product) to approximate non-linear interactions [S1, unofficial].
6.  **NeRF Prediction:** Pass the transformed point $\mathbf{x}$, view direction $\mathbf{v}$, interaction output $M(\mathbf{e}, \mathbf{i})$, and latent code $\mathbf{l}$ into the MLP $F_\Theta$ to predict color $\mathbf{c}$ and density $\sigma$ [S1, unofficial].
7.  **Volumetric Rendering:** Accumulate colors and densities along the ray using the volume rendering integral to produce the final pixel color [S1, unofficial].
8.  **Optimization:** Minimize the loss function $\mathcal{L}$ using hierarchical sampling (coarse and fine models) [S1, unofficial].

**Formulas:**
The network function is defined as:
$$F_\Theta : (M(\mathbf{e}, \mathbf{i}), \mathbf{l}, \mathbf{x}, \mathbf{v}) \rightarrow (\mathbf{c}, \sigma)$$
where $M$ can be replaced by $H$ (another interaction module) [S1, unofficial].

The rendered color $C(\mathbf{r}; \Theta)$ for a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{v}$ is:
$$C(\mathbf{r}; \Theta) = \int_{t_n}^{t_f} \sigma(\mathbf{r}(t)) \mathbf{c}(\mathbf{r}(t), \mathbf{v}) T(t) dt$$
where $t_n$ and $t_f$ are near and far bounds, and $T(t) = \exp(-\int_{t_n}^t \sigma(\mathbf{r}(s)) ds)$ is the accumulated transmittance [S1, unofficial].

The total loss is:
$$\mathcal{L} = \mathcal{L}_c + \lambda_l \mathcal{L}_l + \lambda_i \mathcal{L}_i$$
where:
*   $\mathcal{L}_c = \sum_r \| \hat{C}(\mathbf{r}; \Theta) - C(\mathbf{r}) \|_2^2$ is the photo-consistency loss [S1, unofficial].
*   $\mathcal{L}_l = \|\mathbf{l}\|_2$ is the latent code regularization [S1, unofficial].
*   $\mathcal{L}_i = \|\mathbf{i}\|_2$ is the identity code regularization [S1, unofficial].
*   $\lambda_l = 0.01$ and $\lambda_i = 10^{-4}$ [S1, unofficial].

**Parameters:**
*   **MLP Architecture:** 8 linear layers, hidden size 256, ReLU activations, with separate branches for $\mathbf{c}$ and $\sigma$ [S1, unofficial].
*   **Positional Encoding:** 10 frequencies for position $\mathbf{x}$, 4 frequencies for view direction $\mathbf{v}$ [S1, unofficial].
*   **Optimizer:** Adam, learning rate $5 \times 10^{-4}$ decaying exponentially to $5 \times 10^{-5}$ [S1, unofficial].
*   **Personalization:** Fine-tuning with a small learning rate of $10^{-5}$ for a target identity given a short video [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

def positional_encoding(x, num_frequencies):
    """Standard NeRF positional encoding."""
    x = x.unsqueeze(-1)
    scales = torch.tensor([2**i for i in range(num_frequencies)], dtype=x.dtype, device=x.device)
    shaped = x * (2 * torch.pi * scales).reshape(1, 1, -1)
    pe = torch.cat([torch.sin(shaped), torch.cos(shaped)], dim=-1)
    return pe.view(x.shape[0], -1)

def transform_to_canonical(xyz, P):
    """Apply 4x4 pose matrix P=[R; t] to transform points to canonical space."""
    ones = torch.ones(xyz.shape[0], 1, device=xyz.device)
    xyz_h = torch.cat([xyz, ones], dim=-1)
    xyz_canonical_h = torch.matmul(xyz_h, P.T)
    return xyz_canonical_h[:, :3]

class MINeRF:
    def __init__(self, num_videos, num_frames_per_video, hidden_size=256):
        # Input dimensions: 30 (pos PE) + 12 (view PE) + 79 (interaction) + 32 (latent) = 153
        layers = []
        layers.append(nn.Linear(153, hidden_size))
        layers.append(nn.ReLU())
        for _ in range(6):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_size, 4)) # 3 for color, 1 for density
        self.net = nn.Sequential(*layers)
        
        self.identity_codes = nn.Parameter(torch.randn(num_videos, 79))
        self.latent_codes = nn.Parameter(torch.randn(num_videos, num_frames_per_video, 32))
        
        self.optimizer = optim.Adam(self.net.parameters(), lr=5e-4)
        self.lr_scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.99)

    def forward(self, x, v, e, i, l):
        interaction = e * i.unsqueeze(0)
        x_pe = positional_encoding(x, 10)
        v_pe = positional_encoding(v, 4)
        input_tensor = torch.cat([x_pe, v_pe, interaction, l], dim=-1)
        out = self.net(input_tensor)
        return out[:, :3], out[:, 3]

    def render_ray(self, ray_o, ray_d, t_n, t_f, num_samples, e, i, l, P):
        t_vals = torch.linspace(t_n, t_f, num_samples)
        xyz = ray_o.unsqueeze(1) + ray_d.unsqueeze(1) * t_vals.unsqueeze(0)
        xyz_canonical = transform_to_canonical(xyz.reshape(-1, 3), P).reshape(xyz.shape)
        v = ray_d / torch.norm(ray_d, dim=-1, keepdim=True)
        c, sigma = self.forward(xyz_canonical, v, e, i, l)
        
        deltas = t_vals[1:] - t_vals[:-1]
        alpha = 1.0 - torch.exp(-sigma * deltas)
        transmittance = torch.cat([torch.ones_like(alpha[:, :1]), torch.cumprod(1.0 - alpha, dim=-1)[:, :-1]], dim=-1)
        weights = alpha * transmittance
        color = torch.sum(weights.unsqueeze(-1) * c, dim=-2)
        return color

    def train_step(self, batch):
        images = batch['images']
        poses = batch['poses']
        expressions = batch['expressions']
        video_indices = batch['video_indices']
        frame_indices = batch['frame_indices']
        
        self.optimizer.zero_grad()
        rendered_colors = []
        for i in range(len(images)):
            i_code = self.identity_codes[video_indices[i]]
            l_code = self.latent_codes[video_indices[i], frame_indices[i]]
            e = expressions[i]
            c_rendered = self.render_ray(batch['ray_o'][i], batch['ray_d'][i], 
                                         batch['t_n'][i], batch['t_f'][i], 
                                         batch['num_samples'], e, i_code, l_code, poses[i])
            rendered_colors.append(c_rendered)
            
        rendered_colors = torch.stack(rendered_colors)
        l_c = torch.mean((rendered_colors - images) ** 2)
        l_l = torch.mean(torch.norm(self.latent_codes, dim=-1))
        l_i = torch.mean(torch.norm(self.identity_codes, dim=-1))
        loss = l_c + 0.01 * l_l + 1e-4 * l_i
        loss.backward()
        self.optimizer.step()
        self.lr_scheduler.step()
        return loss.item()
```

**Edge Cases and Pitfalls:**
*   **Boundaries:** The near and far bounds $t_n$ and $t_f$ must be set appropriately for the scene scale [S1, unofficial].
*   **Degenerate Input:** The method relies on accurate 3DMM fitting and automatic head segmentation [S1, unofficial]. Poor segmentation or failed 3DMM fitting can lead to incorrect canonical transformations and poor rendering [S1, unofficial].

## Subtopics

### Personalization
A procedure to fine-tune the network for a specific target identity using a short video, improving visual quality for details like wrinkles [S1, unofficial].

### Expression Transfer
The ability to synthesize novel expressions for any input identity, leveraging information from multiple identities [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training time is reduced by up to 90% compared to training multiple single-identity NeRFs, leading to a sublinear cost curve with respect to the number of identities [S1, unofficial].
*   **Memory Complexity:** Requires storing identity codes (79 dims) per video and latent codes (32 dims) per frame. The MLP size is fixed (8 layers, 256 hidden) [S1, unofficial].
*   **Strengths:** Works with monocular videos of arbitrary length; reduces training time significantly; robust to novel expressions; allows personalization with short videos [S1, unofficial].
*   **Limitations:** Requires 3DMM fitting for each frame; relies on automatic head segmentation; performance may degrade with very poor quality input videos [S1, unofficial].
*   **When to Use:** When training dynamic NeRFs for multiple identities from monocular videos is required, and computational resources are limited [S1, unofficial].
*   **When Not to Use:** When multi-view stereo data is available and higher fidelity per-identity models are needed without the constraint of a unified model [S1, unofficial].

## Background
MI-NeRF was introduced in 2024 [S1, unofficial]. It builds on the principles of dynamic NeRFs and 3DMMs, specifically leveraging the Hadamard product for multiplicative interactions between identity and expression [S1, unofficial]. The method addresses the limitations of previous generic NeRF models that required static settings and multiple input views [S1, unofficial].

## Sources
[S1] MI-NeRF: Learning a Single Face NeRF from Multiple Identities, https://arxiv.org/abs/2403.19920v2, fetched 2026-10-26 (unofficial)

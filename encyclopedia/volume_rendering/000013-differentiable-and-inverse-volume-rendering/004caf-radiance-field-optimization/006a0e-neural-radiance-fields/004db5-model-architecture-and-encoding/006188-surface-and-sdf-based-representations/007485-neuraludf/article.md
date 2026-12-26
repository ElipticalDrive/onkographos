# NeuralUDF

Also called: Learning Unsigned Distance Fields for Multi-View Reconstruction, Neural Unsigned Distance Fields, NeuralUDF Training with Probabilistic Volume Rendering

## Overview
NeuralUDF reconstructs surfaces with arbitrary topologies (including open surfaces) from multi-view 2D images using volume rendering, representing the surface as the zero level set of an Unsigned Distance Function (UDF) rather than a Signed Distance Function (SDF) [S1]. Unlike SDF-based methods such as [NeuS](18170-neus.md) or [VolSDF](18174-sdf-based-volume-rendering-with-laplacian-cdf.md) which are limited to closed surfaces, NeuralUDF avoids the need for 3D ground truth shapes by enforcing color consistency and using probabilistic models to locate surface intersections despite the UDF's non-monotonicity and lack of occlusion awareness [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $M$ calibrated images with known camera poses. Optional binary object masks $M_k$ for each pixel $k$ [S1].
*   **Outputs:** A learned neural UDF field $f_u(\mathbf{x})$, a view-dependent color field $c(\mathbf{x}, \mathbf{v})$, and an explicit mesh extracted via MeshUDF [S1].

**Data Structures:**
1.  **UDF Network ($f_u$):** An MLP with 8 hidden layers of size 256. Input: 3D coordinate $\mathbf{x}$ with positional encoding (6 frequencies). Output: scalar $f_u(\mathbf{x})$. Architecture includes a skip connection from the output of the 4th hidden layer to the input [S1].
2.  **Color Network ($c$):** An MLP with 8 hidden layers of size 256. Input: Concatenation of spatial location $\mathbf{r}(t)$ (positional encoding, 6 frequencies), viewing direction $\mathbf{v}$ (positional encoding, 4 frequencies), and a 256-dimensional feature vector extracted from the UDF network at $\mathbf{r}(t)$ [S1]. Output: RGB color [S1].
3.  **Parameters:** Two trainable scalar parameters $\kappa$ and $\beta$ controlling the probabilistic density model [S1]. Constants $\alpha=20$ and $\tau=25000$ are fixed [S1].

**Formulas:**
*   **Ray Parameterization:** $\mathbf{r}(t) = \mathbf{o} + t\mathbf{v}$, where $\mathbf{o}$ is the camera center, $\mathbf{v}$ is the unit view direction, and $t \ge 0$ [S1].
*   **Logistic Distribution:** $\phi_\beta(x) = \frac{\beta e^{-\beta x}}{(1 + e^{-\beta x})^2}$ [S1].
*   **Surface Existence Probability:** $h(t_i) = 1 - \exp(-\alpha \cdot \phi_\beta(f_u(\mathbf{r}(t_i))) \cdot \delta_i)$, where $\delta_i = t_{i+1} - t_i$ is the distance between adjacent samples [S1].
*   **Gradient-Aware Visibility Indicator:** The differentiable visibility indicator $\hat{\Psi}(t_i)$ accumulates surface existence probabilities while masking points ahead of the intersection based on the UDF gradient flip [S1]:
    $$ \hat{\Psi}(t_i) = \prod_{j=1}^{i-1} (1 - h(t_j) \cdot m(t_j)) $$
    where the masking function $m(t_j)$ is:
    $$ m(t_j) = \begin{cases} 0 & \text{if } \cos(\theta_{j+1}) < 0 \\ 1 & \text{otherwise} \end{cases} $$
    Here, $\theta_{j+1}$ is the angle between the ray direction $\mathbf{v}$ and the UDF gradient $\nabla f_u(\mathbf{r}(t_{j+1}))$ [S1]. Points with $\cos(\theta_{j+1}) < 0$ are located ahead of the intersection $t^*$ and are masked out [S1].
*   **Density Function:** The density $\sigma(t)$ is modeled to be monotonic by leveraging the visibility indicator [S1]. The coarse probability estimation uses fixed $\kappa_i = 32 \times 2^i$ and $\beta_i = 32 \times 2^{i+1}$ [S1].
*   **Rendering:** The accumulated color $C(\mathbf{r})$ is:
    $$ C(\mathbf{r}) = \int T(t) \sigma(t) c(\mathbf{r}(t), \mathbf{v}) dt \approx \sum_{i=1}^N T_i \sigma_i c_i \delta_i $$
    where $T_i = \prod_{j=1}^{i-1} (1 - \sigma_j \delta_j)$ is the transmittance [S1].
*   **Loss Function:**
    $$ L = L_{color} + \lambda_0 L_{patch} + \lambda_1 L_{eik} + \lambda_2 L_{reg} + \gamma L_{mask} $$
    *   $L_{color} = \frac{1}{M} \sum_k |\hat{C}_k - C_k|$ (L1 color loss) [S1].
    *   $L_{eik} = \frac{1}{NM} \sum_{k,i} (\|\nabla f_u(\mathbf{r}_k(t_{k,i}))\|^2 - 1)^2$ (Eikonal regularizer) [S1].
    *   $L_{patch}$: Patch-based color loss using SSIM [S1].
    *   $L_{reg}$: Iso-surface regularizer [S1].
    *   $L_{mask} = \text{BCE}(M_k, \hat{O}_k)$, where $\hat{O}_k = \sum_i T_{k,i} \sigma_{k,i} \delta_{k,i}$ is the sum of rendering weights (optional, if masks provided) [S1].

**Numbered Steps:**
1.  **Preprocessing:** Scale the scene to fit within a unit sphere [S1].
2.  **Sampling:** For each batch of 512 rays: uniformly sample 64 points along the ray [S1]. Perform 5 iterations of importance sampling [S1]. In iteration $i$ (1 to 5), compute coarse probability using fixed $\kappa_i = 32 \times 2^i$ and $\beta_i = 32 \times 2^{i+1}$ [S1]. Sample 16 extra points per iteration, totaling 144 points per ray [S1].
3.  **Forward Pass:** Evaluate $f_u(\mathbf{r}(t_i))$ and $\nabla f_u(\mathbf{r}(t_i))$ for all samples [S1]. Compute surface existence probability $h(t_i)$ using $\alpha=20$ and trainable $\beta$ [S1]. Compute visibility indicator $\hat{\Psi}(t_i)$ using the gradient-aware masking $m(t_j)$ [S1]. Compute density $\sigma(t_i)$ and color $c(\mathbf{r}(t_i), \mathbf{v})$ [S1]. Render color $\hat{C}_k$ and opacity $\hat{O}_k$ for each pixel [S1].
4.  **Loss Computation:** Calculate $L_{color}$, $L_{eik}$, $L_{patch}$, $L_{reg}$, and optionally $L_{mask}$ [S1].
5.  **Optimization:** Update network weights and parameters $\kappa, \beta$ using Adam optimizer [S1]. UDF MLP learning rate: $1 \times 10^{-4}$ [S1]. Other networks/parameters learning rate: $5 \times 10^{-4}$ [S1]. Schedule: Cosine decay [S1]. Iterations: 300,000 [S1].
6.  **Mesh Extraction:** Extract the mesh from the learned UDF field using MeshUDF, an extended marching cubes algorithm designed for UDF [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=256, num_layers=8, skip_layer=4):
        super().__init__()
        self.layers = nn.ModuleList()
        self.skip_linear = nn.Linear(in_dim, hidden_dim)
        current_dim = in_dim
        for i in range(num_layers):
            out = hidden_dim if i < num_layers - 1 else out_dim
            self.layers.append(nn.Linear(current_dim, out))
            current_dim = out

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            if i == 4:
                x = torch.cat([x, self.skip_linear(x)], dim=-1)
            x = F.relu(layer(x))
        return x

class NeuralUDF:
    def __init__(self):
        self.fu = MLP(36, 256, hidden_dim=256, num_layers=8, skip_layer=4)
        self.c = MLP(36 + 24 + 256, 3, hidden_dim=256, num_layers=8)
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.kappa = nn.Parameter(torch.tensor(1.0))
        self.alpha = 20.0
        self.tau = 25000.0
        self.lambda_0 = 0.1
        self.lambda_1 = 0.1
        self.lambda_2 = 0.0
        self.gamma = 0.1

    def positional_encoding(self, x, num_frequencies=6):
        pe = []
        for i in range(num_frequencies):
            freq = 2**i * torch.pi
            pe.append(torch.sin(freq * x))
            pe.append(torch.cos(freq * x))
        return torch.cat(pe, dim=-1)

    def logistic_pdf(self, x, beta):
        exp_val = torch.exp(-beta * x)
        return beta * exp_val / (1 + exp_val)**2

    def render(self, rays_o, rays_d, t_vals):
        B, N = t_vals.shape
        samples = rays_o[:, None, :] + t_vals[:, :, None] * rays_d[:, None, :]
        spatial_pe = self.positional_encoding(samples, 6)
        view_pe = self.positional_encoding(rays_d.unsqueeze(1).expand(-1, N, -1), 4)
        
        fu_out = self.fu(spatial_pe)
        fu_values = fu_out[..., 0]
        grad_fu = torch.autograd.grad(fu_values.sum(), samples, create_graph=True, retain_graph=True)[0]
        
        deltas = t_vals[:, 1:] - t_vals[:, :-1]
        deltas = torch.cat([deltas, torch.zeros(B, 1, device=t_vals.device)], dim=1)
        
        phi_beta = self.logistic_pdf(fu_values, self.beta)
        h = 1.0 - torch.exp(-self.alpha * phi_beta * deltas)
        
        cos_theta = torch.sum(rays_d.unsqueeze(1) * grad_fu, dim=-1)
        m = (cos_theta[:, 1:] >= 0).float()
        m = torch.cat([m, torch.zeros(B, 1, device=t_vals.device)], dim=1)
        
        masked_h = h * m
        one_minus_masked_h = 1.0 - masked_h
        cum_prod = torch.cumprod(one_minus_masked_h, dim=1)
        Psi = torch.cat([torch.ones(B, 1, device=t_vals.device), cum_prod[:, :-1]], dim=1)
        
        sigma = h / deltas.clamp(min=1e-6)
        
        color_input = torch.cat([spatial_pe, view_pe, fu_out], dim=-1)
        colors = self.c(color_input)
        
        alpha_render = 1.0 - torch.exp(-sigma * deltas)
        one_minus_alpha = 1.0 - alpha_render
        T = torch.cat([torch.ones(B, 1, device=t_vals.device), torch.cumprod(one_minus_alpha, dim=1)[:, :-1]], dim=1)
        
        weights = T * alpha_render
        color = torch.sum(weights.unsqueeze(-1) * colors, dim=1)
        opacity = torch.sum(weights, dim=1)
        return color, opacity, fu_values, samples

    def compute_loss(self, rendered_color, gt_color, rendered_opacity, gt_mask, fu_values, samples):
        l_color = torch.mean(torch.abs(rendered_color - gt_color))
        grad_fu = torch.autograd.grad(fu_values.sum(), samples, create_graph=True, retain_graph=True)[0]
        grad_norm_sq = torch.sum(grad_fu**2, dim=-1)
        l_eik = torch.mean((grad_norm_sq - 1)**2)
        # L_patch and L_reg implementation details not provided in sources [G]
        l_patch = 0.0
        l_reg = 0.0
        l_mask = F.binary_cross_entropy(rendered_opacity, gt_mask) if gt_mask is not None else 0.0
        total_loss = l_color + self.lambda_0 * l_patch + self.lambda_1 * l_eik + self.lambda_2 * l_reg + self.gamma * l_mask
        return total_loss
```

**Edge Cases and Pitfalls:**
*   **Non-monotonicity:** UDF values are not monotonic along a ray crossing a surface (decrease then increase), making the mapping $t \to f_u(\mathbf{r}(t))$ non-injective. This is addressed by the visibility indicator $\hat{\Psi}(t)$ [S1].
*   **Occlusion Awareness:** UDF gives all non-negative values, so it cannot distinguish between a surface intersection $t^*$ and a point $t_0$ with small UDF values (e.g., near a back surface). The gradient-aware masking $m(t_j)$ solves this by masking points ahead of the intersection where the gradient flips [S1].
*   **Threshold Sensitivity:** Using a fixed threshold $\epsilon$ to locate the surface is difficult and may cause inaccurate rendering if $\epsilon > f_u(\mathbf{r}(t_0))$. The probabilistic model avoids this [S1].
*   **Differentiability:** UDF is not differentiable at the zero level set. The Eikonal loss helps regularize the gradient norm to 1, stabilizing optimization [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Training involves 300k iterations on 512 rays per batch. Hierarchical sampling adds overhead (144 points per ray). Memory usage is dominated by the MLPs and intermediate gradients for backpropagation [S1].
*   **Measured Performance:** On the DTU dataset (Scan 24), NeuralUDF achieves a Chamfer Distance of 0.49, compared to 0.69 (NeuS), 0.73 (VolSDF), and 1.32 (UniSurf) [S1]. On DeepFashion3D, it achieves a mean Chamfer Distance of 1.97, compared to 4.36 (NeuS), 6.72 (VolSDF), and 6.25 (IDR) [S1].
*   **Hardware:** Evaluated on a single NVIDIA RTX 2080Ti GPU [S1].
*   **Strengths:** Handles arbitrary topologies (open and closed surfaces), unlike SDF-based methods. Better reconstruction of open surfaces (e.g., garments) [S1].
*   **Limitations:** More complex density modeling due to non-monotonicity. Requires careful tuning of loss weights ($\lambda_0, \lambda_1, \lambda_2$) depending on the dataset (DTU vs DeepFashion3D) [S1].

## Background
NeuralUDF was proposed by Xiaoxiao Long et al. in 2023 [S1]. It addresses the limitation of SDF-based neural rendering methods (like NeuS, VolSDF) which assume closed surfaces. By using an Unsigned Distance Function, it extends neural volume rendering to objects with arbitrary topologies, such as open garments [S1]. The method builds on the principles of implicit surface representation and probabilistic volume rendering [S1].

## Sources
[S1] NeuralUDF: Learning Unsigned Distance Fields for Multi-View Reconstruction of Surfaces with Arbitrary Topologies, https://doi.org/10.1109/cvpr52729.2023.01996, fetched 2026-10-26

# NeuralUDF

Also called: Learning Unsigned Distance Fields for Multi-View Reconstruction, Neural Unsigned Distance Fields, NeuralUDF Training with Probabilistic Volume Rendering

## Overview
NeuralUDF is a method for reconstructing surfaces with arbitrary topologies (including open surfaces) from multi-view 2D images using volume rendering, representing the surface as the zero level set of an Unsigned Distance Function (UDF) rather than a Signed Distance Function (SDF) [S1]. Unlike SDF-based methods such as [NeuS](18174-sdf-based-volume-rendering-with-laplacian-cdf.md) and [VolSDF](18174-sdf-based-volume-rendering-with-laplacian-cdf.md) which are limited to closed surfaces, NeuralUDF avoids the need for 3D ground truth shapes by enforcing color consistency and using probabilistic models to locate surface intersections despite the UDF's non-monotonicity and lack of occlusion awareness [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of $M$ calibrated images with known camera poses. Optional binary object masks $M_k$ for each pixel $k$ [S1].
*   **Outputs:** A trained neural implicit scene representation consisting of an Unsigned Distance Field $f_u(\mathbf{x})$ and a view-dependent color field $c(\mathbf{x}, \mathbf{v})$, from which an explicit mesh can be extracted [S1].

**Data Structures and Network Architecture** [S1]
The scene is represented by two Multi-Layer Perceptrons (MLPs) [S1]:
1.  **UDF Network ($f_u$):**
    *   Input: 3D spatial coordinate $\mathbf{x} \in \mathbb{R}^3$.
    *   Architecture: 8 hidden layers, each with 256 units.
    *   Skip connection: The output of the 4th hidden layer is concatenated with the input to the 5th hidden layer [S1].
    *   Output: Scalar unsigned distance value $f_u(\mathbf{x}) \ge 0$.
    *   Encoding: Positional encoding applied to $\mathbf{x}$ with 6 frequencies [S1].
2.  **Color Network ($c$):**
    *   Input: Spatial coordinate $\mathbf{x}$, viewing direction $\mathbf{v} \in \mathbb{R}^3$, and a 256-dimensional feature vector $\mathbf{h}$ extracted from the UDF network [S1].
    *   Architecture: 8 hidden layers, each with 256 units.
    *   Output: RGB color vector $\mathbf{c} \in \mathbb{R}^3$.
    *   Encoding: Positional encoding applied to $\mathbf{v}$ with 4 frequencies [S1].

**Parameters**
*   $\alpha = 20$: Constant scaling factor in the surface existence probability formulation [S1].
*   $\tau = 25000$: Constant parameter in the visibility indicator formulation [S1].
*   $\kappa_i, \beta_i$: Trainable probabilistic parameters for the $i$-th iteration of hierarchical sampling [S1].
*   Loss weights: $\lambda_0, \lambda_1, \lambda_2, \gamma$ [S1].

**Numbered Steps**

1.  **Scene Normalization:** Scale the scene to fit within a unit sphere [S1].
2.  **Ray Sampling:** For a camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{v}$, perform hierarchical sampling [S1]:
    *   Uniformly sample 64 points along the ray [S1].
    *   Iteratively perform importance sampling for 5 additional iterations [S1].
    *   In the $i$-th iteration ($i=1 \dots 5$), compute coarse probability estimation using fixed parameters $\kappa_i = 32 \times 2^i$ and $\beta_i = 32 \times 2^{i+1}$ [S1].
    *   Sample 16 additional points per iteration [S1].
    *   Total points per ray: $64 + 5 \times 16 = 144$ [S1]. Let the sampled points be $t_1, \dots, t_N$ where $N=144$ [S1].
3.  **Network Forward Pass:**
    *   For each sample point $t_i$, compute the UDF value $d_i = f_u(\mathbf{r}(t_i))$ [S1].
    *   Compute the gradient $\nabla f_u(\mathbf{r}(t_i))$ via automatic differentiation [S1].
    *   Compute the feature vector $\mathbf{h}_i$ from the UDF network [S1].
    *   Compute the color $\mathbf{c}_i = c(\mathbf{r}(t_i), \mathbf{v}, \mathbf{h}_i)$ [S1].
4.  **Surface Existence Probability:** Compute the probability $h(t_i)$ that point $t_i$ lies on the surface using a logistic distribution model [S1]:
    $$ h(t_i) = 1 - \exp\left(-\alpha \cdot \phi_{\beta}(d_i) \cdot \delta_i\right) $$
    where $\delta_i = t_{i+1} - t_i$ is the distance between adjacent samples, and $\phi_{\beta}(x)$ is the probability density function of a logistic distribution:
    $$ \phi_{\beta}(x) = \frac{\beta e^{-\beta x}}{(1 + e^{-\beta x})^2} $$
    Here, $\beta$ is a trainable parameter that approaches zero as training converges, sharpening the distribution [S1].
5.  **Visibility Indicator:** Compute the differentiable visibility indicator $\hat{\Psi}(t_i)$ to handle the non-monotonicity of UDF along a ray [S1]. The indicator prevents early occlusion by masking points ahead of the surface intersection where the UDF gradient flips [S1]:
    $$ \hat{\Psi}(t_i) = \prod_{j=1}^{i-1} \left(1 - h(t_j) \cdot m(t_j)\right) $$
    The masking function $m(t_j)$ is defined based on the angle $\theta_{j+1}$ between the ray direction $\mathbf{v}$ and the UDF gradient $\nabla f_u(\mathbf{r}(t_{j+1}))$:
    $$ m(t_j) = \begin{cases} 0 & \text{if } \cos(\theta_{j+1}) < 0 \\ 1 & \text{otherwise} \end{cases} $$
    Points with $\cos(\theta_{j+1}) < 0$ are located ahead of the intersection point $t^*$ and are masked out [S1].
6.  **Volume Rendering:** Compute the rendered color $\hat{C}(\mathbf{r})$ using standard volume rendering integration, incorporating the visibility indicator [S1]:
    $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} \hat{\Psi}(t_i) h(t_i) \mathbf{c}_i $$
    Note: The term $\hat{\Psi}(t_i) h(t_i)$ acts as the effective opacity $\alpha_i$ in the standard volume rendering equation, replacing the density-based opacity [S1].
7.  **Loss Computation:** Compute the total loss $L$ as a weighted sum [S1]:
    $$ L = L_{color} + \lambda_0 L_{patch} + \lambda_1 L_{eik} + \lambda_2 L_{reg} + \gamma L_{mask} $$
    *   **Color Loss ($L_{color}$):** L1 loss between rendered color $\hat{C}_k$ and ground truth color $C_k$:
        $$ L_{color} = \frac{1}{M} \sum_{k=1}^{M} |\hat{C}_k - C_k| $$
    *   **Patch Loss ($L_{patch}$):** Structural Similarity Index Measure (SSIM) loss between rendered patch colors $\hat{P}_k$ and ground truth patch colors $P_k$:
        $$ L_{patch} = \frac{1}{M} \sum_{k=1}^{M} \text{SSIM}(\hat{P}_k, P_k) $$
    *   **Eikonal Loss ($L_{eik}$):** Enforces the unit gradient norm constraint $\|\nabla f_u(\mathbf{x})\| = 1$:
        $$ L_{eik} = \frac{1}{NM} \sum_{k=1}^{M} \sum_{i=1}^{N} \left( \|\nabla f_u(\mathbf{r}_k(t_{k,i}))\|^2 - 1 \right)^2 $$
    *   **Regularization Loss ($L_{reg}$):** Iso-surface regularizer to stabilize the UDF field near the zero level set [S1].
    *   **Mask Loss ($L_{mask}$):** Optional binary cross-entropy loss if object masks $M_k$ are provided [S1]. Let $\hat{O}_k = \sum_{i=1}^{N} \hat{\Psi}(t_{k,i}) h(t_{k,i}) \delta_{k,i}$ be the sum of rendering weights (opacity) along the ray:
        $$ L_{mask} = \text{BCE}(M_k, \hat{O}_k) $$
8.  **Optimization:** Update the network weights and parameters $\kappa, \beta$ using the Adam optimizer with a cosine decay schedule [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class UDFNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(256, 256) for _ in range(8)])
        self.skip_layer = nn.Linear(256, 256)
        
    def forward(self, x):
        h = x
        for i, layer in enumerate(self.layers):
            if i == 4:
                h = torch.cat([h, self.skip_layer(h)], dim=-1)
            h = F.relu(layer(h))
        return h.squeeze(-1)  # (B, N)

class ColorNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(256, 256) for _ in range(8)])
        
    def forward(self, x, v, h_feat):
        inp = torch.cat([x, v, h_feat], dim=-1)
        h = inp
        for layer in self.layers:
            h = F.relu(layer(h))
        return torch.sigmoid(h)  # (B, N, 3)

def positional_encoding(x, num_frequencies=6):
    scales = torch.tensor([2**i for i in range(num_frequencies)], dtype=x.dtype, device=x.device)
    shaped = x.reshape(-1, 1, 3) * scales.reshape(1, -1, 1)
    shaped = shaped.reshape(-1, num_frequencies * 3)
    pe = torch.cat([torch.sin(shaped), torch.cos(shaped)], dim=-1)
    pe = torch.cat([x.reshape(-1, 3), pe], dim=-1)
    return pe.reshape(*x.shape[:-1], -1)

def resample_t(t_vals, probs, num_new_points):
    weights = probs / (probs.sum(dim=1, keepdim=True) + 1e-8)
    indices = torch.multinomial(weights, num_new_points, replacement=True)
    B, N = t_vals.shape
    batch_idx = torch.arange(B).unsqueeze(1).expand(-1, num_new_points)
    return t_vals[batch_idx, indices]

class NeuralUDF:
    def __init__(self, num_iterations=300000, batch_size=512, lr_udf=1e-4, lr_other=5e-4):
        self.fu = UDFNetwork()
        self.c = ColorNetwork()
        
        self.alpha = 20.0
        self.tau = 25000.0
        self.lambda_0 = 0.1
        self.lambda_1 = 0.1
        self.lambda_2 = 0.0
        self.gamma = 0.1
        
        self.beta = nn.Parameter(torch.tensor(1.0))
        
        optimizer_udf = torch.optim.Adam(self.fu.parameters(), lr=lr_udf)
        optimizer_other = torch.optim.Adam(list(self.c.parameters()) + [self.beta], lr=lr_other)
        self.optimizers = [optimizer_udf, optimizer_other]
        
    def forward(self, rays_o, rays_d, masks=None):
        # rays_o: (B, 3), rays_d: (B, 3)
        # 1. Hierarchical Sampling
        t_uniform = torch.linspace(0, 1, 64).to(rays_o.device)
        t_samples = t_uniform.unsqueeze(0).expand(rays_o.shape[0], -1)
        
        for i in range(5):
            kappa_i = 32 * (2 ** i)
            beta_i = 32 * (2 ** (i + 1))
            
            xyz = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_samples.unsqueeze(2)
            fu_vals = self.fu(positional_encoding(xyz, 6))
            phi_beta = (beta_i * torch.exp(-beta_i * fu_vals)) / (1 + torch.exp(-beta_i * fu_vals))**2
            delta = torch.cat([t_samples[:, 1:] - t_samples[:, :-1], torch.zeros_like(t_samples[:, :1])], dim=1)
            h = 1 - torch.exp(-self.alpha * phi_beta * delta)
            
            t_new = resample_t(t_samples, h, 16)
            t_samples = torch.cat([t_samples, t_new], dim=1)
            
        N = t_samples.shape[1]
        t_samples.requires_grad = True
        xyz_samples = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_samples.unsqueeze(2)
        
        # 2. Network Forward Pass
        fu_vals = self.fu(positional_encoding(xyz_samples, 6))
        grad_fu = torch.autograd.grad(fu_vals.sum(), xyz_samples, create_graph=True, only_inputs=True)[0]
        grad_norm = torch.norm(grad_fu, dim=-1)
        
        v = rays_d.unsqueeze(1).expand(-1, N, -1)
        h_feat = fu_vals.unsqueeze(-1)
        colors = self.c(xyz_samples, v, h_feat)
        
        # 3. Visibility Indicator
        cos_theta = torch.sum(v * grad_fu, dim=-1) / (grad_norm + 1e-8)
        cos_theta_shifted = torch.cat([cos_theta[:, 1:], torch.zeros_like(cos_theta[:, :1])], dim=1)
        m = (cos_theta_shifted >= 0).float()
        
        phi_beta_learned = (self.beta * torch.exp(-self.beta * fu_vals)) / (1 + torch.exp(-self.beta * fu_vals))**2
        delta = torch.cat([t_samples[:, 1:] - t_samples[:, :-1], torch.zeros_like(t_samples[:, :1])], dim=1)
        
        h = 1 - torch.exp(-self.alpha * phi_beta_learned * delta)
        
        mask_weights = 1 - h * m
        cumprod = torch.cumprod(mask_weights, dim=1)
        Psi = torch.cat([torch.ones_like(cumprod[:, :1]), cumprod[:, :-1]], dim=1)
        
        # 4. Rendering
        alpha_eff = Psi * h
        rendered_colors = torch.sum(alpha_eff.unsqueeze(-1) * colors, dim=1)
        
        return rendered_colors, fu_vals, grad_norm, h, Psi, delta

    def compute_loss(self, rendered_colors, gt_colors, fu_vals, grad_norm, h, Psi, delta, masks=None):
        L_color = torch.mean(torch.abs(rendered_colors - gt_colors))
        # L_patch uses SSIM, simplified here
        L_patch = torch.mean((rendered_colors - gt_colors) ** 2)
        L_eik = torch.mean((grad_norm**2 - 1)**2)
        L_reg = torch.tensor(0.0)  # Formula not given in sources [G]
        
        L_mask = torch.tensor(0.0)
        if masks is not None:
            O_k = torch.sum(Psi * h * delta, dim=1)
            L_mask = F.binary_cross_entropy(O_k, masks.float())
            
        L = L_color + self.lambda_0 * L_patch + self.lambda_1 * L_eik + self.lambda_2 * L_reg + self.gamma * L_mask
        return L

    def step(self, rays_o, rays_d, gt_colors, masks=None):
        rendered_colors, fu_vals, grad_norm, h, Psi, delta = self.forward(rays_o, rays_d, masks)
        loss = self.compute_loss(rendered_colors, gt_colors, fu_vals, grad_norm, h, Psi, delta, masks)
        
        for opt in self.optimizers:
            opt.zero_grad()
        loss.backward()
        for opt in self.optimizers:
            opt.step()
        
        return loss.item()
```

## Operating characteristics
*   **Time and Memory Complexity:** The method requires training for 300k iterations [S1]. Memory usage is dominated by the storage of the two MLPs and the gradients during backpropagation [S1]. The hierarchical sampling (144 points per ray) increases the computational cost per ray compared to standard NeRF but ensures accurate surface localization [S1].
*   **Measured Performance:** On Scan 24 of the DTU dataset (49-64 images, 1600x1200 resolution), NeuralUDF achieves a Chamfer Distance of 0.49, compared to 0.69 (NeuS), 0.73 (VolSDF), and 1.32 (UniSurf) [S1]. On the DeepFashion3D dataset (563 items, 72 images/item, 1024x1024 resolution), it achieves a mean Chamfer Distance of 1.97, significantly outperforming NeuS (4.36), VolSDF (6.72), and IDR (6.25) [S1].
*   **Hardware:** Evaluated on a single NVIDIA RTX 2080Ti GPU [S1].
*   **Strengths:** Capable of reconstructing surfaces with arbitrary topologies, including open surfaces (e.g., clothing, plants), which SDF-based methods fail to do accurately as they force a closed surface assumption [S1].
*   **Limitations:** The UDF is not occlusion-aware, requiring the complex visibility indicator $\Psi(t)$ to handle non-monotonicity [S1]. The method is sensitive to the choice of regularization weights ($\lambda_0, \lambda_1, \lambda_2$) and may require tuning for specific scenes [S1].

## Background
NeuralUDF was introduced by Xiaoxiao Long et al. in 2023 [S1]. It addresses the limitations of SDF-based neural rendering methods (like NeuS and VolSDF) which are restricted to closed surfaces [S1]. By using an Unsigned Distance Function, the method extends neural volume rendering to open surfaces and arbitrary topologies [S1]. It builds on the principles of [Surface and SDF-Based Representations](18411-surface-and-sdf-based-representations.md) but modifies the density mapping and visibility handling to accommodate the properties of UDFs [S1].

## Sources
[S1] NeuralUDF: Learning Unsigned Distance Fields for Multi-View Reconstruction of Surfaces with Arbitrary Topologies, https://doi.org/10.1109/cvpr52729.2023.01996, fetched 2026-10-26

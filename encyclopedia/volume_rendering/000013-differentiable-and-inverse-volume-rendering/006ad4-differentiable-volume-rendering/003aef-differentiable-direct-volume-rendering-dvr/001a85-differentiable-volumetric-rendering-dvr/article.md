# Differentiable Volumetric Rendering (DVR)

Also called: Differentiable Volume Rendering (DVR), Implicit Differentiation for Surface Depth Gradient

## Overview
Differentiable Volumetric Rendering (DVR) enables the training of implicit 3D shape and texture representations directly from 2D RGB images without requiring 3D ground truth supervision [S1, S4][S9, unofficial]. It solves the problem of differentiating through the rendering of an implicit surface by deriving analytic gradients for the surface depth using implicit differentiation [S3, unofficial][S6]. Unlike voxel-based differentiable rendering methods that require storing intermediate volumetric data for backpropagation, DVR computes gradients by evaluating the occupancy network only at the specific surface intersection point, resulting in a memory footprint independent of sampling accuracy [S4, S6][S9, unofficial]. It sets itself apart from sibling methods like [DiffDVR](1355-differentiable-direct-volume-rendering-diffdvr.md) by avoiding volume integration entirely, computing depth to the implicit surface directly rather than integrating emission-absorption along the ray [S3, unofficial][S4].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera origin $\mathbf{r}_0$, ray direction $\mathbf{w}$ (vector from $\mathbf{r}_0$ to pixel $\mathbf{u}$), network parameters $\theta$, latent embedding $\mathbf{z}$ (optional, for conditional generation), threshold $\tau$, sampling parameters $n, \Delta s, s_0$.
*   **Outputs:** Rendered color $\hat{\mathbf{I}}_\mathbf{u}$, gradients $\frac{\partial \mathcal{L}}{\partial \theta}$.

**Data Structures:**
*   **Occupancy Network $f_\theta$:** A neural network mapping $\mathbb{R}^3 \times \mathcal{Z} \rightarrow [0, 1]$. Input: 3D point $\mathbf{p}$ and latent code $\mathbf{z}$. Output: scalar occupancy probability.
*   **Texture Network $t_\theta$:** A neural network mapping $\mathbb{R}^3 \times \mathcal{Z} \rightarrow \mathbb{R}^3$. Input: 3D point $\mathbf{p}$ and latent code $\mathbf{z}$. Output: RGB color vector.
*   **Implementation:** $f_\theta$ and $t_\theta$ are typically implemented as a single neural network with two shallow heads sharing parameters [S4][S9, unofficial].

**Parameters:**
*   $\tau$: Isosurface threshold. Typical value: $0.5$ [S4][S9, unofficial]. Range: $[0, 1]$.
*   $n$: Number of equally-spaced samples on the ray. Starts at $16$, increases to $128$ during training [S4][S9, unofficial].
*   $\Delta s$: Step size for samples.
*   $s_0$: Start depth of the sampling interval.

**Algorithm:**

1.  **Ray Casting and Surface Intersection (Forward Pass):**
    For a pixel $\mathbf{u}$, define the ray $\mathbf{r}(d) = \mathbf{r}_0 + d\mathbf{w}$.
    Evaluate $f_\theta$ at $n$ equally-spaced points $\mathbf{p}_j^{\text{ray}} = \mathbf{r}(j\Delta s + s_0)$ for $j=1 \dots n$ [S4][S9, unofficial].
    Find the smallest index $j$ where the occupancy changes from free space to occupied:
    $$ j = \operatorname{argmin}_{j'} \left( f_\theta(\mathbf{p}_{j'+1}^{\text{ray}}) \geq \tau > f_\theta(\mathbf{p}_{j'}^{\text{ray}}) \right) $$
    [S4][S9, unofficial].
    Approximate the surface depth $\hat{d}$ using the iterative secant method on the interval $[j\Delta s + s_0, (j+1)\Delta s + s_0]$ [S4][S9, unofficial].
    Compute the surface point $\hat{\mathbf{p}} = \mathbf{r}(\hat{d})$ [S4].
    Compute the rendered color $\hat{\mathbf{I}}_\mathbf{u} = t_\theta(\hat{\mathbf{p}})$ [S4][S9, unofficial].

2.  **Gradient Computation (Backward Pass):**
    The loss $\mathcal{L}$ is typically photometric: $\mathcal{L} = \sum_\mathbf{u} \|\hat{\mathbf{I}}_\mathbf{u} - \mathbf{I}_\mathbf{u}\|$ [S4][S9, unofficial].
    The total gradient is $\frac{\partial \mathcal{L}}{\partial \theta} = \sum_\mathbf{u} \frac{\partial \mathcal{L}}{\partial \hat{\mathbf{I}}_\mathbf{u}} \cdot \frac{\partial \hat{\mathbf{I}}_\mathbf{u}}{\partial \theta}$ [S4][S9, unofficial].
    Using the chain rule on $\hat{\mathbf{I}}_\mathbf{u} = t_\theta(\hat{\mathbf{p}})$:
    $$ \frac{\partial \hat{\mathbf{I}}_\mathbf{u}}{\partial \theta} = \frac{\partial t_\theta(\hat{\mathbf{p}})}{\partial \theta} + \frac{\partial t_\theta(\hat{\mathbf{p}})}{\partial \hat{\mathbf{p}}} \cdot \frac{\partial \hat{\mathbf{p}}}{\partial \theta} $$
    [S4][S9, unofficial].
    Since $\hat{\mathbf{p}} = \mathbf{r}(\hat{d}) = \mathbf{r}_0 + \hat{d}\mathbf{w}$, the gradient of the point is:
    $$ \frac{\partial \hat{\mathbf{p}}}{\partial \theta} = \mathbf{w} \frac{\partial \hat{d}}{\partial \theta} $$
    [S4][S9, unofficial].
    The gradient of the depth $\hat{d}$ is derived via implicit differentiation of $f_\theta(\hat{\mathbf{p}}) = \tau$:
    $$ \frac{\partial \hat{d}}{\partial \theta} = - \left( \frac{\partial f_\theta(\hat{\mathbf{p}})}{\partial \hat{\mathbf{p}}} \cdot \mathbf{w} \right)^{-1} \frac{\partial f_\theta(\hat{\mathbf{p}})}{\partial \theta} $$
    [S4][S9, unofficial].
    To implement this efficiently with reverse-mode automatic differentiation, rewrite the term $\lambda \frac{\partial \hat{d}}{\partial \theta}$ (where $\lambda = \frac{\partial \mathcal{L}}{\partial \hat{d}}$ is the incoming gradient) as:
    $$ \mu \frac{\partial f_\theta(\hat{\mathbf{p}})}{\partial \theta} \quad \text{with} \quad \mu = - \left( \frac{\partial f_\theta(\hat{\mathbf{p}})}{\partial \hat{\mathbf{p}}} \cdot \mathbf{w} \right)^{-1} \lambda $$
    [S4][S9, unofficial].
    The backward pass is implemented by multiplying the incoming gradient $\lambda$ element-wise by the scalar factor $\mu$, and then backpropagating the result through the occupancy network $f_\theta(\hat{\mathbf{p}})$ [S4][S9, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class DVRRenderer:
    def __init__(self, network: nn.Module, tau: float = 0.5, n_samples: int = 16, 
                 s0: float = 0.0, ds: float = 1.0):
        """
        network: nn.Module containing f_theta (occupancy head) and t_theta (texture head).
        tau: Isosurface threshold.
        n_samples: Number of samples for coarse depth search.
        s0: Start depth.
        ds: Step size.
        """
        self.network = network
        self.tau = tau
        self.n_samples = n_samples
        self.s0 = s0
        self.ds = ds

    def forward(self, r0: torch.Tensor, w: torch.Tensor, z: torch.Tensor = None):
        """
        r0: Camera origin [B, 3]
        w: Ray directions [B, 3]
        z: Latent codes [B, D] (optional)
        Returns:
        I_hat: Rendered colors [B, 3]
        """
        # 1. Coarse sampling to find interval
        # p_j = r0 + (s0 + j*ds) * w
        # j ranges from 0 to n_samples-1
        j_indices = torch.arange(self.n_samples, device=r0.device).float()
        depths = self.s0 + j_indices * self.ds
        # Expand dimensions for broadcasting: [B, 1, 3] + [1, N, 1] * [B, N, 3]
        # Note: w is [B, 3]. We need to broadcast correctly.
        # p_j shape: [B, N, 3]
        p_j = r0.unsqueeze(1) + depths.unsqueeze(0).unsqueeze(-1) * w.unsqueeze(1)
        
        # Evaluate occupancy network
        # f_theta input: (points, z)
        if z is not None:
            # z shape [B, D]. Expand to [B, N, D]
            z_expanded = z.unsqueeze(1).expand(-1, self.n_samples, -1)
            f_vals = self.network.f_theta(p_j, z_expanded)
        else:
            f_vals = self.network.f_theta(p_j, None)
            
        # Find transition: f < tau -> f >= tau
        # mask[j] is True if f[j] < tau and f[j+1] >= tau
        # We look for the first j where this happens.
        # f_vals shape [B, N]
        inside = f_vals >= self.tau
        # Shifted inside to compare j and j+1
        # prev_inside: [B, N-1]
        prev_inside = inside[:, :-1]
        curr_inside = inside[:, 1:]
        
        # Transition occurs where prev is False and curr is True
        transition = (~prev_inside) & curr_inside
        
        # Find the first index of transition for each batch item
        # If no transition, default to last index or handle edge case
        # argmax returns first True if we invert logic, but here we want first True
        # torch.argmax on boolean tensor returns index of first True
        # If no True, returns 0. We need to handle "no intersection" case.
        # For simplicity, assume intersection exists.
        j_idx = torch.argmax(transition.float(), dim=1) # [B]
        
        # Refine depth using Secant method on interval [j, j+1]
        # Coarse depths for the interval
        d_left = self.s0 + j_idx.float() * self.ds
        d_right = d_left + self.ds
        
        # Evaluate f at boundaries
        # p_left = r0 + d_left * w
        p_left = r0 + d_left.unsqueeze(-1) * w
        p_right = r0 + d_right.unsqueeze(-1) * w
        
        if z is not None:
            z_left = z
            z_right = z
        else:
            z_left = None
            z_right = None
            
        f_left = self.network.f_theta(p_left, z_left)
        f_right = self.network.f_theta(p_right, z_right)
        
        # Secant method iteration (e.g., 5 iterations)
        d_curr = d_left
        f_curr = f_left
        for _ in range(5):
            # f(d) = 0. Secant: d_new = d_curr - f_curr * (d_right - d_left) / (f_right - f_left)
            denom = f_right - f_left
            # Avoid division by zero
            denom = torch.where(denom == 0, torch.ones_like(denom), denom)
            d_new = d_curr - f_curr * (d_right - d_left) / denom
            
            # Clamp to interval
            d_new = torch.clamp(d_new, d_left, d_right)
            
            p_new = r0 + d_new.unsqueeze(-1) * w
            f_new = self.network.f_theta(p_new, z_left)
            
            # Update interval
            # If f_new has same sign as f_left, replace left, else replace right
            # Actually, standard secant doesn't bracket, but we clamp.
            # Let's just update d_curr and f_curr
            d_curr = d_new
            f_curr = f_new
            
        d_hat = d_curr
        
        # 2. Compute surface point and color
        p_hat = r0 + d_hat.unsqueeze(-1) * w
        I_hat = self.network.t_theta(p_hat, z)
        
        return I_hat, d_hat, p_hat

    def backward_step(self, grad_loss_I: torch.Tensor, grad_loss_d: torch.Tensor, 
                      r0: torch.Tensor, w: torch.Tensor, z: torch.Tensor = None):
        """
        Computes gradients for the backward pass of the depth prediction.
        grad_loss_I: Gradient of loss w.r.t. rendered color [B, 3]
        grad_loss_d: Gradient of loss w.r.t. depth d_hat [B]
        Returns:
        grad_theta: Gradients w.r.t. network parameters
        """
        # This function is conceptual. In practice, autograd handles the forward pass.
        # The key is the custom backward logic for d_hat.
        
        # We need to compute mu * df/dtheta
        # mu = - ( df/dp . w )^-1 * grad_loss_d
        
        # We need df/dp at p_hat. 
        # Since we are in backward, we can use torch.autograd.grad if we tracked p_hat.
        # However, the paper suggests implementing a custom backward function.
        
        # Let's assume we have p_hat from forward.
        # Compute gradient of f w.r.t p
        # f_theta(p_hat, z)
        # We need df/dp.
        
        # Note: In a real PyTorch implementation, one would write a custom torch.autograd.Function.
        # Here we describe the math.
        
        # 1. Compute df/dp at p_hat
        # f_val = self.network.f_theta(p_hat, z)
        # df_dp = torch.autograd.grad(f_val.sum(), p_hat, create_graph=True)[0] # [B, 3]
        
        # 2. Compute dot product df/dp . w
        # df_dp_w = (df_dp * w).sum(dim=1) # [B]
        
        # 3. Compute mu
        # mu = - (1 / df_dp_w) * grad_loss_d # [B]
        
        # 4. Compute df/dtheta
        # df_dtheta = torch.autograd.grad(f_val.sum(), self.network.parameters(), retain_graph=True)
        
        # 5. Scale gradients
        # For each param, grad_scaled = mu * grad
        
        # This is complex to write in pure Python without autograd context.
        # The key insight is that we replace the gradient of d_hat with mu * df/dtheta.
        pass
```

## Subtopics

### [DVR Training Losses](809-dvr-training-losses.md)
Multi-component objective function distinguishing pixels into sets ($P_0, P_1, P_2$) based on mask membership and depth finiteness to decouple photometric, freespace, and occupancy losses.

### [DVR Network Architecture and Training Setup](850-dvr-network-architecture-and-training-setup.md)
Defines the `DepthModule`, `DepthFunction`, sampling schedules, and optimization configuration for the implicit representation.

### [Training Losses for Implicit Surface Learning](1526-training-losses-for-implicit-surface-learning.md)
Specialized losses handling empty space and missing geometry by categorizing pixels into $\mathcal{P}_0$ (inside mask, finite depth), $\mathcal{P}_1$ (outside mask), and $\mathcal{P}_2$ (inside mask, infinite depth).

## Operating characteristics
*   **Time Complexity:** Dominated by the evaluation of the neural network $f_\theta$ and $t_\theta$ at $n$ sample points per ray. The secant method adds a small constant number of iterations.
*   **Memory Complexity:** Independent of the sampling accuracy $n$ and resolution. Unlike voxel-based methods, it does not store intermediate volumetric data for the backward pass, only the final surface point $\hat{\mathbf{p}}$ [S4, S6][S9, unofficial].
*   **Strengths:** Memory-efficient; avoids discretization artifacts of voxels/meshes; enables training from 2D images alone; produces watertight meshes [S4, S6][S9, unofficial].
*   **Limitations:** Requires finding the first surface intersection; sensitive to the threshold $\tau$; may struggle with thin structures if sampling is sparse [S4].
*   **When to use:** Single-view or multi-view reconstruction from RGB images where 3D ground truth is unavailable.
*   **When not to use:** Scenes with complex volumetric effects (translucency, subsurface scattering) that require integration, or when explicit volumetric data is needed [S3, unofficial].

## Background
DVR was introduced by Niemeyer et al. in 2020 (CVPR) [S4][S9, unofficial]. It gained popularity as a method to train implicit 3D shape and texture representations from 2D images, avoiding the need for 3D supervision [S1][S7, unofficial]. The core insight was the application of implicit differentiation to derive analytic gradients for surface depth, making the rendering of implicit surfaces differentiable [S3, unofficial][S6]. It differs from earlier voxel-based differentiable renderers by not requiring storage of intermediate data [S4][S9, unofficial]. It also differs from NeRF by not using volume integration [S3, unofficial].

## Sources
[S1] NERF FOR HERITAGE 3D RECONSTRUCTION, https://doi.org/10.5194/isprs-archives-xlviii-m-2-2023-1051-2023, fetched 2026-10-26
[S2] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S3] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S4] Differentiable Volumetric Rendering: Learning Implicit 3D Representations without 3D Supervision, https://www.youtube.com/watch?v=lcub1KH-mmk, fetched 2026-10-27
[S5] Learning Implicit 3D Representations without 3D Supervision, https://arxiv.org/abs/1912.07372, fetched 2026-10-27 (unofficial)
[S6] Differentiable Volumetric Rendering: Learning Implicit 3D ..., https://www.cvlibs.net/publications/Niemeyer2020CVPR.pdf, fetched 2026-10-27
[S7] Differentiable Volumetric Rendering, https://autonomousvision.github.io/differentiable-volumetric-rendering/, fetched 2026-10-27 (unofficial)
[S8] Обучение неявным 3D-представлениям без 3D-контроля, https://www.alphaxiv.org/ru/overview/1912.07372, fetched 2026-10-30 (unofficial)
[S9] Differentiable Volumetric Rendering - CVF Open Access, https://openaccess.thecvf.com/content_CVPR_2020/html/Niemeyer_Differentiable_Volumetric_Rendering_Learning_Implicit_3D_Representations_Without_3D_Supervision_CVPR_2020_paper.html, fetched 2026-10-30 (unofficial)

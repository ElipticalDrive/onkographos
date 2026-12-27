# AutoInt
Also called: Automatic Integration, Learning the volume integral directly

## Overview
AutoInt is a framework for learning efficient, closed-form solutions to integrals using coordinate-based neural networks, specifically applied to accelerate neural volume rendering [S1]. It solves the problem of extreme computational and memory requirements in neural volume rendering caused by Monte Carlo sampling, which requires hundreds of forward passes per ray to approximate integrals [S1]. Unlike standard differentiable volume rendering which relies on numerical quadrature or reverse-mode automatic differentiation through the rendering integral [S1][S5, unofficial], AutoInt learns an antiderivative network that allows definite integrals to be computed via two network evaluations using the Newton-Leibniz formula [S1]. This reduces the number of network queries from hundreds to just two, improving render times by greater than 10× compared to NeRF, at the cost of slightly reduced image quality [S1].

## How it works
AutoInt approximates the volume rendering equation (VRE) by separating it into piecewise sections, allowing the rendering step to use far fewer samples [S2]. The core mechanism involves training a "grad network" (representing the derivative of the output with respect to input coordinates) and automatically deriving an "integral network" (the antiderivative) from it [S1].

### Inputs and Outputs
*   **Inputs:** Training images $\mathbf{C}$ with known camera poses $(\mathbf{o}, \mathbf{d})$; ground truth pixel values [S1].
*   **Outputs:** An optimized integral network $\Phi_{\theta^*}$ capable of evaluating definite integrals of the signal $f(\mathbf{x})$ (e.g., radiance weighted by transmittance) along rays [G].

### Data Structures
The method relies on two coordinate-based neural networks with shared parameters $\theta$:
1.  **Integral Network ($\Phi_\theta$):** A Multilayer Perceptron (MLP) representing the antiderivative [S1].
    *   Architecture: $\Phi_\theta(\mathbf{x}) = \mathbf{W}_n(\phi_{n-1} \circ \dots \circ \phi_0)(\mathbf{x})$ [S1].
    *   Layer definition: $\phi_k(\mathbf{y}) = \text{NL}_k(\mathbf{W}_k \mathbf{y} + \mathbf{b}_k)$ [S1].
    *   Parameters: $\theta = \{\mathbf{W}_k \in \mathbb{R}^{N_k \times M_k}, \mathbf{b}_k \in \mathbb{R}^{M_k}, \forall k\}$ [S1].
    *   Nonlinearity: Swish is recommended for best generalization [S1].
2.  **Grad Network ($\Psi_\theta^i$):** Represents the partial derivative $\partial\Phi_\theta/\partial x_i$ [S1].
    *   Structure: Derived from the Directed Acyclic Graph (DAG) of $\Phi_\theta$ [S1].
    *   Computation: $\Psi_\theta^i(\mathbf{x}) = \hat{\phi}_{n-1} \circ (\phi_{n-2} \circ \dots \circ \phi_0)(\mathbf{x}) \odot \dots \odot \hat{\phi}_1 \circ \phi_0(\mathbf{x}) \odot \mathbf{W}_0 \mathbf{e}_i$ [S1].
    *   Helper: $\hat{\phi}_k(\mathbf{y}) = \mathbf{W}_k^T \text{NL}'_{k-1}(\mathbf{W}_{k-1} \mathbf{y} + \mathbf{b}_{k-1})$ [S1].
    *   $\mathbf{e}_i$ is the unit vector with 1 at the $i$-th component [S1].
    *   $\odot$ is the Hadamard product [S1].

### Positional Encoding
Inputs are mapped to a higher dimensional space using normalized positional encoding to improve performance in the grad network:
$$ \bar{w}(p) = (\dots, \omega_i^{-1} \sin(\omega_i p), \omega_i^{-1} \cos(\omega_i p), \dots) $$
where $\omega_i = 2^i \pi$ [S1]. Standard positional encoding is avoided in the grad network as it introduces exponentially increasing amplitude scaling in the derivative [S1].

### Numbered Steps
1.  **Instantiate Integral Network:** Choose MLP architecture (layers, features, nonlinearities) for $\Phi_\theta$ [S1].
2.  **Instantiate Grad Network:** Use a custom AutoDiff framework to trace the computational graph of $\Phi_\theta$ and explicitly instantiate $\Psi_\theta^i$ while maintaining shared parameters $\theta$ [S1].
3.  **Optimize Grad Network:** Optimize shared parameters $\theta$ by minimizing the loss:
    $$ \theta^* = \arg \min_\theta \mathcal{L}(\Psi_\theta^i(\mathbf{x}), f(\mathbf{x})) $$
    where $f(\mathbf{x})$ is the target signal (e.g., the integrand of the VRE) [S1]. Use conventional AutoDiff and optimization tools (e.g., Adam) [S1].
4.  **Reassemble Integral Network:** After training, the optimized parameters $\theta^*$ are used to evaluate $\Phi_{\theta^*}$ [S1].
5.  **Compute Definite Integrals:** Calculate any definite integral using the Newton-Leibniz formula:
    $$ \int_{a_i}^{b_i} \Psi_{\theta^*}^i(\mathbf{x}) \, dx_i = \Phi_{\theta^*}(\mathbf{x}) \Big|_{x_i=b_i} - \Phi_{\theta^*}(\mathbf{x}) \Big|_{x_i=a_i} $$
    This requires only two evaluations of the integral network [S1].

### Piecewise Volume Rendering Approximation
The VRE cannot be directly integrated due to nested integrals (transmittance) [S1]. AutoInt approximates the ray with $N$ piecewise sections [S2].
1.  **Sampling Network:** Train a small MLP $S(\mathbf{o}, \mathbf{d})$ to predict interval lengths $\delta \in \mathbb{R}^N$ [S1]. This allocates more sections in regions with large variations in density [S1].
2.  **Stratified Sampling:** Subdivide each interval $\delta_i$ into $M$ bins. Samples $t_{i,j}$ are drawn uniformly:
    $$ t_{i,j} \sim U\left[t_{i-1} + \frac{j-1}{M} \delta_i, t_{i-1} + \frac{j}{M} \delta_i\right] $$
    for $j = 1, \dots, M$ [S1].
3.  **Rendering:** Evaluate the integral network at the bounds of each piecewise section to compute the contribution, summing them to approximate the final color [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

class IntegralNetwork(nn.Module):
    """
    The integral network Phi_theta.
    Uses Swish nonlinearity.
    """
    def __init__(self, input_dim, hidden_dim, num_layers):
        super().__init__()
        layers = []
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            out_dim = hidden_dim
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.SiLU()) # Swish
        layers.append(nn.Linear(hidden_dim, 1)) # Output dimension depends on signal
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def normalized_positional_encoding(p, L=10):
    """
    Normalized positional encoding for AutoInt.
    """
    freq_bands = 2.0 ** torch.arange(L, device=p.device) * torch.pi
    s = torch.sin(p * freq_bands)
    c = torch.cos(p * freq_bands)
    # Normalize by frequency to prevent amplitude explosion in derivatives
    s = s / freq_bands
    c = c / freq_bands
    return torch.cat([s, c], dim=-1)

def sample_rays(num_rays, image_height, image_width):
    """
    Simulates sampling rays from training images.
    Returns origins (o), directions (d), and ground truth colors (C_gt).
    """
    o = torch.randn(num_rays, 3)
    d = torch.randn(num_rays, 3)
    d = d / d.norm(dim=1, keepdim=True)
    C_gt = torch.randn(num_rays, 3)
    return o, d, C_gt

def compute_target_signal(o, d, t):
    """
    Computes the target signal f(x) = T(t) * sigma(r(t)) * c(r(t), d)
    for the grad network supervision.
    In practice, this comes from a standard NeRF head or ground truth.
    """
    # Placeholder for the actual VRE integrand computation
    return torch.randn_like(t)

def train_autoint(num_epochs=100000, num_layers=8, hidden_dim=256, lr=5e-4):
    """
    Training loop for AutoInt.
    """
    # 1. Instantiate Integral Network
    # Input: 3D position (x,y,z) + direction (d_x, d_y, d_z) -> encoded
    # With positional encoding L=10 for pos, L=4 for dir -> 20+8=28 dims
    mlp_input_dim = 28
    integral_net = IntegralNetwork(mlp_input_dim, hidden_dim, num_layers)
    
    optimizer = optim.Adam(integral_net.parameters(), lr=lr)
    
    # 2. Training Loop
    for epoch in range(num_epochs):
        # Sample rays from training images
        o, d, C_gt = sample_rays(1024, 512, 512)
        
        loss_total = 0.0
        
        for i in range(len(o)):
            # Assume a single segment for simplicity, bounds t_a and t_b
            t_a, t_b = 0.1, 10.0
            
            # Prepare inputs
            # x = o + t * d
            # Input to network: encoded(x) concatenated with encoded(d)
            
            t_a_tensor = torch.tensor(t_a, device=o.device).view(1, 1)
            t_b_tensor = torch.tensor(t_b, device=o.device).view(1, 1)
            
            # Compute positions
            pos_a = o[i] + t_a_tensor * d[i]
            pos_b = o[i] + t_b_tensor * d[i]
            
            # Encode
            enc_pos_a = normalized_positional_encoding(pos_a, L=10)
            enc_pos_b = normalized_positional_encoding(pos_b, L=10)
            enc_d = normalized_positional_encoding(d[i], L=4)
            
            input_a = torch.cat([enc_pos_a, enc_d], dim=-1)
            input_b = torch.cat([enc_pos_b, enc_d], dim=-1)
            
            # Forward pass Integral Network
            phi_a = integral_net(input_a)
            phi_b = integral_net(input_b)
            
            # Approximate integral for this segment
            integral_segment = phi_b - phi_a
            
            # Accumulate segments to get rendered color C_pred
            C_pred = integral_segment
            
            # Loss
            loss = torch.mean((C_pred - C_gt[i]) ** 2)
            
            # Backprop to train the Grad Network (which is derived from Integral Network)
            # The paper optimizes the grad network to fit the signal f(x).
            # Here, we are optimizing the integral network such that its derivative fits the signal.
            
            # Re-evaluate with requires_grad on t
            t_train = torch.tensor(t_a, device=o.device, requires_grad=True)
            pos_train = o[i] + t_train * d[i]
            enc_pos_train = normalized_positional_encoding(pos_train, L=10)
            input_train = torch.cat([enc_pos_train, enc_d], dim=-1)
            
            phi_train = integral_net(input_train)
            
            # Compute gradient w.r.t t
            grad_phi_dt = torch.autograd.grad(
                phi_train.sum(), t_train, create_graph=True
            )[0]
            
            # Target signal f(t) = T(t) * sigma(t) * c(t)
            target_signal = compute_target_signal(o[i], d[i], t_train)
            
            # Loss
            loss_grad = torch.mean((grad_phi_dt - target_signal) ** 2)
            
            optimizer.zero_grad()
            loss_grad.backward()
            optimizer.step()
            
            loss_total += loss_grad.item()
            
        if epoch % 1000 == 0:
            print(f"Epoch {epoch}, Loss: {loss_total}")

    return integral_net

def render_with_autoint(integral_net, ray_o, ray_d, bounds_t):
    """
    Render a single ray using the trained integral network.
    """
    # bounds_t is a list of t values [t_0, t_1, ..., t_N]
    # The integral over [t_i, t_{i+1}] is Phi(t_{i+1}) - Phi(t_i)
    
    rendered_color = 0.0
    
    for i in range(len(bounds_t) - 1):
        t_a = bounds_t[i]
        t_b = bounds_t[i+1]
        
        pos_a = ray_o + t_a * ray_d
        pos_b = ray_o + t_b * ray_d
        
        enc_pos_a = normalized_positional_encoding(pos_a, L=10)
        enc_pos_b = normalized_positional_encoding(pos_b, L=10)
        enc_d = normalized_positional_encoding(ray_d, L=4)
        
        input_a = torch.cat([enc_pos_a, enc_d], dim=-1)
        input_b = torch.cat([enc_pos_b, enc_d], dim=-1)
        
        phi_a = integral_net(input_a)
        phi_b = integral_net(input_b)
        
        segment_integral = phi_b - phi_a
        rendered_color += segment_integral
        
    return rendered_color
```

### Parameters
*   **Network Architecture:** 8 hidden layers, 256 hidden units [S1].
*   **Nonlinearity:** Swish [S1].
*   **Optimizer:** Adam, learning rate $5 \times 10^{-4}$ [S1].

### Edge Cases and Pitfalls
*   **ReLU Nonlinearities:** Using ReLU in the integral network results in step functions in the grad network (derivative is zero almost everywhere), making training difficult [S1].
*   **Quality vs. Speed Trade-off:** Computational speedups come with a reduction in image quality compared to standard NeRF [S1].
*   **Precision:** The method relies on the accuracy of the learned antiderivative. Poor generalization of the nonlinearity (e.g., SIREN overfitting) can lead to errors [S1].

## Operating characteristics
*   **Time Complexity:** Rendering is $O(N)$ where $N$ is the number of piecewise intervals, but each interval requires only 2 network evaluations. Total evaluations per ray: $2N$. Standard NeRF requires hundreds of evaluations per ray [S1].
*   **Memory Complexity:** Training memory is reduced by 15% compared to standard two-step AutoDiff [S1]. Inference memory is dominated by the network weights [G].
*   **Measured Performance:** On 8 Blender scenes, AutoInt ($N=16$) achieves 26.0 dB PSNR, 15.0 GB memory, and 4.8 s/frame runtime, compared to NeRF's 31.0 dB, 15.6 GB, and 30 s/frame [S1].
*   **Strengths:** >10× faster rendering than NeRF; reduced training iteration time by 1.8×; reduced memory by 15% [S1].
*   **Limitations:** Lower image quality (PSNR) than NeRF; trade-off between speed and quality controlled by $N$ [S1].
*   **When to use:** When rendering speed is critical and slight quality degradation is acceptable [G].
*   **When not to use:** When photorealistic quality (high PSNR/SSIM) is required [G].

## Background
AutoInt was introduced in the paper "AutoInt: Automatic Integration for Fast Neural Volume Rendering" [S1]. It is used for neural volume rendering on synthetic datasets with challenging geometries and reflectance properties, evaluated on Blender scenes, Local Light Field Fusion, and DeepVoxels datasets [S1]. It is analogous to conventional fast volume rendering methods like shear-warping and Fourier projection-slice methods, as all use approximations that trade image quality for computational efficiency [S1].

## Sources
[S1] AutoInt: Automatic Integration for Fast Neural Volume Rendering, https://doi.org/10.1109/cvpr46437.2021.01432, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S4] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S5] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)

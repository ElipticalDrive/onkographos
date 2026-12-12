# Reparameterized Volume Sampling

Also called: Differentiable Volume Sampling, Inverse CDF Sampling

## Overview
Reparameterized Volume Sampling is a differentiable volume rendering technique that computes color estimates by sampling points on a ray using the inverse of the cumulative density function (CDF), allowing gradients to back-propagate through the sampling locations with respect to the density field [S1, unofficial]. It solves the problem of high-variance gradients in standard importance sampling by ensuring that the sampling distribution adapts to the learned density field while maintaining a differentiable mapping from a fixed random domain [S1, unofficial]. Unlike NeRF's hierarchical sampling, which relies on an auxiliary coarse model trained separately, this method learns sampling points end-to-end without auxiliary networks [S1, unofficial]. Compared to standard importance sampling with a uniform distribution, this stratified reparameterized sampling exhibits lower variance [S1, unofficial].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
- Ray segment bounds $[t_{r_1}, t_{r_2}]$ [G].
- Density field $\sigma_{\mathbf{r}}(t)$, parameterized by neural network weights $\theta$ [S1, unofficial].
- Number of samples per ray $k$ (typically 32) [S1, unofficial].
- Number of knots $m$ for piecewise linear approximation (typically 256) [S1, unofficial].

**Outputs:**
- Estimated radiance $C(\mathbf{r})$ along the ray [G].
- Gradients $\frac{\partial C}{\partial \theta}$ via automatic differentiation [G].

**Data Structures:**
- **Knots:** A set of $m+1$ positions $t_0, \dots, t_m$ along the ray. In implementation, these are often a slightly perturbed uniform grid to avoid symmetry artifacts [S1, unofficial].
- **Density Values:** $\sigma_i = \sigma_{\mathbf{r}}(t_i)$, computed by evaluating the neural network at each knot [S1, unofficial].
- **Piecewise Linear Approximation:** The density $\sigma_{\mathbf{r}}(t)$ is approximated as linear between knots $t_i$ and $t_{i+1}$:
  $$ \sigma_{\mathbf{r}}(t) \approx \sigma_i + \frac{\sigma_{i+1} - \sigma_i}{t_{i+1} - t_i} (t - t_i) \quad \text{for } t \in [t_i, t_{i+1}] $$
  [S1, unofficial].

**Steps:**
1. **Evaluate Density at Knots:** Compute $\sigma_i$ for all $i \in \{0, \dots, m\}$ using the density network with Softplus activation ($\beta=10$) [S1, unofficial].
2. **Compute Cumulative Integrals:** Calculate the cumulative integral of the piecewise linear density approximation [S1, unofficial]. Let $I(t)$ be the integral $\int_{t_{r_1}}^t \sigma_{\mathbf{r}}(s) ds$ [S1, unofficial]. Since $\sigma$ is piecewise linear, $I(t)$ is piecewise quadratic [S1, unofficial]. Compute $I_i = I(t_i)$ for all knots. Note that $I_0 = 0$ [S1, unofficial].
3. **Generate Random Samples:** For each sample $j \in \{1, \dots, k\}$, draw a uniform random number $u_j \in [0, 1]$ [S1, unofficial].
4. **Target Cumulative Opacity:** Compute the target value for the cumulative integral:
   $$ y_j = -\log(1 - u_j) $$
   This corresponds to solving $-\log(1 - y_f u) = \int_{t_{r_1}}^t \sigma_{\mathbf{r}}(s) ds$ where $y_f=1$ for the full ray segment, or generally scaling $u$ by the total opacity if sampling within a sub-segment [S1, unofficial].
5. **Bin Search:** Find the interval $[t_i, t_{i+1}]$ such that $I_i \le y_j < I_{i+1}$ [S1, unofficial]. This identifies the bin containing the solution $t$ [S1, unofficial].
6. **Solve for $t$:** Within the identified bin, solve for $t$ in the equation:
   $$ \int_{t_i}^t \left( \sigma_i + \frac{\sigma_{i+1} - \sigma_i}{t_{i+1} - t_i} (s - t_i) \right) ds = y_j - I_i $$
   The integral of the linear term is quadratic in $t$ [S1, unofficial]. Let $\Delta t = t_{i+1} - t_i$ and $\Delta \sigma = \sigma_{i+1} - \sigma_i$ [S1, unofficial]. The equation becomes:
   $$ \sigma_i (t - t_i) + \frac{\Delta \sigma}{2 \Delta t} (t - t_i)^2 = y_j - I_i $$
   Let $\tau = t - t_i$ and $RHS = y_j - I_i$ [S1, unofficial]. This is a quadratic equation $A \tau^2 + B \tau - RHS = 0$ with $A = \frac{\Delta \sigma}{2 \Delta t}$ and $B = \sigma_i$ [S1, unofficial]. Solve for the positive root $\tau$:
   $$ \tau = \frac{-B + \sqrt{B^2 + 4 A \cdot RHS}}{2 A} \quad \text{if } A \neq 0 $$
   If $A \approx 0$ (linear density is constant), solve linearly: $\tau = RHS / B$ [S1, unofficial]. Then $t = t_i + \tau$.
7. **Evaluate Radiance:** Evaluate the radiance $c_{\mathbf{r}}(t)$ at the computed sample position $t$ [S1, unofficial].
8. **Accumulate Color:** Accumulate the color estimate using the standard volume rendering equation with the computed sample weights derived from the density [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def reparameterized_volume_sampling(ray_origin, ray_direction, t_near, t_far, 
                                    density_net, num_samples=32, num_knots=256):
    """
    Implements Reparameterized Volume Sampling.
    
    Args:
        ray_origin: (3,) tensor, ray origin.
        ray_direction: (3,) tensor, ray direction.
        t_near: float, near bound of ray segment.
        t_far: float, far bound of ray segment.
        density_net: callable, neural network returning density sigma given points.
        num_samples: int, number of samples per ray.
        num_knots: int, number of intervals for piecewise linear approximation.
        
    Returns:
        t_samples: (num_samples,) tensor, computed sample positions along the ray.
    """
    # 1. Define knots
    # Slightly perturb uniform grid to avoid symmetry artifacts [S1, unofficial]
    t_knots = torch.linspace(t_near, t_far, num_knots + 1)
    # Add small noise to knots for stability [S1, unofficial]
    t_knots = t_knots + torch.rand_like(t_knots) * (t_far - t_near) / num_knots
    
    # 2. Evaluate density at knots
    # Points are ray_origin + t_knots * ray_direction
    points = ray_origin.unsqueeze(1) + t_knots.unsqueeze(0) * ray_direction.unsqueeze(0)
    # density_net expects (N, 3) points
    sigma_knots = density_net(points.reshape(-1, 3)).reshape(num_knots + 1)
    
    # 3. Compute cumulative integrals I(t) at knots
    # I(t) = integral from t_near to t of sigma(s) ds
    # Since sigma is piecewise linear, I(t) is piecewise quadratic.
    # We compute I_i = I(t_i) recursively.
    I = torch.zeros_like(t_knots)
    for i in range(num_knots):
        t_i = t_knots[i]
        t_ip1 = t_knots[i+1]
        sigma_i = sigma_knots[i]
        sigma_ip1 = sigma_knots[i+1]
        
        # Integral of linear function from t_i to t_ip1
        # Integral = sigma_i * dt + (sigma_ip1 - sigma_i) / (2 * dt) * dt^2
        #          = sigma_i * dt + 0.5 * (sigma_ip1 - sigma_i) * dt
        #          = 0.5 * (sigma_i + sigma_ip1) * dt
        dt = t_ip1 - t_i
        integral_segment = 0.5 * (sigma_i + sigma_ip1) * dt
        I[i+1] = I[i] + integral_segment
        
    # 4. Generate random samples
    u = torch.rand(num_samples)
    
    # 5. Target cumulative integral values
    # Solve -log(1 - u) = integral for full ray sampling [S1, unofficial]
    target_integral = -torch.log(1.0 - u)
    
    # 6. Find bins and solve for t
    # Find index i such that I[i] <= target < I[i+1]
    # Use searchsorted to find the insertion point
    indices = torch.searchsorted(I, target_integral, side='right') - 1
    # Clamp indices to valid range [0, num_knots-1]
    indices = torch.clamp(indices, 0, num_knots - 1)
    
    t_i = t_knots[indices]
    t_ip1 = t_knots[indices + 1]
    sigma_i = sigma_knots[indices]
    sigma_ip1 = sigma_knots[indices + 1]
    I_i = I[indices]
    
    # Solve quadratic equation for tau = t - t_i
    # A * tau^2 + B * tau - RHS = 0
    # A = (sigma_ip1 - sigma_i) / (2 * (t_ip1 - t_i))
    # B = sigma_i
    # RHS = target_integral - I_i
    
    dt = t_ip1 - t_i
    d_sigma = sigma_ip1 - sigma_i
    
    A = d_sigma / (2.0 * dt)
    B = sigma_i
    RHS = target_integral - I_i
    
    # Handle case where A is close to 0 (constant density)
    # If A is 0, tau = RHS / B
    # Use a small epsilon to avoid division by zero
    eps = 1e-8
    
    # Solve quadratic: tau = (-B + sqrt(B^2 + 4*A*RHS)) / (2*A)
    # We take the positive root because tau must be >= 0
    discriminant = B**2 + 4 * A * RHS
    
    # If A is very small, use linear approximation
    mask_linear = torch.abs(A) < eps
    mask_quadratic = ~mask_linear
    
    tau = torch.zeros_like(RHS)
    
    # Linear case
    tau[mask_linear] = RHS[mask_linear] / (B[mask_linear] + eps)
    
    # Quadratic case
    sqrt_disc = torch.sqrt(discriminant[mask_quadratic])
    tau[mask_quadratic] = (-B[mask_quadratic] + sqrt_disc) / (2 * A[mask_quadratic] + eps)
    
    t_samples = t_i + tau
    
    # 7. Evaluate radiance at samples
    # points_samples = ray_origin + t_samples * ray_direction
    # radiance = c_r(points_samples)
    
    # 8. Accumulate color
    # Standard volume rendering accumulation using these samples [G]
    return t_samples
```

**Parameters:**
- $k=32$: Number of samples per ray [S1, unofficial].
- $m=256$: Number of knots for piecewise linear density approximation [S1, unofficial].
- Activation: Softplus with $\beta=10$ for the density field output [S1, unofficial].

**Pitfalls:**
- Using ReLU activation for the density field can result in zero gradients, hindering training [S1, unofficial].
- Numerical stability in solving the quadratic equation when density is nearly constant [S1, unofficial].
- The piecewise constant approximation was found to be faster but delivered worse rendering quality compared to piecewise linear [S1, unofficial].

## Subtopics

### Defensive Sampling
A sampling strategy modifying the density to include a constant background density $\epsilon$ to prevent gradient outliers when $\sigma_t$ is near zero [S2]. The defensive sampling density is $p_{\text{def}}(t) = (\sigma_t(t) + \epsilon) T_\epsilon(t)$ [S2]. This bounds the problematic term $\frac{1}{\sigma_t(t) + \epsilon} \leq \frac{1}{\epsilon}$ [S2]. However, with $p_{\text{def}}$, non-unit sampling weights compound over the length of the path, which is problematic in volumetric rendering where long paths are common [S2]. When using path replay backpropagation, defensive sampling must either be used for incident radiance terms (injecting variance) or additional samples must be drawn (increasing cost) [S2].

## Operating characteristics
**Time and Memory Complexity:**
- The method requires evaluating the density network at $m$ knots and solving $k$ inverse CDF problems [S1, unofficial]. The complexity is $O(m + k)$ per ray [S1, unofficial].
- Memory usage is dominated by storing the knot positions and density values, $O(m)$ [S1, unofficial].

**Measured Performance:**
- In the 'foggy' density field test, 32 samples matched the baseline performance of 128 samples [S1, unofficial].
- In the 'Glass and wall' and 'Wall' density fields, 4 samples matched the baseline performance [S1, unofficial].
- The method uniformly outperformed baselines in variance for a varying number of samples [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Lower variance compared to naive importance sampling [S1, unofficial]. End-to-end differentiable without auxiliary networks [S1, unofficial]. Efficient with fewer samples needed for convergence in many cases [S1, unofficial].
- **Limitations:** Requires solving a quadratic equation per sample, which is more complex than uniform sampling [S1, unofficial]. Sensitive to the choice of activation function (ReLU causes zero gradients) [S1, unofficial].

**When to Use:**
- Use when differentiable volume rendering is required and low-variance gradients are critical [S1, unofficial].
- Use when computational resources are limited and fewer samples are desired [S1, unofficial].

**When Not to Use:**
- Avoid if the density field is degenerate or nearly zero everywhere, as defensive sampling may be needed, introducing other issues [S2].
- Avoid if the overhead of solving the quadratic equation is prohibitive for the specific hardware [S1, unofficial].

## Background
Reparameterized Volume Sampling was introduced in the paper "Differentiable Rendering With Reparameterized Volume Sampling" [S1, unofficial]. It builds on the reparameterization trick for gradient estimation [G]. The method was applied to 3D scene reconstruction based on a set of image projections, using synthetic data from NeRF [S1, unofficial].

## Sources
[S1] Differentiable Rendering With Reparameterized Volume Sampling, https://openreview.net/pdf?id=zHSaBQtj-l, fetched 2026-10-29 (unofficial)
[S2] Unbiased inverse volume rendering with differential trackers, https://doi.org/10.1145/3528223.3530073, fetched 2026-11-01

# Piecewise Linear Volume Rendering (PL-NeRF)
Also called: Linear opacity NeRF, PL-NeRF (Piecewise Linear Opacity), Piecewise Linear Opacity, Piecewise Linear Opacity Formulation

## Overview
Piecewise Linear Volume Rendering (PL-NeRF) is a volume rendering method that reformulates the sample-based rendering equation to correspond to the exact integral under the assumption of piecewise linear volume density (opacity) and piecewise constant color [S1]. It serves as a drop-in replacement for the classical rendering equation used in NeRFs, resolving quadrature instability, ray conflicts, and non-differentiability of quantiles associated with piecewise constant opacity assumptions [S1]. Unlike prior methods that rely on surrogate invertible functions or neural sampling networks for importance sampling, PL-NeRF derives an invertible Cumulative Distribution Function (CDF) directly from the opacity model, enabling precise inverse transform sampling [S1].

## How it works
### Inputs and Outputs
**Inputs:**
- Ray origin $o$ and direction $d$ [G].
- Near and far clipping distances $s_{near}$ and $s_{far}$ [G].
- Number of coarse samples $N_c$ and fine samples $N_i$ [S1].
- Neural network outputs for each sample point $s_k$: volume density $\tau_k$ (opacity) and color $c_k$ [S1].

**Outputs:**
- Rendered color $C(r)$ for the ray $r$ [S1].

### Data Structures
The method operates on a 1D array of samples along the ray [G].
- **Samples:** An array of $N$ positions $s_0, s_1, \dots, s_N$ where $s_0 = s_{near}$ and $s_N = s_{far}$ [G].
- **Properties:** For each sample $k$, the model predicts scalar opacity $\tau_k \ge 0$ and vector color $c_k \in \mathbb{R}^3$ [S1].
- **Transmittance Array:** An array $T$ of size $N+1$, where $T[k]$ stores the transmittance at sample $k$ [S1].
- **Probability Array:** An array $P$ of size $N$, where $P[k]$ stores the probability of termination in interval $k$ [S1].

### Formulas
The method assumes opacity $\tau(s)$ is piecewise linear within each interval $I_j = [s_j, s_{j+1}]$ and color $c(s)$ is piecewise constant [S1].

**1. Opacity Interpolation:**
For $s \in [s_j, s_{j+1}]$, opacity is interpolated linearly between $\tau_j = \tau(s_j)$ and $\tau_{j+1} = \tau(s_{j+1})$ [S1]:
$$
\tau(s) = \frac{1}{s_{j+1} - s_j} \left[ (\tau_{j+1} - \tau_j)s + (s_{j+1}\tau_j - s_j\tau_{j+1}) \right]
$$
Alternatively expressed as:
$$
\tau(s) = \left( \frac{s_{j+1} - s}{s_{j+1} - s_j} \right) \tau_j + \left( \frac{s - s_j}{s_{j+1} - s_j} \right) \tau_{j+1}
$$

**2. Transmittance Calculation:**
Transmittance $T(s_i)$ is the exponential of the negative integral of opacity from the ray origin to $s_i$ [S1]:
$$
T(s_i) = \exp\left( -\int_0^{s_i} \tau(u) \, du \right) = \prod_{k=1}^i \exp\left( -\int_{s_{k-1}}^{s_k} \tau(u) \, du \right)
$$
The integral over interval $k$ is the area of the trapezoid formed by $\tau_{k-1}$ and $\tau_k$:
$$
\int_{s_{k-1}}^{s_k} \tau(u) \, du = \frac{(\tau_k + \tau_{k-1})(s_k - s_{k-1})}{2}
$$
Thus:
$$
T(s_i) = \prod_{k=1}^i \exp\left( -\frac{(\tau_k + \tau_{k-1})(s_k - s_{k-1})}{2} \right)
$$
With $T(s_0) = 1$ [S1].

**3. Interval Probability:**
The probability $P_j$ that the ray terminates in interval $j$ is derived from the exact integral of the radiance equation, which simplifies to the difference in transmittance at the interval boundaries [S1]:
$$
P_j = T(s_j) - T(s_{j+1})
$$
Substituting the transmittance formula:
$$
P_j = T(s_j) \cdot \left( 1 - \exp\left( -\frac{(\tau_{j+1} + \tau_j)(s_{j+1} - s_j)}{2} \right) \right)
$$

**4. Rendering Equation:**
The final color $C(r)$ is the weighted sum of colors over all intervals [S1]:
$$
C(r) = \sum_{j=0}^{N-1} P_j c_j
$$
Where $c_j$ is the color at sample $j$ [S1].

**5. Importance Sampling (Inverse Transform):**
Because $\tau(s)$ is piecewise linear, the CDF $F(s) = 1 - T(s)$ is invertible in closed form [S1]. To sample a termination distance $s$ from the distribution $P$:
1. Generate a uniform random number $u \in [0, 1]$ [G].
2. Find the interval $j$ such that $\sum_{k=0}^{j-1} P_k \le u < \sum_{k=0}^{j} P_k$ [G].
3. Solve for $s \in [s_j, s_{j+1}]$ such that $T(s) = T(s_j) - u'$.
   Specifically, if $u$ falls in interval $j$, let $u' = u - \sum_{k=0}^{j-1} P_k$ [G]. We need $T(s) = T(s_j) - u'$.
   $$
   T(s_j) \exp\left( -\frac{(\tau_{j+1} + \tau_j)(s - s_j)}{2} \right) = T(s_j) - u'
   $$
   $$
   \exp\left( -\frac{(\tau_{j+1} + \tau_j)(s - s_j)}{2} \right) = 1 - \frac{u'}{T(s_j)}
   $$
   $$
   s = s_j - \frac{2}{\tau_{j+1} + \tau_j} \ln\left( 1 - \frac{u'}{T(s_j)} \right)
   $$
   [G] Guard against division by zero if $\tau_{j+1} + \tau_j \approx 0$; in this case, $s = s_{j+1}$ or handle as transparent. Guard against $\ln$ argument $\le 0$ due to floating point errors; clamp argument to $\epsilon$ [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def render_pl_nerf(o, d, s_near, s_far, N_samples, get_density_color):
    """
    Renders a single ray using Piecewise Linear Volume Rendering.
    
    Args:
        o: 3D vector, ray origin
        d: 3D vector, ray direction
        s_near: float, near clipping plane distance from origin
        s_far: float, far clipping plane distance from origin
        N_samples: int, number of samples along the ray
        get_density_color: function(pos) -> (tau, c)
            Returns opacity tau (scalar >= 0) and color c (3D vector) for position pos.
            
    Returns:
        list: [R, G, B, expected_depth]
    """
    if N_samples <= 0 or s_far <= s_near:
        return [0.0, 0.0, 0.0, 0.0]
        
    step = (s_far - s_near) / N_samples
    # Scalar distances along the ray
    t_positions = [s_near + i * step for i in range(N_samples + 1)]
    # 3D positions for querying the network
    positions = [o + t * d for t in t_positions]
    
    taus = []
    colors = []
    for pos in positions:
        tau, c = get_density_color(pos)
        taus.append(tau)
        colors.append(c)
        
    # Compute Transmittance T[i]
    T = [0.0] * (N_samples + 1)
    T[0] = 1.0
    
    for i in range(1, N_samples + 1):
        delta_t = step
        integral_tau = (taus[i-1] + taus[i]) * delta_t / 2.0
        T[i] = T[i-1] * math.exp(-integral_tau)
        
    # Compute Interval Probabilities P[i]
    P = [0.0] * N_samples
    for i in range(N_samples):
        P[i] = T[i] - T[i+1]
        
    # Compute Final Color and Expected Depth
    final_color = [0.0, 0.0, 0.0]
    expected_depth = 0.0
    for i in range(N_samples):
        for k in range(3):
            final_color[k] += P[i] * colors[i][k]
        mid_t = t_positions[i] + step / 2.0
        expected_depth += mid_t * P[i]
        
    return final_color + [expected_depth]

def sample_from_pl_nerf_distribution(t_near, t_far, N_samples, taus):
    """
    Performs inverse transform sampling to find a termination distance t
    based on the piecewise linear opacity model.
    
    Args:
        t_near, t_far: scalar distances along the ray
        N_samples: number of intervals
        taus: list of opacity values tau[0]...tau[N_samples]
        
    Returns:
        t: float, sampled termination distance
    """
    if N_samples <= 0 or t_far <= t_near:
        return t_near
        
    step = (t_far - t_near) / N_samples
    t_positions = [t_near + i * step for i in range(N_samples + 1)]
    
    # Precompute Transmittance T
    T = [0.0] * (N_samples + 1)
    T[0] = 1.0
    for i in range(1, N_samples + 1):
        delta_t = step
        integral_tau = (taus[i-1] + taus[i]) * delta_t / 2.0
        T[i] = T[i-1] * math.exp(-integral_tau)
        
    # Precompute Probabilities P
    P = [0.0] * N_samples
    for i in range(N_samples):
        P[i] = T[i] - T[i+1]
        
    # Generate random number
    u = random.random()
    
    # Find interval j
    cumulative_p = 0.0
    j = N_samples - 1
    for i in range(N_samples):
        cumulative_p += P[i]
        if u < cumulative_p:
            j = i
            break
            
    # Inverse transform within interval j
    sum_prev_p = sum(P[:j])
    u_prime = u - sum_prev_p
    
    # Guard against numerical issues
    if T[j] <= 1e-7:
        return t_positions[j+1]
        
    ratio = 1.0 - u_prime / T[j]
    
    # Clamp ratio to (0, 1] to avoid log(0) or log(negative)
    if ratio <= 0.0:
        ratio = 1e-7
    if ratio > 1.0:
        ratio = 1.0
        
    tau_sum = taus[j] + taus[j+1]
    
    if tau_sum <= 1e-7:
        return t_positions[j+1]
        
    exponent = math.log(ratio)
    t = t_positions[j] - 2.0 * exponent / tau_sum
    
    # Clamp to interval bounds
    if t < t_positions[j]:
        t = t_positions[j]
    if t > t_positions[j+1]:
        t = t_positions[j+1]
        
    return t
```

### Parameters
- $N_c$: Number of coarse samples. Typical value: 64 or 128 [S1].
- $N_i$: Number of fine samples. Typical value: 64 or 128 [S1].

### Edge Cases and Pitfalls
- **Ray Conflicts and Blurriness:** Piecewise constant opacity causes blurriness along object sides due to ray conflicts from perpendicular and grazing angle views during optimization [S1]. PL-NeRF alleviates this [S1].
- **Internal Structure Loss:** Piecewise constant opacity causes loss of internal structure (e.g., inside a microphone) and instability/noise in textures (e.g., gold specs on green texture) when varying camera-to-scene distance [S1].
- **Numerical Conditioning:** Choosing polynomial degree $d \ge 2$ for piecewise polynomial opacity makes the problem numerically ill-conditioned and difficult to optimize [S1]. Piecewise linear ($d=1$) is stable [S1].
- **Quadrature Instability:** Piecewise constant opacity is unstable with respect to the choice of samples along the ray (quadrature instability) [S1].
- **Ray Origin Inside Volume:** If the ray origin lies inside the sampled volume ($s_{near} > 0$), transmittance accumulation must correctly account for the distance from the origin to avoid zeroing out contributions [G].

## Operating characteristics
**Time and Memory Complexity:**
- Time complexity is linear with respect to the number of samples $N$, $O(N)$, as it involves a single pass to compute transmittance and probabilities, and a final summation [G].

**Measured Performance:**
- On the Blender dataset (8 scenes), Precise PL-NeRF with $N_c=128, N_i=64$ achieves Avg PSNR 31.10, SSIM 0.948, LPIPS 4.39 ($\times 10^{-2}$), outperforming Surrogate ($N_c=64, N_i=128$) which achieves Avg PSNR 30.25, SSIM 0.940, LPIPS 5.50 ($\times 10^{-2}$) [S1].
- On the DTU dataset (15 scenes), PL-NeRF (Linear) achieves Avg PSNR 28.43, SSIM 0.918, LPIPS 7.73 ($\times 10^{-2}$), outperforming Constant (Vanilla) which achieves Avg PSNR 27.96, SSIM 0.909, LPIPS 8.58 ($\times 10^{-2}$) [S1].
- On Blender dataset with 64 coarse and 64 fine samples, PL-NeRF achieves Avg PSNR 30.09, SSIM 0.939, LPIPS 0.056, outperforming Vanilla NeRF which achieves Avg PSNR 29.86, SSIM 0.937, LPIPS 0.059 [S1].
- Geometry extraction error (CD $\times 10^{-3}$) on Blender dataset Avg: PL-NeRF 10.10 vs Vanilla NeRF 10.43 [S1].

**Strengths and Limitations:**
- **Strengths:** Sharper textures, better geometric reconstruction, stronger depth supervision, and alleviation of blurriness from grazing angles compared to Vanilla NeRF [S1]. Provides an invertible CDF for exact importance sampling [S1].
- **Limitations:** Requires computing transmittance products which can underflow for very long rays with high opacity, though this is common to all volume rendering methods [G]. The closed-form solution is specific to linear opacity; higher degrees are ill-conditioned [S1].

**When to Use:**
- Use when high-fidelity texture and geometry reconstruction are required, especially in scenes with grazing angles or internal structures [S1].
- Use when precise importance sampling is needed without surrogate CDF approximations [S1].

## Background
PL-NeRF was introduced in the paper "NeRF Revisited: Fixing Quadrature Instability in Volume Rendering" [S1]. The work addresses the instability of the classical sample-based rendering equation which assumes piecewise constant volume density [S1]. It builds on the standard volume rendering equation [S1] and improves upon prior NeRF works that used surrogate invertible functions for importance sampling due to the non-invertible CDF of piecewise constant opacity [S1]. The method demonstrates that piecewise linear opacity ($d=1$) resolves quadrature instability while maintaining good numerical conditioning, unlike $d=0$ (unstable) or $d \ge 2$ (ill-conditioned) [S1]. The project page is available at [pl-nerf.github.io](https://pl-nerf.github.io) [S1].

## Sources
[S1] NeRF Revisited: Fixing Quadrature Instability in Volume Rendering, https://doi.org/10.52202/075280-1139, fetched 2026-10-26

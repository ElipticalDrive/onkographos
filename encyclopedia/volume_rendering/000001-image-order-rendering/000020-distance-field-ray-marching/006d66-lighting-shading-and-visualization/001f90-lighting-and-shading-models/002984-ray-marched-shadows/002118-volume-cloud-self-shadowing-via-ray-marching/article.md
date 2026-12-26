# Volume Cloud Self-Shadowing via Ray Marching

Also called: Self-Shadowing via Ray Marching, Transmittance-based Self-Shadowing

## Overview
This method computes volumetric self-shadowing by performing an additional ray march towards the light source at each primary sample point to calculate transmittance [S1, unofficial]. It avoids the precision limits of texture-based shadow mapping (e.g., Beer's Shadow Map or Transmittance Function Mapping) by sampling the volume directly, yielding richer shadow detail at the cost of higher computational overhead [S1, unofficial].

## How it works
**Inputs:**
- Primary ray sample position $P$ in the volume [G].
- Volume density/opacity function $\sigma(x)$ or discrete opacity $\alpha$ [G].
- Light direction $L$ (normalized) [G].
- Number of shadow ray steps $N_s$ [S1, unofficial].
- Step size $\Delta d$ [G].

**Outputs:**
- Transmittance $T \in [0, 1]$ from $P$ to the light, representing the self-shadow factor [G].

**Data Structures:**
- Standard scalar variables for position, step size, and accumulated transmittance [G].

**Steps:**
1. Initialize accumulated transmittance $T = 1.0$ [G].
2. Determine step size $\Delta d$. Typically, $\Delta d$ is fixed based on volume resolution or light distance, and $N_s$ is chosen to balance quality and performance [G].
3. Loop $i$ from $0$ to $N_s - 1$:
   a. Calculate sample position: $P_i = P + i \cdot \Delta d \cdot L$ [G].
   b. Sample discrete opacity $\alpha_i$ at $P_i$ [G].
   c. Update transmittance: $T = T \cdot (1 - \alpha_i)$ [G].
4. Return $T$ as the shadow factor [G].

**Parameters:**
- $N_s$: Number of shadow ray march steps. Typical value is ~6 steps on PC/Console [S1, unofficial].

**Pitfalls:**
- Insufficient steps cause noise [S1, unofficial].
- Too short steps cause brightness artifacts [S1, unofficial].
- Too long steps cause noise [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_self_shadow(pos, light_dir, opacity_func, num_steps, step_size):
    """
    Computes self-shadow transmittance via ray marching.
    
    Args:
        pos: Current 3D position in the volume.
        light_dir: Normalized direction vector to the light source.
        opacity_func: Function returning discrete opacity alpha at a 3D position.
        num_steps: Integer number of steps to take towards the light.
        step_size: Physical distance per ray march step.
        
    Returns:
        float: Transmittance value between 0 and 1.
    """
    if num_steps <= 0:
        return 1.0
        
    transmittance = 1.0
    
    for i in range(num_steps):
        sample_pos = pos + light_dir * (i * step_size)
        alpha = opacity_func(sample_pos)
        transmittance *= (1.0 - alpha)
        
    return transmittance
```

## Subtopics

### Differentiable Self-Shadowing via Ray Marching
This variant computes self-shadow visibility by sampling $N$ points along the direction $w_i$ from a surface point $x$ to the light source to enable differentiable rendering for joint geometry and light optimization [S2]. It calculates visibility using $f_v(w_i; x) = 1 - \sum_{j=1}^{N} \alpha_j \prod_{k=1}^{j-1} (1 - \alpha_k)$, where $\alpha_j$ is the discrete opacity at sample $j$ [S2]. The visibility is computed online to support differentiable optimization pipelines [S2].

### [Limited Secondary Ray Sampling](6984-limited-secondary-ray-sampling.md)
This optimization strategy reduces the computational cost of volumetric self-shadowing by limiting the maximum travel distance of secondary rays and adaptively reducing sample counts based on primary ray depth and local density. Unlike global shadowing methods, it restricts self-shadowing to a local neighborhood, trading long-range accuracy for performance.

## Operating characteristics
- **Time Complexity:** Linear with respect to shadow steps $N_s$, yielding $O(N_p \cdot N_s)$ total cost where $N_p$ is the number of primary samples [G].
- **Memory Complexity:** $O(1)$ auxiliary memory per sample [G].
- **Performance:** More expensive than shadow mapping or Transmittance Function Mapping (TFM) when using high step counts, though TFM with 7 Fourier coefficients achieves efficiency roughly equivalent to Ray Marching with 1–2 steps [S1, unofficial].
- **Strengths:** Richer shadow detail than texture-based methods, avoiding shadow map precision limits [S1, unofficial].
- **Limitations:** High computational cost and sensitivity to step count, where insufficient steps cause noise and too-short steps cause brightness artifacts [S1, unofficial].
- **When to use:** When visual fidelity of self-shadowing is critical and hardware budget allows, or when shadow map resolution is insufficient [S1, unofficial].
- **When not to use:** When performance is paramount or when projecting shadows onto other objects, where shadow mapping is preferred [S1, unofficial].

## Background
The method originates from real-time volumetric cloud rendering pipelines, notably discussed in industry implementations such as Unreal Engine 4 and other high-fidelity cloud systems [S1, unofficial]. It is frequently contrasted with Beer's Shadow Map and Transmittance Function Mapping (TFM) in technical analyses of cloud rendering architectures [S1, unofficial].

## Sources
[S1] 体积云效果的实现，游戏世界的云合雾集, https://leihuo.163.com/institution/news/20230719/38423_1099592.html, fetched 2026-10-30 (unofficial)
[S2] PIR: Photometric Inverse Rendering with Shading Cues Modeling and Surface Reflectance Regularization, https://doi.org/10.1109/3dv66043.2025.00055, fetched 2026-10-26

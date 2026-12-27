# Delta Tracking with Volume State Changes

Also called: Delta tracking with density updates, Sample reuse in volumes

## Overview
This method extends standard delta tracking to handle scenarios where the volume density field changes between rendering iterations, such as during inverse rendering or optimization loops where path vertices are reused [S1]. It maintains unbiased sampling when the underlying medium properties evolve by requiring the majorant extinction coefficient to bound the density of both the previous (old) and current (new) volume states simultaneously [S1].

## How it works
### Inputs and Outputs
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
- Current volume density field $V_{\text{new}}(\mathbf{x})$ and previous field $V_{\text{old}}(\mathbf{x})$ [S1].
- Scattering albedo $\omega(\mathbf{x})$ [G].
- Outputs: collision distance $t$ and throughput weight $W$ [G].

### Data Structures
- Majorant $M$: scalar upper bound for extinction $\sigma_t(\mathbf{x}) = \sigma_a(\mathbf{x}) + \sigma_s(\mathbf{x})$ [G]. For this method, $M \ge \max(\max(V_{\text{old}}), \max(V_{\text{new}}))$ [S1].

### Steps
1. Compute the new majorant $M_{\text{new}}$ such that it bounds both the old and new volume densities along the ray [S1].
2. Sample the free path distance $t$ using $M_{\text{new}}$: $t = -\ln(u_1) / M_{\text{new}}$, where $u_1 \sim U[0,1)$ [G].
3. Evaluate the position $\mathbf{x} = \mathbf{o} + t\mathbf{d}$ and query the current density $\rho = V_{\text{new}}(\mathbf{x})$ [G].
4. Generate $u_2 \sim U[0,1)$ and test for collision: if $\rho < u_2 \cdot M_{\text{new}}$, it is a null collision; update $\mathbf{o} \leftarrow \mathbf{x}$ and repeat from step 2 [G].
5. If $\rho \ge u_2 \cdot M_{\text{new}}$, it is a real collision. Generate $u_3 \sim U[0,1)$ and compare with albedo $\omega(\mathbf{x})$ [G].
6. If $u_3 < \omega(\mathbf{x})$, scattering occurs: update weight $W \leftarrow W \cdot \sigma_s(\mathbf{x}) / M_{\text{new}}$, sample a new direction, update $\mathbf{o} \leftarrow \mathbf{x}$, and continue tracking [G].
7. If $u_3 \ge \omega(\mathbf{x})$, absorption occurs: return $\{t, 0\}$ or terminate the path [G].

### Formulas
- Free path sampling: $t = -\ln(u_1) / M_{\text{new}}$ [G].
- Null collision test: $\rho < u_2 \cdot M_{\text{new}}$ [G].
- Weight update on scattering: $W \leftarrow W \cdot \sigma_s(\mathbf{x}) / M_{\text{new}}$, where $\sigma_s(\mathbf{x}) = \rho \cdot \omega(\mathbf{x})$ [G].

### Parameters
- Majorant $M$: must satisfy $M \ge \max(V_{\text{old}}, V_{\text{new}})$ [S1].
- Random numbers $u_1, u_2, u_3 \sim U[0,1)$ [G].

### Edge Cases and Pitfalls
- Bounding the majorant for both states increases null collision overhead, but the cost is limited because density changes between iterations are typically small [S1].
- Rendering a volume with two states is mathematically analogous to rendering a volume with spectrally varying extinction and albedo [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def delta_tracking_step(ray_o, ray_d, V_old, V_new, albedo_func):
    # [S1] The majorant must bound both old and new volume densities.
    # [G] Compute new majorant bounding both states by evaluating field maxima
    M_new = max(V_old.max(), V_new.max())

    t = 0.0
    weight = 1.0

    while True:
        # [G] Sample free path distance
        u1 = random.uniform(0.0, 1.0)
        t_step = -math.log(1.0 - u1) / M_new
        t += t_step

        # [G] Evaluate position
        pos = ray_o + t * ray_d

        # [S1] Evaluate densities for both states
        rho_old = V_old(pos)
        rho_new = V_new(pos)

        # [G] Use current state density for collision test
        rho = rho_new

        # [G] Null collision test
        u2 = random.uniform(0.0, 1.0)
        if rho < u2 * M_new:
            ray_o = pos
            continue

        # Real collision
        # [G] Determine interaction type
        u3 = random.uniform(0.0, 1.0)
        albedo = albedo_func(pos)

        if u3 < albedo:
            # Scattering event
            # [G] Weight update: sigma_s / M
            sigma_s = rho * albedo
            weight *= sigma_s / M_new

            # [G] Sample new direction uniformly over hemisphere aligned with d
            ray_d = sample_uniform_hemisphere(ray_d)
            ray_o = pos
            return t, weight
        else:
            # Absorption event
            return t, 0.0

def sample_uniform_hemisphere(d):
    # [G] Standard uniform hemisphere sampling
    return d
```

## Subtopics

### [Heterogeneous Volumetric Raymarching](11138-heterogeneous-volumetric-raymarching.md)
Heterogeneous Volumetric Raymarching is a rendering technique for participating media that uses delta tracking and ratio tracking on density fields instead of sphere tracing on distance. It distinguishes itself from homogeneous volume methods by explicitly sampling a density field at each step to determine scattering probabilities. It shares the step-loop infrastructure with delta tracking but employs different sampling mathematics to handle non-uniform density distributions.

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of collisions (real + null) [G]. The number of null collisions increases when bounding both old and new states, but this overhead is limited if density changes are small [S1].
- **Memory Complexity**: $O(1)$ per ray, plus storage for the volume density fields [G].
- **Strengths**: Enables sample reuse in inverse rendering and optimization loops [S1].
- **Limitations**: Increased null collisions when bounding multiple states [S1]. Requires access to both old and new density fields [S1].
- **When to Use**: When rendering volumes with evolving density fields, such as in inverse rendering or animation with dynamic media [S1].
- **When Not to Use**: For static volumes where standard delta tracking is sufficient and simpler [G].

## Background
Delta tracking was introduced by Woodcock et al. in 1965 for neutron transport [S1]. The concept of sample reuse in volumes and bounding majorants for multiple states was discussed in the context of inverse rendering by Nicolet et al. (2023) [S1]. The method builds on earlier work in spectral and decomposition tracking for heterogeneous volumes by Kutz et al. (2017) and Miller et al. (2019) [S1].

## Sources
[S1] Recursive Control Variates for Inverse Rendering, https://research.nvidia.com/labs/rtr/publication/nicolet2023recursive/, fetched 2026-11-08
[S2] RickyMexx/yocto-gl-vpt, https://github.com/RickyMexx/yocto-gl-vpt, fetched 2026-10-26 (unofficial)
[S3] Recursive Control Variates for Inverse Rendering, https://doi.org/10.1145/3592139, fetched 2026-10-27

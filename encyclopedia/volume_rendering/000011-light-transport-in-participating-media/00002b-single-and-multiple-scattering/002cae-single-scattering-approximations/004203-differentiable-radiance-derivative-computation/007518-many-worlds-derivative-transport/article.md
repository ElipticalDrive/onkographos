# Many-Worlds Derivative Transport

Also called: Many-Worlds Inverse Rendering derivative, mutually exclusive surface derivative

## Overview
Many-Worlds Derivative Transport computes analytical radiance derivatives with respect to density parameters in differentiable volume rendering, forming the core mechanism of Many-Worlds Inverse Rendering [S1]. It solves gradient computation for surface-based optimization by treating potential surface interactions along a ray as mutually exclusive events rather than independent Poisson processes [S1]. Unlike Exponential Volume Rendering, which models multiple scattering events and shadowing between microflakes, this method ensures only one surface interaction occurs per ray realization, unifying visibility and shading derivatives in an extended parameter space [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{o}$, direction $\mathbf{d}$, and parameterization $\pi$ defining the occupancy field $\alpha(x)$ and orientation field $\mathbf{n}(x)$ [S1].
*   **Output:** The derivative of radiance $\partial_\pi L_1(0)$ with respect to $\pi$ [S1].

**Data Structures:**
The method operates on a ray segment $[0, s]$ [S1]. The key data structure is the sampled surface interaction, defined by distance $t$ and surface weight $S_{surf}$ [S1].

**Mathematical Formulation:**
The derivative transport equation is derived as [S1]:
$$\partial_\pi L_1(0) = \int_0^s \left( \underbrace{\partial_\pi \alpha(t) [L_0^S(t) - L_0^{\bar{S}}(t)]}_{(i)} + \underbrace{\alpha(t) \partial_\pi L_0^S(t)}_{(ii)} \right) dt$$
Where:
*   $L_0^S(t)$ is the radiance arriving at the sampled surface at distance $t$ [S1].
*   $L_0^{\bar{S}}(t)$ is the background radiance (or radiance from the unperturbed surface $\bar{S}$) [S1].
*   Term (i) is the occupancy derivative term, representing the change in visibility due to surface displacement [S1].
*   Term (ii) is the radiance derivative term, which quantifies how potential surface patches along a ray segment affect radiative transport, weighted by the probability of each patch's existence [S1].

**Algorithm Steps:**
The implementation follows a Monte Carlo estimation strategy, distinguishing between the Primal pass (radiance estimation) and the Backward pass (gradient computation) [S1].
1.  **Sample Surface Interaction:** Generate a random value to sample a surface interaction along the ray segment $[0, s]$, yielding distance $t$ and surface weight $S_{surf}$ [S1].
2.  **Determine Mode:** Check if the current execution is in "Primal" or "Backward" mode [S1].
3.  **Compute Weight:**
    *   If **Primal**: Set weight $w = S_{surf} / s$ [S1].
    *   If **Backward**: Set weight $w = S_{surf}$ to enable derivative propagation without dividing by $s$ [S1].
4.  **Advance Ray:** Update the ray origin to the sampled surface location: $\mathbf{x}' = \mathbf{o} + t \cdot \mathbf{d}$ [S1].
5.  **Sample BRDF:** At $\mathbf{x}'$, sample the BRDF for the outgoing direction $\mathbf{d}'$ given incoming direction $-\mathbf{d}$ [G].
6.  **Evaluate Occupancy:** Query the occupancy field at $\mathbf{x}'$ to get $\alpha(\mathbf{x}')$ [S1].
7.  **Compute Foreground Radiance:** Calculate the foreground radiance $L_{fg}$:
    $$L_{fg} = L_e(\mathbf{x}', -\mathbf{d}) + L_{i_k}(\mathbf{x}', \mathbf{d}', \mathbf{d}_{mw}, \mathbf{d} + 1) \cdot f_r$$
    Where $L_e$ is emitted radiance, $L_{i_k}$ is indirect illumination, and $f_r$ is the BRDF value [S1].
8.  **Composite Result:** Interpolate between background radiance $L_{bg}$ and foreground radiance $L_{fg}$ using occupancy, then apply the weight:
    $$L_{out} = L_{bg} \cdot (1 - \alpha(\mathbf{x}')) + L_{fg} \cdot \alpha(\mathbf{x}') \cdot w$$
9.  **Return:** Return $L_{out}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_surface(rand_val, segment_length):
    """Uniformly samples a point along the ray segment [0, segment_length].
    Returns distance t and a surface weight factor S_surf."""
    t = rand_val * segment_length
    S_surf = 1.0  # Placeholder for surface area/weight factor [G]
    return t, S_surf

def sample_brdf(point, incoming_dir):
    """Standard Monte Carlo BRDF sampler. Returns outgoing direction and pdf/weight."""
    # Standard hemisphere sampling for diffuse approximation [G]
    outgoing_dir = random_hemisphere_sample(incoming_dir)
    return outgoing_dir, 1.0

def many_worlds_derivative_transport(ray_o, ray_d, s, params, mode):
    # 1. Sample surface interaction along [0, s]
    t, S_surf = sample_surface(random(), s)

    # 2 & 3. Compute weight based on mode
    if mode == "Primal":
        weight = S_surf / s
    else:
        # Backward pass: derivative propagation without dividing by s [S1]
        weight = S_surf

    # 4. Advance ray to sampled surface
    x_prime = ray_o + t * ray_d

    # 5. Sample BRDF
    d_prime, brdf_weight = sample_brdf(x_prime, -ray_d)

    # 6. Evaluate occupancy
    occupancy = params.alpha(x_prime)

    # 7. Compute foreground radiance
    L_fg = params.emitted_radiance(x_prime, -ray_d) + \
           params.indirect_radiance(x_prime, d_prime, ray_d, 1) * brdf_weight

    # 8. Composite with background
    L_bg = params.background_radiance(ray_o, ray_d)
    return L_bg * (1.0 - occupancy) + L_fg * occupancy * weight
```

**Parameters and Edge Cases:**
*   **Sampling Strategy:** For Term (i), which involves the unknown quantity $L_0^S(t) - L_0^{\bar{S}}(t)$, uniform sampling along the ray is required because there are no known factors (like transmittance) to guide importance sampling [S1].
*   **Interior Topology:** The method does not robustly handle interior topological changes (e.g., creating holes) because derivatives extend only to the exterior of the surface $\bar{S}$, leaving the interior unsupervised [S1].
*   **Empty Regions:** Regions with $\alpha(x) \approx 0$ are rarely sampled, creating a "chicken-and-egg" problem where surfaces cannot be placed in empty space without explicit visits [S1].

## Subtopics

### Many-Worlds Sampling Strategy
A Monte Carlo sampling strategy specifically for estimating Term (i) of the many-Worlds derivative transport equation, which involves the unknown quantity $L_0^S(t) - L_0^{\bar{S}}(t)$ [S1]. Unlike Inverse Volume Rendering, which samples proportional to pure transmittance $T(t)$ to handle empty regions, Many-Worlds Transport has no transmittance term in its derivative formulation. Consequently, the optimal strategy is to uniformly pick points along the ray, as there are no remaining known factors to guide sampling [S1].

## Operating characteristics
**Time and Memory Complexity:**
The method avoids the computational cost of multi-scattering chains inherent in Exponential Volume Rendering, where interactions are treated as independent Poisson processes [S1]. By treating interactions as mutually exclusive, it limits scattering to a single event per ray, reducing computational overhead compared to volume models that diffuse interactions into microflakes [S1].

**Strengths and Limitations:**
*   **Strengths:** It unifies visibility and shading derivatives in an extended parameter space, which is impossible on the surface $\bar{S}$ alone where these derivatives are defined on different domains [S1]. It matches the optimization behavior of surface differentiation algorithms near the surface without requiring explicit silhouette sampling [S1].
*   **Limitations:** It struggles with interior topological changes (e.g., hole creation) due to the lack of supervision in the interior of $\bar{S}$ [S1]. Optimization can stall if lighting conditions are unfavorable for shading derivatives to bend the surface inward [S1].

## Background
The method originates from "Many-Worlds Inverse Rendering" [S1]. It addresses limitations in prior geometry differentiation work, which required separate algorithms for visibility and shading derivatives [S1]. By extending the formulation to an occupancy field parameterized by $\pi$, it allows for the optimization of surface positions and orientations jointly. The approach contrasts with Exponential Volume Rendering [Bitterli et al. 2018] by enforcing mutual exclusivity of surface events, providing a more physically interpretable optical model for inverse rendering tasks [S1].

## Sources
[S1] Many-Worlds Inverse Rendering, https://doi.org/10.1145/3767318, fetched 2026-10-26

# TensoIR Incident Illumination Calculation

Also called: Light visibility and indirect illumination

## Overview
This method computes the incident illumination $L_i(\hat{\mathbf{x}}, \boldsymbol{\omega}_i)$ at a surface point $\hat{\mathbf{x}}$ for a direction $\boldsymbol{\omega}_i$ by combining direct lighting with physically-based indirect effects [S1]. It solves the problem of accurately modeling secondary shading in inverse rendering by performing online Monte Carlo integration via tensor factorization, avoiding the prohibitive computational costs of previous NeRF-based methods [S1].

## How it works
**Inputs:**
*   Surface point position $\hat{\mathbf{x}}$ [S1].
*   Incident direction $\boldsymbol{\omega}_i$ [S1].
*   Radiance field parameters (tensor factors) [S1].
*   Spherical Gaussian (SG) parameters for the environment map [S1].
*   Number of secondary rays $N$ (for Monte Carlo integration) [S1].

**Outputs:**
*   Incident illumination $L_i(\hat{\mathbf{x}}, \boldsymbol{\omega}_i)$ [S1].

**Data Structures:**
*   **Spherical Gaussians (SG):** The direct illumination environment map is represented as a mixture of SGs [S1].
*   **Radiance Field:** The tensorial representation stores volume density and color, allowing efficient evaluation of transmittance $T$ and color $C_{\text{RF}}$ along any ray [S1].

**Formulas:**
The incident illumination is the sum of direct and indirect components [S1]:
$$L_i(\hat{\mathbf{x}}, \boldsymbol{\omega}_i) = V(\hat{\mathbf{x}}, \boldsymbol{\omega}_i)L_d(\boldsymbol{\omega}_i) + L_{\text{ind}}(\hat{\mathbf{x}}, \boldsymbol{\omega}_i) \quad (7)$$
where $V$ is light visibility, $L_d$ is direct illumination, and $L_{\text{ind}}$ is indirect illumination [S1].

Visibility and indirect illumination are derived directly from the radiance field [S1]:
$$V(\hat{\mathbf{x}}, \boldsymbol{\omega}_i) = T(\hat{\mathbf{x}}, \boldsymbol{\omega}_i), \quad L_{\text{ind}}(\hat{\mathbf{x}}, \boldsymbol{\omega}_i) = C_{\text{RF}}(\hat{\mathbf{x}}, \boldsymbol{\omega}_i) \quad (8)$$
Here $T(\hat{\mathbf{x}}, \boldsymbol{\omega}_i)$ is the volume transmittance of the final point sampled on the secondary ray $\mathbf{r}_i(t) = \hat{\mathbf{x}} + t\boldsymbol{\omega}_i$, and $C_{\text{RF}}(\hat{\mathbf{x}}, \boldsymbol{\omega}_i)$ is the radiance field color along that ray [S1].

**Steps:**
1.  **Sample Secondary Rays:** During training, generate $N$ secondary rays from each surface point $\hat{\mathbf{x}}$ using stratified sampling [S1].
2.  **Evaluate Direct Illumination:** For each ray direction $\boldsymbol{\omega}_i$, compute $L_d(\boldsymbol{\omega}_i)$ by evaluating the mixture of SGs [S1]. SGs are used solely for compact parameterized representation, not for closed-form integral approximation [S1].
3.  **Compute Visibility:** Evaluate the volume transmittance $T(\hat{\mathbf{x}}, \boldsymbol{\omega}_i)$ along the secondary ray $\mathbf{r}_i(t) = \hat{\mathbf{x}} + t\boldsymbol{\omega}_i$ to the final sampled point [S1].
4.  **Compute Indirect Illumination:** Evaluate the radiance field color $C_{\text{RF}}(\hat{\mathbf{x}}, \boldsymbol{\omega}_i)$ along the same secondary ray using the radiance field rendering equation directly [S1].
5.  **Combine Components:** Calculate the incident illumination for each ray using Equation (7) [S1].
6.  **Monte Carlo Integration:** Average the incident illumination values over the $N$ sampled rays to approximate the physically-based rendering integral [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_incident_illumination(surface_point, radiance_field, sg_env_map, num_samples):
    """
    Computes incident illumination L_i at surface_point for directions sampled
    via stratified sampling, using the radiance field for visibility and indirect light.
    """
    def stratified_sample_hemisphere(n, normal):
        # Standard stratified sampling over the hemisphere aligned with normal
        return [sample_hemisphere_stratified(n, normal) for _ in range(n)]

    def evaluate_spherical_gaussians(direction, sg_map):
        # Sum contributions of all SGs in the mixture at the given direction
        return sum(sg.evaluate(direction) for sg in sg_map)

    total_illumination = 0.0
    directions = stratified_sample_hemisphere(num_samples, surface_point.normal)
    
    for omega_i in directions:
        # 1. Direct Illumination from SGs
        L_d = evaluate_spherical_gaussians(omega_i, sg_env_map)
        
        # 2. Compute Visibility (Transmittance) via standard volume rendering accumulation
        T = 1.0
        for t in ray_samples:
            sigma = radiance_field.eval_density(surface_point, t, omega_i)
            T *= exp(-sigma * delta_t)
            
        # 3. Compute Indirect Illumination (Radiance Color) via standard volume rendering accumulation
        C_RF = 0.0
        T_acc = 1.0
        for t in ray_samples:
            sigma = radiance_field.eval_density(surface_point, t, omega_i)
            C = radiance_field.eval_color(surface_point, t, omega_i)
            w = T_acc * (1.0 - exp(-sigma * delta_t))
            C_RF += w * C
            T_acc *= exp(-sigma * delta_t)
            
        # 4. Combine: L_i = V * L_d + L_ind, where V = T, L_ind = C_RF
        L_i = T * L_d + C_RF
        total_illumination += L_i
        
    # Monte Carlo integration: average over samples
    return total_illumination / num_samples
```

**Parameters:**
*   `num_samples`: Number of secondary rays for Monte Carlo integration. Not given in the sources.
*   SG parameters: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Computational Cost:** Previous NeRF-based methods found this process expensive, requiring 128 TPUs or days of offline pre-computation with extra MLPs [S1]. TensoIR avoids this by performing the calculation online using efficient tensor factorization [S1].
*   **SG Usage:** Unlike previous methods that use SGs for closed-form integral approximation, TensoIR uses SGs solely for compact representation [S1].

## Subtopics

### TensoIR Second-Bounce Ray Marching
This variant refers to the specific implementation of the Monte Carlo integration step where multiple secondary rays are marched from each surface point $\hat{\mathbf{x}}$ during training [S1]. It uses stratified sampling for the secondary rays [S1]. For each ray, it obtains direct illumination from Spherical Gaussians (SGs) and computes visibility $T(\hat{\mathbf{x}}, \boldsymbol{\omega}_i)$ and indirect illumination $C_{\text{RF}}(\hat{\mathbf{x}}, \boldsymbol{\omega}_i)$ using the radiance field rendering equation directly [S1]. This approach is notable because it performs second-bounce ray marching online, achieving higher accuracy than previous methods that required 128 TPUs or days of offline pre-computation with extra MLPs [S1].

## Operating characteristics
*   **Time Complexity:** The method is efficient enough to be performed online during training, unlike previous NeRF-based methods [S1]. This efficiency is attributed to the highly efficient tensor factorization-based representation [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Achieves higher accuracy than methods using offline pre-computation or heavy hardware requirements [S1].
*   **Strengths:** Online computation of physically-based rendering integral; avoids expensive offline pre-computation or massive hardware requirements (128 TPUs); no extra MLPs required for this step [S1].
*   **Limitations:** Requires a radiance field representation that supports efficient transmittance and color evaluation along arbitrary rays [S1].
*   **When to use:** When accurate secondary shading is required and online computation via tensor factorization is preferred over offline pre-computation or massive parallel hardware [S1].
*   **When not to use:** Not given in the sources.

## Background
The method originates from the TensoIR paper, which introduces a tensorial inverse rendering framework [S1]. It addresses the limitations of previous NeRF-based inverse rendering methods that struggled with the computational cost of physically-based rendering integrals [S1]. By leveraging tensor factorization, TensoIR enables efficient online computation of incident illumination, including indirect effects, without the need for extra MLPs or offline pre-computation [S1].

## Sources
[S1] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26

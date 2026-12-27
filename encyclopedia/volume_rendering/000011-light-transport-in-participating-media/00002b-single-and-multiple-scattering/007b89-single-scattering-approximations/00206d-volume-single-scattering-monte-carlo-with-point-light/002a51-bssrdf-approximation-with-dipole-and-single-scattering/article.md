# BSSRDF Approximation with Dipole and Single Scattering

Also called: BSSRDF Model with Dipole Diffusion Approximation, BSSRDF Rendering with Dipole Diffusion and Single Scattering, BSSRDF approximation, Dipole BSSRDF, First-order scattering, Hanrahan and Krueger extension, Practical Model for Subsurface Light Transport, Single Scattering Term

## Overview
This method approximates subsurface light transport in translucent media by combining a dipole diffusion model for multiple scattering with a single-scattering term, treating light entry and exit as surface phenomena to avoid the cost of full volumetric path tracing [S1, S2, unofficial]. It solves the problem of rendering highly scattering materials (e.g., skin, marble, milk) by integrating incident radiance over a surface area using the Bidirectional Surface Scattering Reflectance Distribution Function (BSSRDF), distinguishing itself from pure BRDF methods by allowing light to enter and exit at different positions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Surface intersection point $x_o$, outgoing direction $\omega_o$, incoming direction $\omega_i$, incident radiance $L_i(x_i, \omega_i)$, material properties ($\sigma_a, \sigma_s, \sigma_t, \eta, g$), and random number $\xi \in ]0, 1]$ [S1, S2, unofficial].
*   **Outputs:** Outgoing radiance $L_o(x_o, \omega_o)$ [S1, unofficial].

**Data Structures:**
No specific complex data structures are required beyond standard vector/point types [G]. Material properties are stored as scalars:
*   $\sigma_a$: Absorption coefficient [S1, unofficial].
*   $\sigma_s$: Scattering coefficient [S1, unofficial].
*   $\sigma_t = \sigma_s + \sigma_a$: Extinction coefficient [S1, unofficial].
*   $\eta$: Relative index of refraction [S1, unofficial].
*   $g$: Mean cosine of scattering angle [S1, unofficial].
*   Derived: $\sigma_{t0} = \sigma_s(1-g) + \sigma_a$ (Reduced extinction coefficient) [S1, unofficial].
*   Derived: $D = \frac{1}{3\sigma_{t0}}$ (Diffusion constant) [S1, unofficial].
*   Derived: $\sigma_{tr} = \sqrt{3\sigma_a \sigma_{t0}}$ (Effective transport coefficient) [S1, unofficial].

**Steps:**

1.  **Sample Scattering Distance:**
    For single scattering evaluation, pick a random distance $s_{0o}$ along the refracted outgoing ray [S1, unofficial].
    $$ s_{0o} = \frac{\ln(\xi)}{\sigma_t(x_o)} $$
    where $\xi \in ]0, 1]$ is a uniformly distributed random number [S1, unofficial].
    *Note: Some implementations use the reduced scattering coefficient $\sigma_{tr}$ for this distance calculation in specific single-scattering variants:*
    $$ d = \frac{-\ln(u)}{\sigma_{tr}} $$
    where $u$ is a unit uniform random variable [S2, unofficial].

2.  **Compute Refracted Incoming Distance ($s_{0i}$):**
    Approximate the refracted distance $s_{0i}$ for shadow rays that do not refract at the surface (assuming the light source is far away compared to the mean free path) using Snell's law [S1, unofficial]:
    $$ s_{0i} = s_i \frac{|\omega_i \cdot n_i|}{\sqrt{1 - (\eta^2 (1 - |\omega_i \cdot n(x_i)|^2))}} $$
    where $s_i$ is the observed distance, $\eta$ is the index of refraction, $n_i$ is the normal at the outgoing point, and $n(x_i)$ is the normal at the incoming point [S1, unofficial].

3.  **Compute Outscattered Radiance:**
    The single scattering term $L_o^{(1)}(x_o, \omega_o)$ is computed as [S1, unofficial]:
    $$ L_o^{(1)}(x_o, \omega_o) = \frac{\sigma_s(x_o) F p(\omega_i \cdot \omega_o)}{\sigma_{tc}} e^{-s_{0i} \sigma_t(x_i)} e^{-s_{0o} \sigma_t(x_o)} L_i(x_i, \omega_i) $$
    where:
    *   $\sigma_s$ is the scattering coefficient [S1, unofficial].
    *   $F = F_t(\eta, \omega_o) F_t(\eta, \omega_i)$ is the product of Fresnel transmission terms [S1, unofficial].
    *   $p(\omega_i \cdot \omega_o)$ is the phase function [S1, unofficial].
    *   $\sigma_{tc}$ is the total cross section (often equivalent to $\sigma_t$ in this context) [S1, unofficial].
    *   $s_{0i}$ is the refracted distance through the material [S1, unofficial].
    *   $s_{0o}$ is the distance along the outgoing ray [S1, unofficial].
    *   $L_i$ is the incident radiance [S1, unofficial].

    *Alternative Single Scattering BRDF Approximation:*
    $$ f_r^{(1)}(x, \omega_i, \omega_o) = \frac{\alpha F p(\omega_{i0} \cdot \omega_{o0})}{|n \cdot \omega_i| + |n \cdot \omega_o'|} $$
    where $\alpha$ is the albedo [S1, unofficial].

4.  **Dipole Diffusion Component (Implicit in BSSRDF):**
    The full BSSRDF $S$ includes a diffuse component $R_d$ derived from the dipole solution to the diffusion equation [S1, unofficial]. The diffuse reflectance $R_d(r)$ at distance $r = \|x_s - x_i\|$ is given by [S1, unofficial]:
    $$ R_d(r) = -D \frac{(\vec{n} \cdot \nabla \phi)(x_s)}{d\Phi_i(x_i)} $$
    The fluence $\phi(x)$ for a dipole source (real source at $r_d$ and virtual source at $r_v$) is [S1, unofficial]:
    $$ \phi(x) = \frac{\Phi e^{-\sigma_{tr} r_d}}{4\pi D r_d} - \frac{\Phi e^{-\sigma_{tr} r_v}}{4\pi D r_v} $$
    where $r_d$ is the distance to the real source and $r_v$ is the distance to the virtual source [S1, unofficial]. The real source is typically placed at distance $1/\sigma_{t0}$ below the surface [S1, unofficial].

5.  **Integration:**
    The total outgoing radiance is computed by integrating the incident radiance over the incoming directions and surface area $A$ [S1, unofficial]:
    $$ L_o(x_o, \omega_o) = \int_A \int_{2\pi} S(x_i, \omega_i; x_o, \omega_o) (\omega_i \cdot \omega_o) L_i(x_i, \omega_i) d\omega_i dA(x_i) $$
    In practice, this is estimated by Monte Carlo sampling of surface points $x_i$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_bssrdf_radiance(x_o, omega_o, omega_i, L_i, sigma_a, sigma_s, eta, g, xi):
    # Derived material properties
    sigma_t = sigma_s + sigma_a
    sigma_t0 = sigma_s * (1 - g) + sigma_a
    D = 1.0 / (3.0 * sigma_t0)
    sigma_tr = math.sqrt(3.0 * sigma_a * sigma_t0)
    
    # 1. Sample single scattering distance
    s_0o = math.log(xi) / sigma_t
    
    # 2. Compute refracted incoming distance using Snell's law approximation
    # s_i is the observed distance to the light source
    s_i = distance_to_light_source()
    n_i = surface_normal_at_outgoing_point()
    n_xi = surface_normal_at_incoming_point()
    s_0i = s_i * abs(dot(omega_i, n_i)) / math.sqrt(1.0 - (eta**2 * (1.0 - dot(omega_i, n_xi)**2)))
    
    # 3. Compute Fresnel transmission product
    F = fresnel_transmission(eta, omega_o) * fresnel_transmission(eta, omega_i)
    
    # 4. Compute single scattering term
    phase = phase_function(dot(omega_i, omega_o))
    sigma_tc = sigma_t  # Total cross section approximated as extinction coefficient
    L_single = (sigma_s * F * phase / sigma_tc) * math.exp(-s_0i * sigma_t) * math.exp(-s_0o * sigma_t) * L_i
    
    # 5. Compute dipole diffusion term (simplified for semi-infinite plane)
    r_d = 1.0 / sigma_t0  # Distance to real source
    r_v = r_d + 2.0 * thickness  # Distance to virtual source (thickness = distance to surface)
    phi_real = math.exp(-sigma_tr * r_d) / r_d
    phi_virt = math.exp(-sigma_tr * r_v) / r_v
    phi = (1.0 / (4.0 * math.pi * D)) * (phi_real - phi_virt)
    
    # Gradient of fluence at surface for diffuse reflectance
    dphi_dn = -sigma_tr * phi  # Approximation for normal gradient at surface
    R_d = -D * dphi_dn / incident_flux
    
    # 6. Combine and return
    return L_single + R_d
```

**Parameters:**
*   $\sigma_a$: Absorption coefficient [S1, unofficial].
*   $\sigma_s$: Scattering coefficient [S1, unofficial].
*   $\eta$: Index of refraction [S1, unofficial].
*   $g$: Mean cosine of scattering angle [S1, unofficial].
*   Typical values: Not given in the sources [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Hair Darkness:** The hair at the back of the head appears slightly darker in BSSRDF simulations compared to full Monte Carlo, attributed to the forced $1/\sigma_{t0}$ distance in the diffusion approximation [S1, unofficial].
*   **High Albedo:** Single scattering approximation is only suitable for translucent objects with low to moderate albedo (e.g., jade) [S2, unofficial].
*   **Curved Surfaces:** Special care must be taken in the presence of highly curved surfaces [S1, unofficial].
*   **Singularities:** The diffusion term is evaluated with a minimum distance of $1/\sigma_{t0}$ to eliminate singularities at sharp edges where the source can be placed arbitrarily close to $x_o$ [S1, unofficial].

## Subtopics

### [BSSRDF Model](6674-bssrdf-model.md)
The BSSRDF (Bidirectional Surface Scattering Reflectance Distribution Function) model approximates subsurface light transport in highly scattering translucent media by treating light entry and exit as surface phenomena, thereby avoiding the computational cost of volumetric path tracing. It formulates the subsurface light transport problem as a surface integral to compute the appearance of translucent objects. Choose this when rendering materials like skin, marble, or milk where light penetrates the surface and scatters internally. Link: [BSSRDF Model](6674-bssrdf-model.md).

### [Tabulated BSSRDF](13778-tabulated-bssrdf.md)
The Tabulated BSSRDF method approximates the single-scattering profile $S_r$ for subsurface scattering by precomputing a lookup table parameterized by albedo $\rho$ and optical radius $r_{optical}$. It reduces the full five-dimensional BSSRDF $S_r(\eta, g, \rho, \sigma_t, r)$ by fixing the refractive index $\eta$ and asymmetry coefficient $g$, and merging the extinction coefficient $\sigma_t$ and distance $r$ into the dimensionless optical radius $r_{optical} = \sigma_t r$. Choose this when performance is critical and material parameters are limited to a discrete set. Link: [Tabulated BSSRDF](13778-tabulated-bssrdf.md).

## Operating characteristics
*   **Time Complexity:** Significantly faster than full Monte Carlo volumetric path tracing [S1, unofficial]. Rendering time for milk glass was 4 minutes for BSSRDF vs. 2 minutes for diffuse (BRDF) rendering in the cited example, and much faster than the 1250 minutes for full Monte Carlo [S1, unofficial].
*   **Memory Complexity:** Low, as it does not require storing photon maps or full 3D material descriptions [S1, unofficial].
*   **Strengths:** Captures the true appearance of translucent materials (marble, cloth, paper, skin, milk, cheese, bread, meat, fruits, plants, fish, ocean water, snow) [S1, unofficial]. Efficiently handles global illumination and caustics in combination with surface reflections [S1, unofficial].
*   **Limitations:** Approximation errors in highly curved regions or high albedo materials if single scattering is used alone [S1, S2, unofficial]. Accuracy depends on the validity of the diffusion approximation (highly scattering media) [S1, unofficial].
*   **When to use:** Rendering translucent objects with subsurface scattering effects where full volumetric simulation is too expensive [G].
*   **When not to use:** Materials with very low scattering (highly transparent or opaque) where BRDF is sufficient, or materials with high albedo if only single scattering is implemented [S2, unofficial].

## Background
The model was presented in a paper for the SIGGRAPH conference proceedings, funded by NSF (IIS-0085864) and DARPA (DABT63-95-C-0085) [S1, unofficial]. It builds on the radiative transport equation and the diffusion approximation, which assumes that light distribution in highly scattering media tends to become isotropic [S1, unofficial]. The diffusion equation is derived from a two-term expansion of radiance involving radiant fluence and vector irradiance [S1, unofficial]. The dipole solution uses a real and virtual point source to satisfy boundary conditions at the surface of a semi-infinite medium [S1, unofficial].

## Sources
[S1] Practical Model for Subsurface Light Transport, https://www.scribd.com/document/904578145/A-Practical-Model-for-Subsurface-Light-Transport, fetched 2026-10-29 (unofficial)
[S2] [GAPT Series - 10] Rendering Effects - Daqi's Blog, https://dqlin.xyz/tech/2017/06/30/10_fx/, fetched 2026-10-29 (unofficial)

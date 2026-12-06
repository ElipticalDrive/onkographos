# WKB Path Integration Rendering

Also called: Path Integration Rendering Algorithm

## Overview
WKB Path Integration Rendering is a multiple scattering approximation that computes total radiance by analytically integrating scattered light along "most probable paths" (MPPs) using the WKB approximation, rather than relying on brute-force Monte Carlo ray tracing [S1]. It separates radiance into unscattered, singly scattered, and multiply scattered components, handling the exponential growth of scattered rays via analytic integration to efficiently simulate dense participating media [S1].

## How it works
The algorithm computes the total radiance $L(\mathbf{x}, \vec{\omega})$ at an observation point $\mathbf{x}$ in direction $\vec{\omega}$ as the sum of unscattered ($L_{un}$), scattered ($L_{sc}$), and emitted ($L_e$) components [S1]. The scattered component is further divided into singly scattered ($L_{ssc}$) and multiply scattered ($L_{msc}$) contributions [S1].

### Inputs and Outputs
*   **Inputs**: Volume density field, absorption coefficient $a(\mathbf{x})$, scattering coefficient $b(\mathbf{x})$, extinction coefficient $c(\mathbf{x}) = a(\mathbf{x}) + b(\mathbf{x})$, phase function $P$, light source definitions (position, radiant exitance $L_{light}$), viewing ray origin $\mathbf{x}$ and direction $\vec{\omega}$, number of quasi-MPPs $n_w$, and sampling step $d\ell$ [S1].
*   **Outputs**: Total radiance $L(\mathbf{x}, \vec{\omega})$ [S1].

### Data Structures
*   **Spatial Data Structure**: Stores precomputed light attenuation for each light source. Examples include an octree or deep shadow map [S1].
*   **Quasi-MPPs**: A set of $n_w$ paths, each defined by a starting point, direction, and total length/variability parameter $\ell$ [S1].

### Parameters
*   $n_w$: The number of "quasi-MPPs" (most probable paths) with different total lengths to sum their contributions. This is a free parameter estimated based on density and optical properties [S1].
*   $d\ell$: The sampling length step along the paths [S1].
*   $\ell$: The total spatial variability or arclength of a path. This is a free parameter; the true MPP requires searching for minimal effective attenuation, which is expensive. A naive approach estimates $\ell$ by raymarching along three axes and diagonals [S1].

### Formulas
1.  **Unscattered Radiance** from the $i^{th}$ light source [S1]:
    $$L_{un}^i(\mathbf{x}, \vec{\omega}) = L_{light}^i(\mathbf{x}, \vec{\omega}) \exp\left(-\int_0^\infty c(\mathbf{x} - \vec{\omega} s) ds\right)$$
    where $L_{light}^i$ is the radiant exitance [S1].

2.  **Source Term for Scattered Radiance** [S1]:
    $$Q_s(\mathbf{x}, \vec{\omega}) = a(\mathbf{x}) L_e(\mathbf{x}, \vec{\omega}) + b(\mathbf{x}) \sum_i^{allNlights} P(\vec{\omega}, \vec{\omega}_i) L_{un}^i(\mathbf{x}, \vec{\omega}_i)$$
    where $a$ is the absorption coefficient, $b$ is the scattering coefficient, and $P$ is the phase function [S1].

3.  **Singly Scattered Radiance** [S1]:
    $$L_{ssc}(\mathbf{x}, \vec{\omega}) = \int_0^\infty Q_S(\mathbf{x} - s\vec{\omega}, \vec{\omega}) \exp\left(-\int_0^s ds' c(\mathbf{x} - (s - s')\vec{\omega})\right) ds$$

4.  **Multiply Scattered Radiance** [S1]:
    $$L_{msc}(\mathbf{x}, \vec{\omega}) = \sum_{i=1}^{n_w} \int_{4\pi} d\omega'' \int_0^\infty ds_i \{Q_S(\mathbf{x}'', \vec{\omega}'') \times w[\mathbf{x}''] \times P_{MS}(\theta, \ell)\}$$
    where $\mathbf{x}'' = \mathbf{x} + \mathbf{d}(\ell)$ is an intermediate point on the curved path [S1].

5.  **Weight for Scattered Radiance** [S1]:
    $$w[\mathbf{x}''] = \exp(-c(\mathbf{x}'')\ell/b(\mathbf{x}'')) \times (\exp(\ell) - 1)$$
    The first term represents ray intensity at a sampling point; the second term represents the number of rays propagating along the path, which grows exponentially [S1].

6.  **Total Radiance with Diffuse Boundary Sources** [S1]:
    $$L(\mathbf{x}, \vec{\omega}) = \exp\left\{-\int_0^{s_{boundary}} ds' c(\mathbf{x} - \vec{\omega}(s - s'))\right\} L_d(\vec{\omega}) + \sum_{n_w} \int_{4\pi} d\omega'' w_b[\mathbf{x}'] P_{MS}(\theta, \ell_b) L_d(\vec{\omega}'')$$
    where $L_d$ is diffuse radiance [S1].

7.  **Weight for Diffuse Light Source Contribution** [S1]:
    $$w_b[\mathbf{x}'] = \exp(-c\ell_b/b) \times (\exp(\ell_b) - 1)$$
    where $\ell_b$ is the number of scattering events when the path reached the boundary $\mathbf{x}'$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def wkb_path_integration_rendering(volume, lights, x, omega, n_w, dl):
    """
    Renders radiance at point x in direction omega using WKB Path Integration.
    
    Args:
        volume: Object providing density, a(x), b(x), c(x), phase function P.
        lights: List of light sources with radiant exitance L_light.
        x: Starting point (camera ray intersection with volume).
        omega: Viewing direction.
        n_w: Number of quasi-MPPs.
        dl: Sampling length step.
        
    Returns:
        Total radiance L.
    """
    
    # --- Preprocessing ---
    # Compute light attenuation for each light source and store in spatial structure
    attenuation_maps = {}
    for light in lights:
        # Ray march through volume to compute attenuation
        # Store in octree or deep shadow map
        attenuation_maps[light.id] = compute_attenuation_map(volume, light)

    # --- Unscattered and Singly Scattered Radiance (Direct) ---
    L_direct = 0.0
    
    # Iterate through sample points along the viewing ray
    for s in range(0, volume_depth, step_size):
        point = x + omega * s
        
        # Compute unscattered radiance from all lights
        L_un = 0.0
        for light in lights:
            # Get precomputed attenuation or compute on fly
            # L_light is radiant exitance
            L_light_val = light.get_radiant_exitance(point, omega)
            
            # Attenuation integral from point to infinity along -omega
            # In practice, integrated via precomputed map or ray march
            tau = compute_optical_depth(volume, point, -omega)
            
            L_un += L_light_val * exp(-tau)
            
        # Compute source term Q_s
        # L_e is emitted radiance (0 if no emission)
        L_e = volume.get_emission(point)
        a = volume.get_absorption(point)
        b = volume.get_scattering(point)
        
        Q_s = a * L_e
        for light in lights:
            # Phase function P(omega, omega_i)
            # omega_i is direction from point to light
            omega_i = light.get_direction(point)
            P_val = volume.get_phase_function(omega, omega_i)
            Q_s += b * P_val * L_un # Simplified: assuming L_un is aggregated or per-light
            
        # Integrate singly scattered radiance (Equation 17)
        # This requires integrating Q_s along the ray with attenuation
        # For implementation, this is often done via ray marching accumulation
        L_direct += compute_singly_scattered_contribution(Q_s, volume, point, omega)

    # --- Multiply Scattered Radiance (Indirect) ---
    L_indirect = 0.0
    
    # Choose n_w quasi-MPPs with different total lengths/variabilities
    # Estimate lengths via raymarching along 3 axes and diagonals [S1]
    quasi_mpps = estimate_quasi_mpps(volume, x, n_w)
    
    for mpp in quasi_mpps:
        # Iterate through sample points along the MPP
        for l in range(0, mpp.total_length, dl):
            # Find ds and point x'' on the path (Equation 8 reference)
            # x'' = x + d(l)
            x_prime = mpp.get_point(l)
            
            # Compute source term Q_s at x_prime
            # Note: Q_s depends on unscattered light from lights to x_prime
            Q_s_prime = 0.0
            L_e_prime = volume.get_emission(x_prime)
            a_prime = volume.get_absorption(x_prime)
            b_prime = volume.get_scattering(x_prime)
            
            Q_s_prime += a_prime * L_e_prime
            
            for light in lights:
                L_light_val = light.get_radiant_exitance(x_prime, -mpp.direction)
                # Attenuation from light to x_prime
                tau_light = compute_optical_depth(volume, x_prime, -mpp.direction)
                L_un_light = L_light_val * exp(-tau_light)
                
                omega_i = light.get_direction(x_prime)
                P_val = volume.get_phase_function(mpp.direction, omega_i)
                Q_s_prime += b_prime * P_val * L_un_light
                
            # Compute weight w[x''] (Equation 19)
            # w[x''] = exp(-c(x'') * l / b(x'')) * (exp(l) - 1)
            c_prime = volume.get_extinction(x_prime)
            weight = exp(-c_prime * l / b_prime) * (exp(l) - 1)
            
            # Integrate scattered radiance contribution over directions and path
            # Equation 18: integral over 4pi and ds_i
            # In practice, this is approximated by sampling directions Omega
            for omega_sample in sample_directions(4*pi):
                # P_MS(theta, l) is the multiple scattering phase function
                P_MS_val = volume.get_multiple_scattering_phase_function(omega_sample, mpp.direction, l)
                
                # Contribution
                contribution = Q_s_prime * weight * P_MS_val
                
                # Integrate over ds_i (sum over path steps)
                L_indirect += contribution * dl

    # --- Diffuse Boundary Contributions ---
    # Add diffuse light source contributions (Equation 20)
    # This involves boundary points x' and weight w_b
    for boundary_point in volume.get_boundary_points():
        # Compute weight w_b (Equation 21)
        # l_b is number of scattering events to reach boundary
        l_b = compute_scattering_events_to_boundary(volume, x, boundary_point)
        c_b = volume.get_extinction(boundary_point)
        b_b = volume.get_scattering(boundary_point)
        
        w_b = exp(-c_b * l_b / b_b) * (exp(l_b) - 1)
        
        # Integrate over diffuse directions
        for omega_d in sample_directions(4*pi):
            L_d = volume.get_diffuse_boundary_radiance(omega_d)
            P_MS_val = volume.get_multiple_scattering_phase_function(omega_d, mpp.direction, l_b)
            
            # Attenuation from boundary to x
            tau_boundary = compute_optical_depth(volume, boundary_point, x - boundary_point)
            
            L_indirect += exp(-tau_boundary) * L_d * w_b * P_MS_val * dl

    # --- Total Radiance ---
    L_total = L_direct + L_indirect
    
    return L_total
```

### Edge Cases and Pitfalls
*   **Path Length Estimation**: The total length of the path (arclength $S$ or spatial variability $\ell$) is a free parameter. Finding the true MPP requires searching among paths with different lengths for minimal effective attenuation, which is expensive. The algorithm uses a naive approach of estimating total length via raymarching along three axes and diagonals [S1].
*   **Exponential Growth**: The number of rays propagating along a path grows exponentially with distance. Brute force Monte Carlo ray tracing struggles with this, but the path integration formulation handles it via analytic integration [S1].
*   **Inhomogeneous Media**: Finding the true MPP in inhomogeneous media is particularly expensive due to the need for preprocessing or involved analysis [S1].

## Operating characteristics
*   **Time Complexity**: Depends on $n_w$ (number of quasi-MPPs), the number of sample points along paths, and the number of sampling directions. Preprocessing requires ray marching for each light source [S1].
*   **Memory Complexity**: Requires storage for spatial data structures (e.g., octree, deep shadow map) for light attenuation [S1].
*   **Strengths**: Handles exponential growth of scattered rays efficiently via analytic integration, avoiding the enormous number of potentially spawned rays in brute force Monte Carlo [S1].
*   **Limitations**: The estimation of the true MPP length is approximate and relies on a naive raymarching approach, which may not be optimal for all inhomogeneous media [S1].
*   **When to Use**: Suitable for rendering dense participating media where multiple scattering is significant and brute force methods are too slow [S1].
*   **When Not to Use**: When high accuracy in MPP length estimation is critical and preprocessing time is prohibitive [S1].

## Background
The method is based on the WKB (Wentzel-Kramers-Brillouin) approximation for light transport in volumes [S1]. It was introduced in the paper "Path Integration for Light Transport in Volumes" [S1]. The approach leverages the WKB propagator to analytically integrate scattered radiance along most probable paths, addressing the limitations of Monte Carlo methods in handling multiple scattering [S1].

## Sources
[S1] Path Integration for Light Transport in Volumes, https://doi.org/10.2312/egwr/egwr03/052-063, fetched 2026-10-26

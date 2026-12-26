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
*   **Spatial Data Structure**: Stores precomputed light attenuation for each light source [S1]. Examples include an octree or deep shadow map [S1].
*   **Quasi-MPPs**: A set of $n_w$ paths, each defined by a starting point, direction, and total length/variability parameter $\ell$ [S1].

### Parameters
*   $n_w$: The number of "quasi-MPPs" (most probable paths) with different total lengths to sum their contributions [S1]. This is a free parameter estimated based on density and optical properties [S1].
*   $d\ell$: The sampling length step along the paths [S1].
*   $\ell$: The total spatial variability or arclength of a path [S1]. This is a free parameter; finding the true MPP requires searching among paths with different lengths for minimal effective attenuation, which is expensive [S1]. A naive approach estimates $\ell$ by raymarching along three axes and diagonals [S1].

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
import math

def wkb_path_integration(volume, lights, x, omega, n_w, dl):
    # Preprocessing: compute light attenuation for each light source [S1]
    attenuation_maps = {}
    for light in lights:
        tau = 0.0
        pos = list(light.origin)
        dir_vec = normalize(light.direction)
        # Ray march through volume to compute attenuation, store in spatial structure [S1]
        # Not given in the sources.
        while volume.contains(pos):
            tau += volume.extinction(pos) * dl
            pos = [pos[i] + dir_vec[i] * dl for i in range(3)]
        attenuation_maps[light.id] = math.exp(-tau)

    # Direct Radiance: unscattered and singly scattered components [S1]
    L_direct = 0.0
    s = 0.0
    tau_cumulative = 0.0
    # Integrate along viewing ray until boundary or max extent [S1]
    while s < volume.max_extent:
        point = [x[i] + omega[i] * s for i in range(3)]
        # Unscattered radiance from each light source (Eq 15)
        L_un_sum = 0.0
        for light in lights:
            L_un_sum += light.radiant_exitance * attenuation_maps[light.id]
        # Source term for scattered radiance (Eq 16)
        L_e = volume.emission(point)
        a = volume.absorption(point)
        b = volume.scattering(point)
        Q_s = a * L_e
        for light in lights:
            omega_i = normalize([light.origin[i] - point[i] for i in range(3)])
            P_val = volume.phase_function(omega, omega_i)
            Q_s += b * P_val * L_un_sum
        # Singly scattered radiance accumulation (Eq 17)
        L_direct += Q_s * math.exp(-tau_cumulative) * dl
        tau_cumulative += volume.extinction(point) * dl
        s += dl

    # Indirect Radiance: multiply scattered component [S1]
    L_indirect = 0.0
    # Choose number of important paths n_w and sampling length dl [S1]
    # Estimate total length via raymarching along three axes and diagonals [S1]
    quasi_mpps = generate_quasi_mpps(volume, x, n_w)

    for mpp in quasi_mpps:
        ell = mpp.total_length
        l = 0.0
        while l < ell:
            # Find ds and point x'' on the path from equation 8 [S1]
            x_prime = [mpp.origin[i] + mpp.direction[i] * l for i in range(3)]
            ds = dl
            # Compute Q_s at x_prime [S1]
            L_e_p = volume.emission(x_prime)
            a_p = volume.absorption(x_prime)
            b_p = volume.scattering(x_prime)
            Q_s_p = a_p * L_e_p
            for light in lights:
                omega_i = normalize([light.origin[i] - x_prime[i] for i in range(3)])
                P_val = volume.phase_function(mpp.direction, omega_i)
                Q_s_p += b_p * P_val * L_un_sum
            # Weight for scattered radiance (Eq 19) - uses total path length ell, not current l
            c_p = volume.extinction(x_prime)
            weight = math.exp(-c_p * ell / b_p) * (math.exp(ell) - 1)
            # Multiply scattered radiance integration (Eq 18)
            for omega_sample in sample_directions():
                P_MS_val = volume.multiple_scattering_phase_function(omega_sample, mpp.direction, ell)
                L_indirect += Q_s_p * weight * P_MS_val * ds
            l += ds

        # Diffuse light source contributions (Eq 20)
        for boundary_point in volume.get_boundary_points():
            # Not given in the sources.
            ell_b = compute_scattering_events_to_boundary(volume, x, boundary_point)
            c_b = volume.extinction(boundary_point)
            b_b = volume.scattering(boundary_point)
            w_b = math.exp(-c_b * ell_b / b_b) * (math.exp(ell_b) - 1)
            for omega_d in sample_directions():
                L_d = volume.diffuse_boundary_radiance(omega_d)
                P_MS_val = volume.multiple_scattering_phase_function(omega_d, mpp.direction, ell_b)
                tau_boundary = 0.0
                temp_pos = list(boundary_point)
                temp_dir = normalize([x[i] - boundary_point[i] for i in range(3)])
                while volume.contains(temp_pos):
                    tau_boundary += volume.extinction(temp_pos) * dl
                    temp_pos = [temp_pos[i] + temp_dir[i] * dl for i in range(3)]
                L_indirect += math.exp(-tau_boundary) * L_d * w_b * P_MS_val * dl

    return L_direct + L_indirect

# Helper functions (standard operations) [G]
def generate_quasi_mpps(vol, x, n_w):
    # Returns n_w paths with estimated lengths via raymarching along axes/diagonals [S1]
    pass
def sample_directions():
    # Returns set of directions over 4pi [G]
    pass
def compute_scattering_events_to_boundary(vol, x, boundary_point):
    # Not given in the sources.
    pass
```

### Edge Cases and Pitfalls
*   **Path Length Estimation**: The total length of the path (arclength $S$ or spatial variability $\ell$) is a free parameter [S1]. Finding the true MPP requires searching among paths with different lengths for minimal effective attenuation, which is expensive [S1]. The algorithm uses a naive approach of estimating total length via raymarching along three axes and diagonals [S1].
*   **Exponential Growth**: The number of rays propagating along a path grows exponentially with distance [S1]. Brute force Monte Carlo ray tracing struggles with this, but the path integration formulation handles it via analytic integration [S1].
*   **Inhomogeneous Media**: Finding the true MPP in inhomogeneous media is particularly expensive due to the need for preprocessing or involved analysis [S1].

## Operating characteristics
*   **Time Complexity**: Depends on $n_w$ (number of quasi-MPPs), the number of sample points along paths, and the number of sampling directions [S1]. Preprocessing requires ray marching for each light source [S1].
*   **Memory Complexity**: Requires storage for spatial data structures (e.g., octree, deep shadow map) for light attenuation [S1].
*   **Strengths**: Handles exponential growth of scattered rays efficiently via analytic integration, avoiding the enormous number of potentially spawned rays in brute force Monte Carlo [S1].
*   **Limitations**: The estimation of the true MPP length is approximate and relies on a naive raymarching approach, which may not be optimal for all inhomogeneous media [S1].
*   **When to Use**: Suitable for rendering dense participating media where multiple scattering is significant and brute force methods are too slow [S1].
*   **When Not to Use**: When high accuracy in MPP length estimation is critical and preprocessing time is prohibitive [S1].

## Background
The method is based on the WKB (Wentzel-Kramers-Brillouin) approximation for light transport in volumes [S1]. It was introduced in the paper "Path Integration for Light Transport in Volumes" [S1]. The approach leverages the WKB propagator to analytically integrate scattered radiance along most probable paths, addressing the limitations of Monte Carlo methods in handling multiple scattering [S1].

## Sources
[S1] Path Integration for Light Transport in Volumes, https://doi.org/10.2312/egwr/egwr03/052-063, fetched 2026-10-26

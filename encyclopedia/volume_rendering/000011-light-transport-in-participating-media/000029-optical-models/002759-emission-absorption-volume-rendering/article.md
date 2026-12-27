# Emission-Absorption Volume Rendering

Also called: Beer's Law Volume Rendering

## Overview
Emission-Absorption Volume Rendering visualizes participating media (such as smoke or fire) by solving the Radiative Transfer Equation (RTE) while neglecting the in-scattering integral term [S2, unofficial]. It combines absorption and out-scattering into a total extinction coefficient, modeling the medium as discrete segments that attenuate background light and emit their own radiance [S2, unofficial]. Unlike full scattering models, it is computationally efficient enough for real-time applications by leveraging hardware-accelerated plane blending or recursive front-to-back accumulation [S1]. It differs from tracer particles or 2D contours by providing photorealistic opacity and depth cues [S1].

## How it works
**Inputs:**
*   **Geometry:** A ray defined by origin $\mathbf{o}$ and direction $\boldsymbol{\omega}$, intersecting a volume domain $[x_0, x_N]$ [G].
*   **Data:** Discretized volume data along the ray path, divided into $N$ segments of length $\Delta x$ [G].
*   **Coefficients:** For each segment $i$ (where $i=0$ is farthest from observer, $i=N-1$ is closest):
    *   $\sigma_{a,i}$: Absorption coefficient ($m^{-1}$).
    *   $\sigma_{s,i}$: Scattering coefficient ($m^{-1}$).
    *   $C_{e,i}$: Emissive radiance ($W \cdot m^{-2} \cdot sr^{-1}$).
*   **Background:** $C_0$, the radiance entering the volume from the far end ($x_0$).

**Outputs:**
*   $C_N$: The final radiance observed at the near end ($x_N$).

**Data Structures:**
The method operates on a 1D array of samples along the ray [G]. Each sample $i$ stores:
*   $\sigma_{a,i}$: Float.
*   $\sigma_{s,i}$: Float.
*   $C_{e,i}$: Vector (RGB) or Float (if monochromatic).
*   Derived: $\sigma_{t,i} = \sigma_{a,i} + \sigma_{s,i}$ (Total extinction).

**Step-by-Step Method:**

1.  **Discretization:** Divide the ray path through the volume into $N$ equal segments of length $\Delta x = (x_N - x_0)/N$ [S2, unofficial]. Sample the volume data at points $x_i = x_0 + i \Delta x$ for $i=0 \dots N-1$ [S2, unofficial].

2.  **Compute Extinction and Emission Terms:**
    For each segment $i$:
    *   Calculate total extinction: $\sigma_{t,i} = \sigma_{a,i} + \sigma_{s,i}$ [S2, unofficial].
    *   Calculate segment emission contribution: $\hat{C}_{e,i} = \sigma_{a,i} C_{e,i} \Delta x$ [S2, unofficial]. Note: Emission is scaled by $\sigma_{a,i}$ as it represents energy added to the ray [S2, unofficial].

3.  **Compute Segment Transmittance:**
    Calculate the transmittance (opacity survival) for each segment $i$:
    $$ \tau_i = \exp(-\sigma_{t,i} \Delta x) $$
    If $\sigma_{t,i}$ is constant over the segment, this is exact [S2, unofficial].

4.  **Recursive Accumulation (Front-to-Back):**
    To enable early termination and efficient hardware blending, compute the accumulated radiance from the closest segment ($N-1$) to the farthest ($0$) [S2, unofficial].
    
    Define $\hat{C}_j^N$ as the partial sum of emitted radiance from segment $j$ to $N-1$, weighted by the transmittance from the observer to segment $j$ [S2, unofficial].
    
    Initialize:
    $$ \hat{C}_N^N = 0 $$
    
    Recurse backwards from $j = N-1$ down to $0$:
    $$ \hat{C}_j^N = \hat{C}_{j+1}^N + \tau_j^{N-1} \hat{C}_{e,j} $$
    
    Where $\tau_j^{N-1}$ is the cumulative transmittance from the observer to segment $j$ [S2, unofficial]. It is computed recursively from front to back:
    $$ \tau_{N-1}^{N-1} = 1 $$
    $$ \tau_j^{N-1} = \tau_{j+1}^{N-1} \cdot \tau_j \quad \text{for } j = N-2 \dots 0 $$
    
    *Note: The source defines $\tau_i^{N-1}$ as the transparency from segment $i$ to the end of the volume (observer side). The recursion $\tau_i^{N-1} = \tau_{i+1}^{N-1} \tau_i$ implies $\tau_i$ is the segment transmittance [S2, unofficial].*

5.  **Final Radiance Calculation:**
    Combine the background radiance $C_0$ attenuated by the total path transmittance with the accumulated emission:
    $$ C_N = \tau_0^{N-1} C_0 + \hat{C}_0^N $$
    Substituting the sum definition:
    $$ C_N = \tau_0^{N-1} C_0 + \sum_{i=0}^{N-1} \tau_i^{N-1} \hat{C}_{e,i} $$
    [S2, unofficial]

6.  **Early Termination (Optional):**
    During the front-to-back recursion, if the remaining term $\tau_j^{N-1} \hat{C}_{e,j}$ falls below a threshold and the accumulated transmittance $\tau_j^{N-1}$ is sufficiently low, the loop can terminate early, assuming negligible contribution from further segments [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def emission_absorption_rendering(x0, xN, volume_data, num_samples, C_0):
    """
    Renders a ray through a volume using the emission-absorption model.
    
    Args:
        x0: Far end of the volume intersection along the ray.
        xN: Near end of the volume intersection along the ray.
        volume_data: Array of length num_samples containing (sigma_a, sigma_s, C_e) for each sample.
        num_samples: N, number of discrete segments.
        C_0: Background radiance at x0.
        
    Returns:
        C_N: Final radiance observed.
    """
    if num_samples <= 0:
        return C_0
        
    delta_x = (xN - x0) / num_samples
    
    # tau_cumulative: Transmittance from observer (front) to current segment
    # acc_emission: Accumulated emitted radiance weighted by transmittance
    tau_cumulative = 1.0
    acc_emission = 0.0
    
    # Front-to-back recursion (i = N-1 down to 0)
    for i in range(num_samples - 1, -1, -1):
        sigma_a, sigma_s, C_e = volume_data[i]
        
        # Compute total extinction
        sigma_t = sigma_a + sigma_s
        
        # Compute segment transmittance
        tau_segment = exp(-sigma_t * delta_x)
        
        # Compute emission contribution for this segment
        C_e_segment = sigma_a * C_e * delta_x
        
        # Update accumulated emission
        acc_emission += tau_cumulative * C_e_segment
        
        # Update cumulative transmittance for the next (farther) segment
        tau_cumulative *= tau_segment
        
        # Early termination check (optional)
        if tau_cumulative < 1e-6:
            break
            
    C_N = tau_cumulative * C_0 + acc_emission
    return C_N
```

**Parameters:**
*   **Cutoff Value:** A user-defined threshold for heat release rate per unit volume. Fire is colored dark orange where computed values exceed this threshold [S1].
*   **Emission Source ($C_e$):** Can be determined from a blackbody temperature curve or a colormap representing temperature variations [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Data Size:** Smoke data files can exceed 2 GB, surpassing 32-bit OS disk capacities [S1].
*   **Performance:** Per-frame CPU/GPU computation can exceed 0.1 s, dropping below 10 fps for complex physics [S1].
*   **Indexing:** The summation in the analytical solution is naturally back-to-front ($i=0$ to $N-1$), but implementation requires front-to-back recursion for early termination and hardware blending compatibility [S2, unofficial].
*   **Splitting:** When combining solutions from multiple meshes or sub-intervals, the output radiance and opacity of the first interval become the input background for the second [S2, unofficial].

## Subtopics

### [Closed-Form Volume Rendering with Gaussian Transfer Functions](4362-closed-form-volume-rendering-with-gaussian-transfer-function.md)
Computes the integral in closed form using Gaussian primitives, avoiding discretization errors.

## Operating characteristics
*   **Time Complexity:** $O(N)$ per ray, where $N$ is the number of samples [G].
*   **Early Termination:** With early termination, average case is often significantly lower [S2, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary space per ray if data is streamed; $O(V)$ for storing the volume data, where $V$ is the volume size [G].
*   **Performance:** Designed for real-time display (target >10 fps) on hardware capable of blending transparent planes [S1].
*   **Strengths:** Fast, realistic appearance for smoke/fire, simple implementation in video hardware [S1][S2, unofficial].
*   **Limitations:** No in-scattering (no volumetric shadows from other light sources within the medium, no soft shadows cast by the volume itself), less physically accurate than full RTE [S2, unofficial].
*   **When to Use:** Real-time visualization of fire/smoke data (e.g., FDS simulations) where performance is critical and in-scattering is negligible [S1].
*   **When Not to Use:** Scenes requiring accurate volumetric lighting, soft shadows, or complex light transport within the medium [G].

## Background
Originating from the need to visualize Fire Dynamics Simulator (FDS) data in real-time for virtual reality applications, this method was implemented in **Smokeview** [S1]. It was inspired by the software tool **Frames** by James Sims [S2, unofficial]. The method approximates the Radiative Transfer Equation by neglecting in-scattering, effectively reducing it to a Beer-Lambert law with an emission source term [S2, unofficial].

## Sources
[S1] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume I : User’s Guide, https://doi.org/10.6028/nist.sp.1017-1, fetched 2026-10-26
[S2] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume II : Technical Reference Guide, https://doi.org/10.6028/nist.sp.1017-2, fetched 2026-10-26 (unofficial)

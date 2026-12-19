# Riley et al. Angular Distribution Renderer

Also called: Eye Ray Rendering with Angular Distribution, Final Gather with Angular Distribution, Riley et al

## Overview
The Riley et al. Angular Distribution Renderer is a single-pass volume rendering method designed to efficiently simulate forward multiple scattering in atmospheric media such as clouds and fog [S2]. It distinguishes itself from sibling methods by using pre-computed multiple scattering angular distribution functions to approximate the light distribution after a specific number of scattering events, thereby avoiding the premature darkening artifacts common in low-albedo models [S1, S2].

## How it works
The method renders a volume in a single pass by accumulating inscattered intensity into the eye ray using pre-computed angular distribution functions [S1]. It employs a half-angle slicing scheme to optimize data access for both the light source and the camera [S2].

### Inputs and Outputs
*   **Inputs:**
    *   Volume density and scattering coefficient $\beta_{sca}$ [G].
    *   Phase function parameters including the user-adjustable term $\xi$ [S1].
    *   View direction $\Omega$ and light direction $\Omega_{lt}$ [S2].
    *   Expected number of scattering events $n(\vec{s})$ at each sample [S1].
*   **Outputs:**
    *   Eye buffer containing accumulated radiance directed into the eye rays [S2].
    *   Light buffer storing the attenuation of light traversing the volume [S2].

### Data Structures
The implementation relies on two primary buffers accessed during the slicing pass [S2]:
1.  **Eye Buffer:** Stores the accumulated radiance $L(\vec{s}, \Omega)$ for each pixel [S2].
2.  **Light Buffer:** Stores the transmittance or attenuation of the light as it passes through the volume [S2].

### Parameters
*   $\xi$: A user-adjustable term added to the phase function to model light received from multiple scattering further along the path, preventing premature darkening [S1].
*   $n(\vec{s})$: The expected number of scattering events reaching sample $\vec{s}$ [S1].
*   $\beta_{sca}$: The scattering coefficient [S1].
*   $\Delta$: The step size along the ray [S1].

### Algorithm Steps
1.  **Slicing Orientation:** Slice the volume data at an angle halfway between the view direction $\Omega$ and the light direction $\Omega_{lt}$ [S2]. This orientation is suitable for both eye and light perspectives, optimizing memory access patterns for programmable graphics hardware [S2].
2.  **Volume Pass:** Iterate through the volume along the slicing direction [S2]. For each sample point $\vec{s}$ along the eye ray:
    a.  Determine the expected number of scattering events $n(\vec{s})$ reaching this sample [S1].
    b.  Calculate the inscattered contribution by applying the angular distribution function for $n(\vec{s}) + 1$ scattering events, since the $(n+1)$-th event directs light into the eye ray [S1].
    c.  Compute the intensity contribution $I(\vec{s})$ using the phase function modified by $\xi$ [S1].
    d.  Accumulate this contribution into the Eye Buffer, weighted by the transmittance from the ray start $\vec{s}_f$ to the current sample [S1].
    e.  Update the Light Buffer with the attenuation of light traversing the volume up to this point [S2].
3.  **Final Compositing:** Add skylight and aerial perspective effects based on a simplified single-scattering analytic model to increase realism [S2]. Store the total transparency of the volume in the alpha channel of the eye buffer to attenuate direct sunlight [S1].

### Formulas
The accumulation for a pixel, assuming front-to-back compositing starting from $\vec{s}_f$, is given by [S1]:

$$ L(\vec{s}, \Omega) = \sum_{i=front}^{back} T(\vec{s}, \vec{s}_f + i\vec{m}\Omega \Delta) I(\vec{s}_f + i\vec{m}\Omega \Delta) $$

where the sum iterates over sampling slabs $i$ that scatter light contributions towards the eye [S1].

The intensity contribution $I(\vec{s})$ for a sample is approximated by considering the worst-case attenuation for efficiency on graphics hardware, as linear interpolation for floating-point textures was unavailable at the time of implementation [S1]:

$$ I(\vec{s} + \vec{m}\Omega_{lt} \Delta) = I(\vec{s})T(\vec{s}, \vec{s} + \vec{m}\Omega_{lt} \Delta) + I(\vec{s})(1 - T(\vec{s}, \vec{s} + \vec{m}\Omega_{lt} \Delta)) \left( A_{ms}^{\lfloor n(\vec{s}_f + i\vec{m}\Omega \Delta) + 1 \rfloor}(\Omega - \Omega_{lt}) + \xi \right) \beta_{sca} \Delta $$

Where:
*   $T(\vec{s}_1, \vec{s}_2)$ is the transmittance between points $\vec{s}_1$ and $\vec{s}_2$ [G].
*   $A_{ms}^{k} (\Omega - \Omega_{lt})$ is the multiple scattering angular distribution function for $k$ scattering events, evaluated at the angle between the view and light directions [S1].
*   $\lfloor \cdot \rfloor$ denotes the floor function, used to determine the discrete number of scattering events for the lookup [S1].
*   $\xi$ is the backscattering correction term [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def transmittance(optical_depth):
    """Standard transmittance calculation [G]."""
    return math.exp(-optical_depth)

def angle_between(v1, v2):
    """Compute angle between two vectors [G]."""
    dot = v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]
    norm1 = math.sqrt(v1[0]**2 + v1[1]**2 + v1[2]**2)
    norm2 = math.sqrt(v2[0]**2 + v2[1]**2 + v2[2]**2)
    cos_angle = max(-1.0, min(1.0, dot / (norm1 * norm2)))
    return math.acos(cos_angle)

def expected_scattering_events(density, beta_sca, distance):
    """Compute expected scattering events from optical depth [G]."""
    return density * beta_sca * distance

# Precomputed multiple scattering angular distribution table [S1]
# Dimensions: [max_scatter_events][angle_bins]
precomputed_angular_distribution = [[0.0 for _ in range(100)] for _ in range(10)]

def angular_distribution_lookup(scatter_count, angle):
    """Lookup pre-computed multiple scattering angular distribution [S1]."""
    # Cast scatter_count to int to prevent float indexing errors
    count_idx = int(scatter_count) % len(precomputed_angular_distribution)
    # Discretize angle to integer bin index to prevent float indexing errors
    angle_idx = int(angle * 100) % 100
    return precomputed_angular_distribution[count_idx][angle_idx]

def render_angular_distribution(volume_density, view_dir, light_dir, xi, beta_sca, step_size):
    """
    Renders volume using Riley et al. Angular Distribution Renderer.
    
    Args:
        volume_density: Array of density values along the ray.
        view_dir: View direction Omega.
        light_dir: Light direction Omega_lt.
        xi: User-adjustable backscattering term.
        beta_sca: Scattering coefficient.
        step_size: Delta.
        
    Returns:
        eye_buffer: Accumulated radiance.
        light_buffer: Attenuation buffer.
    """
    num_samples = len(volume_density)
    eye_buffer = [0.0] * num_samples
    light_buffer = [1.0] * num_samples
    
    # Determine slicing direction (halfway between view and light) [S2]
    slice_dir = [view_dir[i] + light_dir[i] for i in range(3)]
    norm_slice = math.sqrt(sum(c**2 for c in slice_dir))
    slice_dir = [c / norm_slice for c in slice_dir]
    
    # Ray start point [S1]
    s_f = [0.0, 0.0, 0.0]
    
    # Initialize incoming intensity from light buffer [S2]
    incoming_intensity = 1.0
    
    # Iterate through volume along slice direction [S2]
    for i in range(num_samples):
        # Distance from ray start to current sample [G]
        dist_to_sample = i * step_size
        
        # Calculate expected scattering events at this sample [S1]
        n_s = expected_scattering_events(volume_density[i], beta_sca, dist_to_sample)
        
        # Determine number of scattering events for angular distribution [S1]
        num_scatter_events = int(math.floor(n_s)) + 1
        
        # Get angular distribution function value [S1]
        angle_diff = angle_between(view_dir, light_dir)
        angular_dist = angular_distribution_lookup(num_scatter_events, angle_diff)
        
        # Calculate transmittance over the step [G]
        step_optical_depth = volume_density[i] * beta_sca * step_size
        step_transmittance = transmittance(step_optical_depth)
        
        # Inscattered light contribution [S1]
        # I(s) = I(s_prev) * T + I(s_prev) * (1 - T) * (AngularDist + xi) * beta_sca * Delta
        inscattered = incoming_intensity * step_transmittance + \
                      incoming_intensity * (1 - step_transmittance) * \
                      (angular_dist + xi) * beta_sca * step_size
        
        # Update incoming intensity for next step [S1]
        incoming_intensity = inscattered
        
        # Calculate transmittance from ray start to current sample [G]
        optical_depth_to_sample = volume_density[i] * beta_sca * dist_to_sample
        transmittance_to_sample = transmittance(optical_depth_to_sample)
        
        # Accumulate into eye buffer weighted by transmittance from ray start [S1]
        eye_buffer[i] += transmittance_to_sample * inscattered
        
        # Update light buffer with attenuation [S2]
        light_buffer[i] *= step_transmittance
        
    # Add skylight and aerial perspective effects [S2]
    # (Implementation details not provided in sources)
    
    return eye_buffer, light_buffer
```

### Edge Cases and Pitfalls
*   **Premature Darkening:** Rendering without backscattered light causes the region where light first strikes the cloud to appear unnaturally dark [S1]. This is corrected by adding the term $\xi$ to the phase function [S1].
*   **Hardware Limitations:** The original implementation avoided linear interpolation for floating-point textures due to hardware limitations of the time, instead using a worst-case attenuation approximation for efficiency [S1].
*   **Accuracy:** The model is least accurate in dense inner regions of the cloud [S1].
*   **Indexing Precision:** The angular distribution lookup requires integer indices for both scattering count and angle discretization; passing floats directly causes type errors in array access [G].

## Operating characteristics
*   **Time Complexity:** Single pass through the volume, making it highly efficient for real-time or near-real-time rendering [S2].
*   **Memory Complexity:** Requires storage for Eye Buffer and Light Buffer, plus pre-computed angular distribution functions [S2].
*   **Strengths:** Efficient rendering on programmable graphics hardware; captures fine angularly dependent chromatic effects such as rainbows, halos, and glories; avoids premature darkening artifacts [S1, S2].
*   **Limitations:** Least accurate in dense inner regions of the cloud; relies on pre-computed angular distribution functions which may limit flexibility for arbitrary phase functions [S1, S2].
*   **When to use:** Suitable for atmospheric phenomena like clouds and fog where forward multiple scattering and chromatic effects are important, and hardware efficiency is a priority [S2].
*   **When not to use:** Not suitable for highly dense, optically thick media where the single-pass approximation breaks down in inner regions [S1].

## Background
The method was proposed by Riley et al. [76] as part of a multiple model system for fast rendering of atmospheric effects [S2]. It was designed to handle the forward multiple scattering behavior of large water and ice atmospheric particles [S2]. The core idea is to use multiple scattering angular distribution functions to approximate the distribution of light after a certain number of scattering events [S2]. It builds on the half-angle slicing scheme introduced by Kniss et al. [45] [S2]. The method is cited in surveys on participating media rendering as an example of efficient, hardware-accelerated approaches for atmospheric phenomena [S1, S2].

## Sources
[S1] Efficient Rendering of Atmospheric Phenomena, https://doi.org/10.2312/egwr/egsr04/375-386, fetched 2026-10-26
[S2] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26

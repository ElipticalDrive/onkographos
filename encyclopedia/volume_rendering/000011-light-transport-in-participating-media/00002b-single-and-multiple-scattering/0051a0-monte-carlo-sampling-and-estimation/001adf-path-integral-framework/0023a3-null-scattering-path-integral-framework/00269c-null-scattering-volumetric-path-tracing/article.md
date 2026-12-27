# Null-Scattering Volumetric Path Tracing

Also called: Volumetric Path Tracing with Null Scattering

## Overview
Null-scattering volumetric path tracing is an unbiased Monte Carlo method for rendering participating media that eliminates the need to evaluate transmittance or invert density functions [S1]. It solves the radiative transfer equation by sampling distances from a homogeneous majorant medium, treating absorption, scattering, and fictitious "null-scattering" as mutually exclusive events [S1]. Unlike standard analog methods that require explicit transmittance evaluation or equiangular sampling, this approach transforms the problem into a pure integral equation over the majorant, allowing the use of delta tracking [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray origin $p_0$, direction $\omega_0$, and a medium providing absorption coefficient $\sigma_a(p)$, scattering coefficient $\sigma_s(p)$, emission $L_e(p, \omega)$, phase function $p(p, \omega_i, \omega_o)$, and a majorant coefficient $\sigma_{maj}(p) \ge \sigma_a(p) + \sigma_s(p)$ [S1].
*   **Output:** The incident radiance $L_i(p_0, \omega_0)$ [S1].

**Data Structures:**
*   **Majorant Iterator:** The medium provides a `RayMajorantIterator` that yields piecewise-constant segments of $\sigma_{maj}$ along the ray [S1]. Each segment has a start distance, end distance, and constant $\sigma_{maj}$ value [S1].
*   **Transmittance Accumulator:** A floating-point value tracking the cumulative majorant transmittance $T_{maj}$ from the ray origin to the current point [S1].

**Formulas:**
The majorant transmittance over a distance $d$ is:
$$ T_{maj}(p' \rightarrow p_0) = e^{-\sigma_{maj} d} $$
[S1]

The probability density function for sampling a distance $t$ from the exponential distribution is:
$$ p(t) = \sigma_{maj} e^{-\sigma_{maj} t} $$
[S1]

The null-scattering source function $L_n$ is defined as:
$$ L_n(p_0, \omega_0) = \frac{\sigma_a(p_0)}{\sigma_{maj}} L_e(p_0, \omega_0) + \frac{\sigma_s(p_0)}{\sigma_{maj}} \int_S p(p_0, \omega_i, \omega_0) L_i(p_0, \omega_i) d\omega_i + \frac{\sigma_n(p_0)}{\sigma_{maj}} L_i(p_0, \omega_0) $$
where $\sigma_n(p_0) = \sigma_{maj} - \sigma_a(p_0) - \sigma_s(p_0)$ [S1].

The estimator for incident radiance simplifies to:
$$ L_i(p_0, \omega_0) \approx L_n(p', -\omega_0) $$
where $p'$ is the sampled point [S1].

**Parameters:**
*   $\sigma_{maj}$: The majorant coefficient. It must be greater than or equal to the sum of absorption and scattering coefficients at all points in the medium [S1].

**Algorithm Steps:**

1.  **Initialize:** Set current position $p = p_0$, direction $\omega = \omega_0$, and accumulated transmittance $T = 1.0$ [S1].
2.  **Sample Distance:** Sample a distance $t$ from the exponential distribution defined by the current segment's $\sigma_{maj}$ and the accumulated transmittance [S1]. Specifically, if the current segment has majorant $\sigma_{seg}$ and remaining length $L_{seg}$, sample $t$ from $p(t) = \sigma_{seg} e^{-\sigma_{seg} t}$ [S1].
3.  **Check Boundary:** If $t$ exceeds the current segment's remaining length, advance to the next segment, update $\sigma_{maj}$, and repeat step 2 with the remaining distance [S1]. If the ray exits the medium or hits geometry, handle surface interaction (see below) [S1].
4.  **Update Position:** Set $p' = p + t \omega$ [S1].
5.  **Update Transmittance:** Update $T \leftarrow T \cdot e^{-\sigma_{maj} t}$ [S1].
6.  **Evaluate Null-Scattering Source:** Compute $L_n(p', -\omega)$ [S1]. This involves:
    a.  Calculate probabilities: $q_a = \sigma_a(p')/\sigma_{maj}$, $q_s = \sigma_s(p')/\sigma_{maj}$, $q_n = \sigma_n(p')/\sigma_{maj}$ [S1].
    b.  Sample a uniform random number $u \in [0, 1)$ [S1].
    c.  If $u < q_a$: Return $L_e(p', \omega)$ and terminate the path [S1].
    d.  If $q_a \le u < q_a + q_s$: Sample a new direction $\omega'$ from the phase function $p(p', \omega', -\omega)$ [S1]. Recursively compute $L_i(p', \omega')$ and return $\frac{\sigma_s(p')}{\sigma_{maj}} \frac{p(p', \omega', -\omega)}{p_{sample}(\omega')} L_i(p', \omega')$ [S1].
    e.  If $u \ge q_a + q_s$: Set $p = p'$, $\omega = \omega_0$ (continue in same direction), and repeat from step 2 [S1].

**Surface Interaction:**
If the ray hits geometry before a scattering event:
1.  Sample $t'$ from the majorant distribution [S1].
2.  If $t' > t$ (distance to surface), return surface radiance $L_o(p_s, \omega_0)$ [S1].
3.  Otherwise, evaluate $L_n(p', -\omega_0)$ as described above [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def null_scattering_path_trace(ray_origin, ray_direction, medium, max_depth):
    """
    Renders a single path using null-scattering volumetric path tracing.
    """
    position = ray_origin
    direction = ray_direction
    accumulated_transmittance = 1.0
    radiance = 0.0
    
    for depth in range(max_depth):
        # Get majorant iterator for the current ray segment
        iterator = medium.get_majorant_iterator(position, direction)
        
        # Sample distance from majorant distribution
        # Note: In practice, this involves handling piecewise-constant segments
        # For simplicity, we assume a single segment or handle segment transitions
        # internally in sample_distance_from_majorant
        t, segment_sigma_maj = sample_distance_from_majorant(iterator, accumulated_transmittance)
        
        # Check if we hit geometry or exit medium
        hit, hit_point, hit_normal = scene.intersect(position + direction * t)
        
        if hit and hit.distance < t:
            # Surface interaction
            # If the hit is closer than the sampled scattering event,
            # we treat it as a surface interaction.
            # The probability of hitting the surface before a scattering event
            # is handled by the majorant transmittance.
            # Return surface radiance weighted by transmittance
            surface_radiance = evaluate_surface_radiance(hit_point, hit_normal, direction, medium)
            radiance += accumulated_transmittance * surface_radiance
            break
        else:
            # We hit a scattering event (or null-scattering)
            interaction_point = position + direction * t
            accumulated_transmittance *= exp(-segment_sigma_maj * t)
            
            # Evaluate null-scattering source function
            sigma_a = medium.get_absorption_coefficient(interaction_point)
            sigma_s = medium.get_scattering_coefficient(interaction_point)
            sigma_n = segment_sigma_maj - sigma_a - sigma_s
            
            # Probabilities
            prob_a = sigma_a / segment_sigma_maj
            prob_s = sigma_s / segment_sigma_maj
            prob_n = sigma_n / segment_sigma_maj
            
            u = random_uniform()
            
            if u < prob_a:
                # Absorption: return emission and terminate
                radiance += accumulated_transmittance * medium.get_emission(interaction_point, direction)
                break
            elif u < prob_a + prob_s:
                # Scattering: sample new direction
                new_direction = sample_phase_function(interaction_point, direction)
                phase_value = medium.get_phase_function(interaction_point, new_direction, direction)
                # Recursive call for incident radiance
                # Note: The PDF of the sampled direction is used for MIS if needed,
                # but here we assume direct sampling from phase function
                incident_radiance = null_scattering_path_trace(interaction_point, new_direction, medium, max_depth - depth - 1)
                radiance += accumulated_transmittance * (sigma_s / segment_sigma_maj) * (phase_value / 1.0) * incident_radiance # Assuming uniform sampling for simplicity in this snippet
                # In reality, the PDF of the phase function sampling must be used
                break
            else:
                # Null-scattering: continue in same direction
                position = interaction_point
                # direction remains the same
                # accumulated_transmittance is already updated
                continue
                
    return radiance

def sample_distance_from_majorant(iterator, current_transmittance):
    """
    Samples a distance t from the exponential distribution defined by the majorant.
    Handles piecewise-constant segments.
    """
    # This is a simplified version. In practice, one must integrate the optical thickness
    # across segments to sample correctly.
    # For a single segment with constant sigma_maj:
    sigma_maj = iterator.current_sigma_maj
    t = -log(1 - random_uniform()) / sigma_maj
    
    # Check if t exceeds the current segment length
    segment_end = iterator.segment_end_distance
    if t > segment_end:
        # Advance to next segment
        iterator.advance()
        # Recursively sample from the next segment
        # The transmittance up to the segment boundary is already accounted for
        # in the caller's accumulated_transmittance
        t_next, next_sigma_maj = sample_distance_from_majorant(iterator, current_transmittance)
        return t_next, next_sigma_maj
    else:
        return t, sigma_maj
```

## Subtopics

### [Null-Scattering Extension](4371-null-scattering-extension.md)
The Null-Scattering Extension is a mathematical framework that reformulates the radiative transfer equation to enable unbiased sampling in heterogeneous participating media. It solves the problem of evaluating transmittance and sampling interaction points in media with arbitrary, non-invertible density distributions by introducing a fictitious "null-scattering" term. Unlike standard analog methods that require explicit transmittance evaluation or equiangular sampling, this extension transforms the integro-differential equation into a pure integral equation over a homogeneous majorant medium, allowing the use of algorithms like delta tracking.

## Operating characteristics
*   **Time Complexity:** The expected number of scattering events per path is proportional to the optical thickness of the medium. Null-scattering events add overhead but do not change the statistical expectation of the result [S1].
*   **Memory Complexity:** Minimal, as it does not require storing density grids or transmittance textures [S1].
*   **Strengths:** Handles heterogeneous media without requiring invertible density functions or precomputed transmittance [S1]. Simple to implement [S1].
*   **Limitations:** Can be inefficient if the majorant is much larger than the actual scattering coefficient, leading to many null-scattering events [S1].
*   **When to Use:** Suitable for general-purpose volume rendering where media density varies arbitrarily [S1].
*   **When Not to Use:** If the majorant is very loose (much larger than $\sigma_a + \sigma_s$), performance degrades due to excessive null-scattering [S1].

## Background
The null-scattering method was introduced in the context of the Path Integral Framework for volume rendering [S1]. It is based on the work of Weyrich et al. and later formalized in the PBR-book [S1]. The method allows for unbiased rendering of participating media with arbitrary density distributions [S1].

## Sources
[S1] Light Transport II: Volume Rendering / The Equation of Transfer, https://pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/The_Equation_of_Transfer.html, fetched 2026-10-27

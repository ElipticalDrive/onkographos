# Absorption Term Restriction


## Overview
Absorption Term Restriction is an optical model simplification that restricts the volume density model to the absorption term [S1]. It removes absorption collisions from path simulation to reduce variance and the magnitude of outliers when the bounding function $\bar{\mu}$ does not bound the total extinction coefficient $\mu_t(x)$ [S2]. It builds on the [Emission-Absorption Model](927-emission-absorption-model.md) by disabling absorption for non-emissive media.

## How it works
**Inputs and Outputs:**
- Input: Absorption coefficient $\mu_a(x)$, scattering coefficient $\mu_s(x)$, bounding function $\bar{\mu}$, and scene geometry [S2].
- Output: Radiance values for pixels [G].

**Data Structures:**
- **3D Texture Map:** Contains the integral of the absorption coefficient along the viewing ray segment [S1].
- **Probability Tables:** Normalization constants $c$ and probabilities $P_s(x_j)$ (scattering) and $P_n(x_j)$ (null collision) are stored and recomputed without the absorption term [S2].

**Steps:**
1. Set the absorption probability $P_a(x_j) = 0$ to remove absorption collisions [S2].
2. Remove the absorption term from the normalization constant $c$ and recompute $P_s(x_j)$ and $P_n(x_j)$ [S2].
3. Trace rays through the volume, sampling collision types based on the recomputed $P_s$ and $P_n$ [S2].
4. Update radiance contributions on scattering events and continue on null collisions until termination [G].
5. Accumulate radiance contributions [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def absorption_term_restriction(volume, mu_bar, ray_origin, ray_direction, max_steps):
    # 1. Set absorption probability to zero
    P_a = 0.0
    radiance = 0.0
    weight = 1.0
    position = ray_origin
    
    for _ in range(max_steps):
        mu_t = volume.mu_a(position) + volume.mu_s(position)
        # 2. Remove absorption from normalization constant c
        c = volume.mu_s(position) + (mu_bar - mu_t)
        # 3. Recompute scattering and null-collision probabilities
        P_s = volume.mu_s(position) / c
        P_n = (mu_bar - mu_t) / c
        
        r = random.uniform(0, 1)
        if r < P_s:
            # Scattering event
            radiance += weight * volume.emission(position)
            weight *= volume.phase_function / 4.0
            position += sample_free_path(mu_bar) * ray_direction
        elif r < P_s + P_n:
            # Null collision
            position += sample_free_path(mu_bar) * ray_direction
        else:
            break
            
    return radiance

def sample_free_path(mu_bar):
    return -math.log(random.uniform(1e-9, 1.0)) / mu_bar
```

**Formulas:**
The probability of a scattering event at position $x_j$ is:
$$ P_s(x_j) = \frac{\mu_s(x_j)}{c'} $$
The probability of a null collision is:
$$ P_n(x_j) = \frac{\bar{\mu} - \mu_t(x_j)}{c'} $$
where $c'$ is the updated normalization constant excluding absorption [S2].

**Parameters:**
- $\bar{\mu}$: The bounding function for the total extinction coefficient. It must bound $\mu_t(x)$ across all wavelengths if spectral tracking is used [S2].

**Edge Cases and Pitfalls:**
- **Increased Computational Cost:** Disabling absorption increases the computational cost because paths must be simulated longer to terminate via scattering or null collisions [S2].
- **Variance Reduction:** This technique reduces variance and the magnitude of outliers only if $\bar{\mu}$ does not bound $\mu_t(x)$ [S2].
- **Non-Emissive Assumption:** The technique is designed for non-emissive media, as it redistributes absorption probability among scattering and null collisions [S2].

## Subtopics

### Reduced Termination Rates for Non-Emissive Media
This variant targets non-emissive media by setting $P_a(x_j) = 0$ and redistributing the absorption probability among scattering and null-collision types [S2]. It recomputes $P_s(x_j)$ and $P_n(x_j)$ to reduce throughput upon these events, increasing path length but reducing variance and outlier magnitude when $\bar{\mu}$ does not bound $\mu_t(x)$ [S2].

### [Objects as Volumes (OaV) Attenuation-Vacancy Relation](9616-objects-as-volumes-oav-attenuation-vacancy-relation.md)
Not given in the sources.

## Operating characteristics
- **Time Complexity:** Increases compared to standard absorption-inclusive models because paths are longer [S2].
- **Memory Complexity:** Requires a 3D texture map containing the integral of the absorption coefficient for hardware implementations [S1].
- **Strengths:** Reduces variance and outlier magnitude when $\bar{\mu}$ does not bound $\mu_t(x)$ [S2].
- **Limitations:** Higher computational cost due to longer paths; applicable only to non-emissive media [S2].
- **When to Use:** Rendering non-emissive volumes where $\bar{\mu}$ does not bound $\mu_t(x)$ and variance reduction is critical [S2].
- **When Not to Use:** When the medium emits light, as the method assumes non-emissive conditions [S2].

## Background
The restriction to the absorption term was introduced in hardware-based view-independent cell projection [S1]. The reduced termination rates technique was detailed in PDF spectral and decomposition tracking [S2]. It leverages delta tracking and null-collision properties to optimize rendering for non-emissive media [S2].

## Sources
[S1] Hardware-based view-independent cell projection, https://www.semanticscholar.org/paper/Hardware-based-view-independent-cell-projection-Weiler-Kraus/36615d19709bce724437ec3257e43a1916f7de26, fetched 2026-10-29
[S2] PDF Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes, https://media.disneyanimation.com/uploads/production/publication_asset/158/asset/SpectralAndDecompositionTracking.pdf, fetched 2026-10-30

# Particle Tracing

Also called: Particle Tracing Pass, Particle Tracing for Global Illumination, Photon Beam Tracing phase, Photon Mapping (Photon Beam Tracing phase), Photon Tracing, Volumetric Global Illumination (Stochastic/Monte-Carlo)

## Overview
Particle tracing is a global illumination technique that tracks paths of scattered light energy through space starting at the light sources [S3, unofficial]. It solves the illumination transport equation by ignoring local illumination assumptions and incorporating global light visibility, such as shadows and scattering [S4, book]. It is related to instant radiosity, which splats energy around a scene to approximate indirect illumination [S2, unofficial].

## How it works
**Inputs:**
*   Total desired photon count.
*   Mean distance $d$ between photons along a ray [S1].
*   Scene geometry and material properties (e.g., hair volume parameters) [G].

**Outputs:**
*   A cached radiance field or photon map storing deposited energy for subsequent rendering passes [G].

**Data Structures:**
*   **Photon:** Stores position, direction, and energy (wavelength/power) at deposition points.
*   **Path:** A sequence of interaction points and segments generated through the volume.

**Algorithm Steps:**
1.  **Path Generation:** Generate paths through the volume starting from light sources [S3, unofficial]. At each interaction, determine the scattered direction using a scattering model (e.g., cylinder model for hair) [S1].
2.  **Interaction Handling:** Establish the path at the first interaction point [G].
3.  **Photon Deposition:** After the first interaction, deposit photons randomly along the path, placing one photon in every interval of length $d$ along the path [S1].
4.  **Empty Space Handling:** Generate photons even in empty space, requiring a bounding volume to define the region of interest [S1].
5.  **Rendering Integration:** During the final render, retrieve cached radiance for a view ray by finding neighboring samples on the geometry and combining their contributions [S1].

**Formulas:**
The reflected illumination $I(\gamma, \omega)$ in direction $\omega$ at any voxel $\gamma$ is described as the integral of all incident radiation from directions $\omega^\dagger$, modulated by the phase function $q$:
$$I(\gamma, \omega) = \int_{VT} q(\omega, \omega^\dagger) I(\gamma, \omega^\dagger) d\omega^\dagger dv$$
where $\Gamma$ is the set of all directions and $V$ is the set of all voxels $v$ [S4, book]. This means that the illumination at any voxel is dependent upon the illumination at every other voxel, and in practice, this integral equation is solved by finite repeated projection of energy among voxels [S4, book].

**Parameters:**
*   $d$: Mean distance between photons along a ray [S1].
*   Total photon count: Determines the density of the photon map [S1].

**Edge Cases and Pitfalls:**
*   **Empty Space:** Photons are generated in empty space, so a bounding volume is required to limit computation [S1].
*   **First Interaction:** Deposition typically begins *after* the first interaction, not at the source [S1].
*   **Precision:** Finding neighboring samples requires careful distance checks to ensure accuracy [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def particle_trace_pass(scene, light_sources, total_photons, mean_distance_d):
    """Generates photon paths and deposits energy according to evidence [S1]."""
    photon_map = []
    count = 0
    while count < total_photons:
        path = generate_path_from_light(light_sources, scene)
        first_hit = True
        for seg in path.segments:
            if first_hit:
                first_hit = False
                continue
            # Deposit photons randomly along the path, one in every interval of length d
            offset = random.uniform(0.0, mean_distance_d)
            while offset < seg.length:
                pos = seg.start + seg.dir * offset
                photon_map.append(Photon(pos, seg.dir, seg.energy))
                count += 1
                if count >= total_photons:
                    break
                offset += mean_distance_d
            if count >= total_photons:
                break
    return photon_map

def get_cached_radiance(photon_map, hair_volume, t, view_dir):
    """Retrieves indirect illumination from the photon map for a given point on hair [S1]."""
    s0, s1 = find_neighboring_samples_on_hair(hair_volume, t)
    if s0 is not None and s1 is not None:
        return interpolate_both(s0, s1, view_dir)
    if s0 is not None:
        return interpolate_or_use_single(s0, view_dir)
    if s1 is not None:
        return interpolate_or_use_single(s1, view_dir)
    return 0.0

def generate_path_from_light(light_sources, scene):
    """Standard path generation logic starting from light sources [G]."""
    # Trace ray from light, intersect scene, compute scattering direction
    # using cylinder model for hair interactions [S1]
    pass # Implementation omitted; standard ray-marching path generation [G]

def find_neighboring_samples_on_hair(hair_volume, t):
    """Locates adjacent interaction samples on a hair strand at parameter t [G]."""
    # Search spatially or along strand index for closest stored photons
    pass # Implementation omitted; standard spatial neighbor search [G]

def interpolate_or_use_single(sample, view_dir):
    """Returns contribution from a single neighboring sample [G]."""
    # Apply phase function and attenuation to sample energy
    pass # Implementation omitted; standard single-sample radiance estimation [G]

def interpolate_both(sample0, sample1, view_dir):
    """Blends contributions from two neighboring samples [G]."""
    # Linearly blend energies based on distance to t
    pass # Implementation omitted; standard bilinear interpolation [G]
```

## Subtopics

### Photon-based Estimation
Focuses on the estimator used to convert photon data to radiance, whereas particle tracing focuses on the generation and deposition of energy paths [G]. Choose when the path generation is complete and radiance reconstruction is needed. [Photon-based Estimation](2521-photon-based-estimation.md)

### Photon Beam Tracing
Uses beams instead of particles for efficiency in certain scenarios [G]. Choose when volumetric density is high and beam coherence can be exploited. [Photon Beam Tracing](5401-photon-beam-tracing.md)

### Instant Radiosity / Virtual Point Lights (VPLs)
Approximates global illumination using point lights, related but distinct in energy distribution. Choose when fast indirect illumination approximation is preferred over path-based accuracy. [Instant Radiosity / Virtual Point Lights (VPLs)](9319-instant-radiosity-virtual-point-lights-vpls.md)

## Operating characteristics
*   **Time Complexity:** Depends on the number of photons and the cost of path generation [G]. Reducing photon map lookups per block can improve performance significantly (e.g., by 90% or more) [S1].
*   **Memory Complexity:** Proportional to the number of photons stored in the map [G].
*   **Strengths:** Captures global illumination effects like color bleeding and complex scattering [G].
*   **Limitations:** Requires a bounding volume for empty space handling [S1]. Bias can occur if early ray termination is used without Russian roulette [S2, unofficial].

## Background
Particle tracing methods for global illumination track paths of scattered light energy through space starting at the light sources [S3, unofficial]. The technique is related to instant radiosity and photon mapping, which splat energy around a scene [S2, unofficial]. It is used to solve the illumination transport equation for general cases of global illumination, modeling reflected illumination as an integral of incident radiation [S4, book]. Specific applications include simulating multiple scattering in hair using a photon mapping approach [S1].

## Sources
[S1] Simulating multiple scattering in hair using a photon mapping approach, https://doi.org/10.1145/1141911.1141995, fetched 2026-11-01
[S2] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S3] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S4] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)

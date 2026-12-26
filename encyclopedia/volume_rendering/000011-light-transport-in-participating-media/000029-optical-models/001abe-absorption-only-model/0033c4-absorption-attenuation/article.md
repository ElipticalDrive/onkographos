# Absorption Attenuation

Also called: Absorption Coefficient Model, Absorption Coefficient, Absorption Model

## Overview
Absorption Attenuation models the reduction of radiance as light travels through a participating medium, where energy is converted into other forms such as heat rather than scattered or emitted [S2, unofficial][S3, book]. It computes the exponential decay of light intensity based solely on the medium's absorption coefficient [S2, unofficial][S3, book].

## How it works
**Inputs and Outputs**
*   **Input**: Incident radiance $L_{initial}$ at position $p$ in direction $\omega$, the absorption coefficient field $\sigma_a(p, \omega)$, and the ray segment length $d$ [G].
*   **Output**: Exitant (surviving) radiance $L_{surviving}$ after traveling distance $d$ [G].

**Data Structures**
The absorption coefficient $\sigma_a$ is typically stored as a scalar field for grayscale or a vector field for spectral RGB [G]. If stored in a 3D grid, each voxel contains the value at that position [G]. Its units are reciprocal distance ($m^{-1}$ or $cm^{-1}$) [S3, book]. It takes any non-negative value and is not bounded by $[0, 1]$ [S3, book].

**Mathematical Formulation**
The differential change in radiance $dL$ over a differential distance $dt$ is governed by:
$$ dL(p, \omega) = -\sigma_a(p, \omega) L(p, \omega) dt $$
where $L(p, \omega)$ is the radiance at position $p$ in direction $\omega$, $\sigma_a(p, \omega)$ is the absorption coefficient, and $dt$ is the differential distance along the ray [S2, unofficial][S3, book]. Integrating this over a finite distance $d$ yields the surviving radiance:
$$ L_{surviving} = L_{initial} \cdot e^{-\int_0^d \sigma_a(p + t\omega, \omega) dt} $$
[S2, unofficial][S3, book]. The exponent is the optical depth $\tau(d)$:
$$ \tau(d) = \int_0^d \sigma_a(p + t\omega, \omega) dt $$
[S1, unofficial]. Transmittance is defined as $T = e^{-\tau(d)}$ [S1, unofficial].

**Parameters**
*   **$\sigma_a$ (Absorption Coefficient)**: Represents the probability density that light is absorbed per unit distance traveled in the medium [S3, book]. It can vary with position $p$ and direction $\omega$, though pbrt models it as purely a function of position [S3, book].
*   **Typical Values**: Not given in the sources [G].

**Algorithm Steps**
1. Initialize `optical_depth` = 0 [G].
2. Discretize the ray segment into $N$ sub-segments of length $dt = d/N$ [G].
3. Sample $\sigma_a$ at each sub-segment point and accumulate `optical_depth` += $\sigma_a \cdot dt$ [G].
4. Compute transmittance $T = e^{-\text{optical\_depth}}$ [G].
5. Compute $L_{surviving} = L_{initial} \times T$ [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_absorption_attenuation(L_initial, sigma_a_field, ray_origin, ray_direction, distance, num_samples):
    """
    Computes the radiance remaining after absorption over a distance.
    
    Args:
        L_initial: float or vec3, incident radiance at ray_origin.
        sigma_a_field: callable, returns sigma_a at a given 3D point.
        ray_origin: vec3, starting point p.
        ray_direction: vec3, direction omega (normalized).
        distance: float, length d of the segment.
        num_samples: int, number of discretization steps for integration.
        
    Returns:
        L_surviving: float or vec3, radiance after attenuation.
    """
    optical_depth = 0.0
    dt = distance / num_samples
    
    for i in range(num_samples):
        t = (i + 0.5) * dt
        current_pos = ray_origin + ray_direction * t
        sigma_a = sigma_a_field(current_pos)
        optical_depth += sigma_a * dt
        
    if optical_depth > 50.0:
        transmittance = 0.0
    else:
        transmittance = math.exp(-optical_depth)
        
    L_surviving = L_initial * transmittance
    return L_surviving
```

**Edge Cases and Pitfalls**
*   **Precision**: If optical depth is large, $e^{-\tau}$ underflows to 0.0, which is physically correct for opaque media; clamping or thresholding avoids unnecessary computation [G].
*   **Boundary Conditions**: The formula assumes the ray starts inside the medium or that $L_{initial}$ accounts for external attenuation [G].
*   **Directionality**: $\sigma_a$ may depend on $\omega$, but many implementations assume isotropy $\sigma_a(p)$ [S3, book].

## Subtopics

### [Transparency and Opacity](8074-transparency-and-opacity.md)
Transparency and Opacity quantify the attenuation of light as it travels through a participating medium, determining how much incident radiance is preserved versus blocked by absorption. This method isolates energy loss from redirection, serving as the foundational attenuation model for volume rendering before compositing with emission or scattering.

### [Fragment Attenuation Models](18491-fragment-attenuation-models.md)
Fragment Attenuation Models compute a scalar attenuation factor $A(d)$ as a function of the distance $d$ traveled by a ray through a volume segment, using empirical uniform float parameters. They build on [Absorption Attenuation](7104-absorption-attenuation.md) by replacing physical coefficient derivation with distance-based empirical falloff [G]. They are distinct from [Transparency and Opacity](8074-transparency-and-opacity.md) in that they explicitly model distance-dependent signal decay rather than binary or alpha-blended surface states [G].

## Operating characteristics
*   **Time Complexity**: Not given in the sources [G].
*   **Memory Complexity**: Not given in the sources [G].
*   **Strengths**: Not given in the sources [G].
*   **Limitations**: Not given in the sources [G].
*   **When to use**: Not given in the sources [G].
*   **When not to use**: Not given in the sources [G].

## Background
The differential form $dL = -\sigma_a L dt$ is standard in offline rendering literature [S2, unofficial][S3, book]. The concept of optical depth is widely used in atmospheric rendering and medical imaging [G]. The absorption model is derived from the Beer-Lambert law [G].

## Sources
[S1] Volume Rendering Volume Rendering, https://docslib.org/doc/1400821/volume-rendering, fetched 2026-10-28 (unofficial)
[S2] Volume Rendering in Offline Renderer · A Graphics Guy's Note, https://agraphicsguynotes.com/posts/volume_rendering_in_offline_renderer/, fetched 2026-10-28 (unofficial)
[S3] 11.1 Volume Scattering Processes, https://pbr-book.org/4ed/Volume_Scattering/Volume_Scattering_Processes, fetched 2026-10-29 (book)

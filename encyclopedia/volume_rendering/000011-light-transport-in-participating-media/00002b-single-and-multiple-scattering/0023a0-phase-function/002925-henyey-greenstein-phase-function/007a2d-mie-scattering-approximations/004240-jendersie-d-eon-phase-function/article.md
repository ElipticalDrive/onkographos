# Jendersie-d’Eon Phase Function
Also called: Jendersie-d'Eon
## Overview
The Jendersie-d’Eon phase function is a model that approximates actual Mie scattering by water droplets, providing a more realistic forward scattering peak than the Henyey-Greenstein phase function [S1][S2, unofficial]. It is specifically used in Redshift for cloud rendering to model the optical properties of water droplets [S2, unofficial].

## How it works
The Jendersie-d’Eon model approximates the true Mie scattering of water droplets, capturing a more realistic forward peak than the Henyey-Greenstein model [S1][S2, unofficial].

**Inputs and Outputs:**
*   **Input:** Incident direction $\omega_i$, outgoing direction $\omega_s$ [G].
*   **Output:** Phase function value $p(\omega_s, \omega_i)$ representing the probability density of scattering into $\omega_s$ [G].

**Data Structures:**
Not given in the sources [S1][S2, unofficial].

**Steps:**
1. Compute the cosine of the scattering angle $\theta$ between $\omega_i$ and $\omega_s$ using the dot product: $\cos \theta = \omega_i \cdot \omega_s$ [G].
2. Evaluate the phase function $p(\cos \theta)$ using the model's parameters [G]. The exact mathematical formula is not provided in the cited sources [S1][S2, unofficial].
3. Return the resulting phase value [G].

**Formulas:**
Not given in the sources [S1][S2, unofficial].

**Parameters:**
Not given in the sources [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def jendersie_deon_phase(omega_i, omega_s):
    """Evaluate the Jendersie-d'Eon phase function."""
    # Compute cosine of scattering angle
    cos_theta = max(-1.0, min(1.0, dot(omega_i, omega_s)))
    # The exact evaluation formula is not provided in the sources [S1][S2, unofficial].
    # A complete implementation requires the specific Mie approximation equations.
    return cos_theta
```

## Subtopics

### Henyey-Greenstein Phase Function
A parent model using a single anisotropy parameter $g$ [G]. Choose when computational simplicity is prioritized over physical accuracy for water droplets [G]. [Henyey-Greenstein Phase Function](1010-henyey-greenstein-phase-function.md)

### Cornette and Shanks Phase Function
A sibling model for particulate scattering [G]. Choose for different types of particulate media where Jendersie-d’Eon's water-droplet focus is not applicable [G]. [Cornette and Shanks Phase Function](1710-cornette-and-shanks-phase-function.md)

### Multiple Octaves Phase Function
A sibling model using layered scattering [G]. Choose for complex, multi-scale scattering effects [G]. [Multiple Octaves Phase Function](4939-multiple-octaves-phase-function.md)

### HG-Draine Blend Mie Approximation
A sibling model blending Henyey-Greenstein with Mie theory [G]. Choose when a hybrid approach is preferred [G]. [HG-Draine Blend Mie Approximation](10011-hg-draine-blend-mie-approximation.md)

## Operating characteristics
The Jendersie-d’Eon model provides a more realistic forward scattering peak than Henyey-Greenstein, which is critical for accurately rendering the bright edges of clouds illuminated from behind [S1][S2, unofficial]. It is available in Redshift specifically for cloud rendering [S2, unofficial]. Specific time and memory complexity metrics are not given in the sources [S1][S2, unofficial].

## Background
The Henyey-Greenstein phase function is a classic model dating back to a 1941 astrophysics paper [S1][S2, unofficial]. The Jendersie-d’Eon model is a newer alternative introduced to better approximate the true Mie scattering of water droplets, addressing the limitations of the single-anisotropy Henyey-Greenstein model for cloud rendering [S1][S2, unofficial].

## Sources
[S1] Introduction to Volumetric Rendering, https://help.maxon.net/c4d/2027/en-us/Content/html/What_is_Volumetric_Rendering.html, fetched 2026-10-29
[S2] ボリュームレンダリングとは？雲から爆発まで, https://www.maxon.net/ja/article/volumetric-rendering?srsltid=AYCX9vK-JecQAKHX24X4ZdtRcP9GsOjvBnGwCqB51LzXFIekQMframwI, fetched 2026-10-30 (unofficial)

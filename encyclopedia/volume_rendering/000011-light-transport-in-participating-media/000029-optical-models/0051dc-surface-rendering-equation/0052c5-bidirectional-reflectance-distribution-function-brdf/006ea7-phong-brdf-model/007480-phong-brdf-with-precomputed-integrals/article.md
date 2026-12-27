# Phong BRDF with Precomputed Integrals

Also called: Phong BRDF Shading with Precomputed Integrals, Precomputed Phong Shading

## Overview
This method accelerates the evaluation of the Phong BRDF model by precomputing the integrals of incoming radiance over the hemisphere, replacing slow per-pixel numerical integration with table lookups and interpolation [S1, book]. It is distinguished from standard Phong shading by its reliance on precomputed hemispherical integrals for both diffuse and specular components, and from [Phong BRDF Model](21654-phong-brdf-model.md) by its focus on runtime speed via tabulation rather than differentiable optimization of material parameters [S1, book].

## How it works
**Inputs and Outputs:**
- Inputs: Incoming radiance field $I(\omega, k)$, surface normal $N$, view direction $V$, wavelength $k$, and Phong parameters $d(k)$, $s$, $c$ [S1, book].
- Outputs: Surface intensity $S(V, k)$ [S1, book].

**Data Structures:**
- Diffuse Table: A grid indexed by sampled surface normals $N$ [S1, book]. Stores the precomputed integral $\int_{\Omega^+} I(\omega, k) \cos \theta \, d\omega$ [S1, book]. Exact layouts (fields, sizes, bit packing): Not given in the sources [S1, book].
- Specular Table: A grid indexed by the vector $Q$, where $Q$ is the 180° rotation of $V$ about $N$ [S1, book]. Stores the precomputed integral $\int_{S^2} I(\omega, k) \{-\omega \cdot Q\}^c \, d\omega$ [S1, book].

**Numbered Steps:**
1. Diffuse Precomputation: Compute the integral $D(N, k) = \int_{\Omega^+} I(\omega, k) \cos \theta \, d\omega$ for a set of sampled normals $N$ and store in the Diffuse Table [S1, book]. The same table can be used for diffuse transmission by querying with the opposite normal $-N$ [S1, book].
2. Specular Precomputation: Define $Q$ as the 180° rotation of $V$ about $N$ [S1, book]. Replace the integral over the hemisphere with an integral over the full unit sphere $S^2$, assuming specular reflection from the back of the surface, and compute $Specular(Q, k) = \int_{S^2} I(\omega, k) \{-\omega \cdot Q\}^c \, d\omega$ [S1, book]. Store in the Specular Table for sampled $Q$ vectors [S1, book].
3. Shading: Retrieve $D(N, k)$ from the Diffuse Table via interpolation using the current surface normal $N$ [S1, book]. Compute $Q$ by rotating $V$ 180° about $N$ [S1, book]. Retrieve $Specular(Q, k)$ from the Specular Table via interpolation using $Q$ [S1, book]. Compute final intensity $S(V, k) = d(k) D(N, k) + s \cdot Specular(Q, k)$ [S1, book]. Add direct sunlight contribution using the standard Phong BRDF if the point is not in shadow [S1, book].

**Formulas:**
The Phong BRDF is defined as [S1, book]:
$$ f(\omega, V, N, k) \cos \theta = d(k) \cos \theta + s \{R \cdot V\}^c $$
Where:
- $\omega$ is the incoming light direction (opposite to the incident ray) [S1, book].
- $V$ is the outgoing view direction [S1, book].
- $N$ is the surface normal [S1, book].
- $k$ is the wavelength [S1, book].
- $\theta$ is the angle between the light direction $\omega$ and the surface normal $N$ [S1, book].
- $d(k)$ is the wavelength-dependent diffuse reflection coefficient [S1, book].
- $s$ is the wavelength-independent specular reflection coefficient [S1, book].
- $R$ is the mirror reflection of $\omega$ about $N$ (180° rotation of $\omega$ about $N$) [S1, book].
- $c$ is the specular exponent [S1, book].
- The term $\{R \cdot V\}$ is defined as $R \cdot V$ if $R \cdot \omega > 0$, and $0$ otherwise [S1, book].

The surface intensity $S(V, k)$ is the integral of incoming radiance weighted by the BRDF over the upper hemisphere $\Omega^+$:
$$ S(V, k) = \int_{\Omega^+} I(\omega, k) f(-\omega, V, N, k) \cos \theta \, d\omega $$
Splitting into diffuse and specular parts:
$$ S(V, k) = d(k) \int_{\Omega^+} I(\omega, k) \cos \theta \, d\omega + s \int_{\Omega^+} I(\omega, k) \{R \cdot V\}^c \, d\omega $$

**Parameters:**
- $s$: Specular coefficient. Kept independent of wavelength $k$ to produce uncolored highlights, appropriate for waxy leaf coatings [S1, book]. Typical values: Not given in the sources [S1, book].
- $c$: Specular exponent. Large values are appropriate for glossy surfaces [S1, book]. Typical values: Not given in the sources [S1, book].

**Edge Cases and Pitfalls:**
- Extending the specular integral to the full sphere introduces error for glancing viewing rays where $Q$ is near the hemisphere boundary [S1, book]. This error is acceptable because the Fresnel reflection law predicts brighter highlights in these cases anyway [S1, book].
- The special dot product $\{R \cdot V\}$ must be zero if $R \cdot \omega \le 0$ [S1, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def precompute_tables(radiance_field, sampled_normals, sampled_Qs, wavelength):
    diffuse_table = {}
    specular_table = {}
    for N in sampled_normals:
        # Diffuse integral over upper hemisphere
        diffuse_table[N] = integrate_hemisphere(radiance_field, N, wavelength, mode='diffuse')
    for Q in sampled_Qs:
        # Specular integral over full sphere (assumes back-surface specular reflection)
        specular_table[Q] = integrate_sphere(radiance_field, Q, wavelength, mode='specular')
    return diffuse_table, specular_table

def shade_surface(N, V, wavelength, diffuse_table, specular_table, direct_sunlight, in_shadow):
    # Interpolate diffuse contribution
    D = interpolate(diffuse_table, N)
    # Compute Q: 180 degree rotation of V about N
    Q = rotate_180(V, N)
    # Interpolate specular contribution
    Spec = interpolate(specular_table, Q)
    # Combine precomputed integrals
    S = d(wavelength) * D + s * Spec
    # Add direct sunlight if not in shadow
    if not in_shadow:
        S += phong_direct_light(N, V, wavelength)
    return S
```

## Operating characteristics
- Time and Memory Complexity: $O(1)$ per pixel for shading, replacing $O(N)$ integration [S1, book]. Memory scales as $O(N_{samples})$ for the precomputed tables, where $N_{samples}$ is the number of sampled normals and $Q$ vectors [S1, book].
- Measured Performance: Not given in the sources [S1, book].
- Scaling: Not given in the sources [S1, book].
- Strengths and Limitations: Strengths include significant speedup for global illumination in vegetation by avoiding per-pixel integration [S1, book]. Limitations include approximation error for glancing viewing rays in the specular component and the requirement for precomputation storage [S1, book].
- When to Use: When rendering scenes with many surfaces (e.g., vegetation) where Phong BRDF is appropriate and avoiding slow per-pixel integration is critical [S1, book].
- When Not to Use: When high accuracy for glancing angles is required, as extending the specular integral to the full sphere introduces error near the hemisphere boundary [S1, book].

## Background
This method was developed for global illumination in vegetation, specifically for modeling the waxy outer coating of leaves [S1, book]. It builds on the Phong shading model [Bui] and uses precomputation techniques proposed by Miller and Hoffman [Mill] for diffuse reflection and by Cabral, Max, and Springmeyer [Cabr] for specular reflection [S1, book].

## Sources
[S1] Plane parallel radiance transport for global illumination in vegetation, https://www.osti.gov/biblio/649229, fetched 2026-10-26 (book)

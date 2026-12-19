# Green's Propagator for Participating Media

Also called: Green Function, Green Propagator, Green's function method, Propagator G, Radiative Transfer Propagator

## Overview
The Green's propagator $G$ is the fundamental solution to the homogeneous time-dependent radiative transfer equation (TDRT), representing the radiance at a point $\mathbf{x}$ in direction $\vec{\omega}$ after traveling a path length $s$, resulting from a point directional light source at $\mathbf{x}'$ in direction $\vec{\omega}'$ [S1, S2][S3, unofficial]. It serves as the kernel for computing the full radiance field via convolution with the initial source distribution, effectively decoupling the medium's transport properties from the specific light source configuration [S1][S3, S4, unofficial]. Unlike the [Standard volume rendering equation](1165-standard-volume-rendering-equation.md) which integrates emission and scattering along a single ray, the propagator formulation treats light transport as a linear evolution operator, allowing the superposition of contributions from arbitrary source distributions [S1][S3, unofficial].

## How it works
### Inputs and outputs
- **Inputs**:
  - Path length $s \ge 0$.
  - Observation position $\mathbf{x} \in \mathbb{R}^3$ and direction $\vec{\omega} \in S^2$.
  - Source position $\mathbf{x}' \in \mathbb{R}^3$ and direction $\vec{\omega}' \in S^2$.
  - Medium properties: absorption coefficient $c(\mathbf{x})$ (or $a(\mathbf{x})$), scattering coefficient $b(\mathbf{x})$, and phase function $P(\vec{\omega}, \vec{\omega}')$.
- **Output**:
  - The propagator value $G(s, \mathbf{x}, \vec{\omega}, \mathbf{x}', \vec{\omega}')$, representing the radiance contribution.

### Data structures
The propagator is a function $G: \mathbb{R}_{\ge 0} \times \mathbb{R}^3 \times S^2 \times \mathbb{R}^3 \times S^2 \to \mathbb{R}$. In numerical implementations, it is often decomposed into direct ($G_d$) and scattered ($G_s$) components, or evaluated analytically for specific cases (e.g., no scattering).

### Formulas
The propagator $G$ satisfies the homogeneous TDRT [S1][S4, unofficial]:

$$
\left( \frac{\partial}{\partial s} + \vec{\omega} \cdot \nabla + c(\mathbf{x}) \right) G(s, \mathbf{x}, \vec{\omega}, \mathbf{x}', \vec{\omega}') = b(\mathbf{x}) \int_{4\pi} P(\vec{\omega}, \vec{\omega}'') G(s, \mathbf{x}, \vec{\omega}'', \mathbf{x}', \vec{\omega}') d\omega''
$$

with the initial condition at $s=0$ [S1, S2][S3, S4, unofficial]:

$$
G(s = 0, \mathbf{x}, \vec{\omega}, \mathbf{x}', \vec{\omega}') = \delta(\mathbf{x} - \mathbf{x}') \delta(\vec{\omega} - \vec{\omega}')
$$

where $\delta$ is the Dirac delta function. Physically, this represents a point source emitting at time zero [S1][S3, unofficial].

The full radiance $L(s, \mathbf{x}, \vec{\omega})$ is obtained by convolving the propagator with the initial source radiance distribution $L_0(\mathbf{x}', \vec{\omega}')$ [S1][S3, unofficial]:

$$
L(s, \mathbf{x}, \vec{\omega}) = \int G(s, \mathbf{x} - \mathbf{x}', \vec{\omega}, \vec{\omega}') L_0(\mathbf{x}', \vec{\omega}') d\mathbf{x}' d\vec{\omega}'
$$

For general source terms $S(\mathbf{x}', \vec{\omega}')$, the solution is [S4, unofficial]:

$$
L(\mathbf{x}, \hat{\mathbf{n}}) = \int_0^\infty ds \int d^3x' \int d\Omega' G(s, \mathbf{x}, \hat{\mathbf{n}}; \mathbf{x}', \hat{\mathbf{n}}') S(\mathbf{x}', \hat{\mathbf{n}}')
$$

### Steps to compute the propagator
1. **Check causality**: If $s < |\mathbf{x} - \mathbf{x}'|$, return $0$. A ray cannot arrive at $\mathbf{x}$ from $\mathbf{x}'$ in a path length shorter than the Euclidean distance [S4, unofficial].
2. **Decompose the propagator**: Split $G$ into direct (unscattered and single-scattered) light $G_d$ and multiply-scattered (indirect) light $G_s$ [S3, S4, unofficial]:
   $$ G = G_d + G_s $$
   where $G_d = G_{single}$ [S3, unofficial].
3. **Compute the no-scattering component ($G_{noscatter}$)**:
   If $b(\mathbf{x}) = 0$, the propagator is [S1, S2][S3, unofficial]:
   $$
   G_{noscatter}(s, \mathbf{x}, \vec{\omega}, \mathbf{x}', \vec{\omega}') = \delta(\mathbf{x} - \vec{\omega}s - \mathbf{x}') \delta(\vec{\omega} - \vec{\omega}') \exp \left( - \int_0^s c(\mathbf{x} - \vec{\omega}(s - s')) ds' \right)
   $$
   This represents light traveling in a straight line and attenuated by absorption [S1][S3, unofficial].
4. **Compute the single-scattering component ($G_{single}$)**:
   $G_{single}$ includes the no-scattering term and light scattered exactly once [S3, unofficial]:
   $$
   \begin{aligned}
   G_{single}(s, \mathbf{x}, \vec{\omega}, \mathbf{x}', \vec{\omega}') &= G_{noscatter}(s, \mathbf{x}, \vec{\omega}, \mathbf{x}', \vec{\omega}') + \\
   &\int_0^s ds' \int_{|\mathbf{x}'' - \mathbf{x}'| = s'} \int_{S_2} \left( G_{noscatter}(s - s', \mathbf{x}, \vec{\omega}, \mathbf{x}'', \vec{\omega}'') \times b(\mathbf{x}'') \right. \\
   &\left. \int_{S_2} P(\mathbf{x}'', \vec{\omega}'', \vec{\omega}''') G_{noscatter}(s', \mathbf{x}'', \vec{\omega}'', \mathbf{x}', \vec{\omega}') d\omega'' d\omega''' d\mathbf{x}'' \right)
   \end{aligned}
   $$
   This integrates over all possible intermediate scattering points $\mathbf{x}''$ and directions $\vec{\omega}''$ [S3, unofficial].
5. **Compute the multiply-scattered component ($G_s$)**:
   The initial condition for $G_s$ is zero [S3, unofficial]:
   $$ G_s(s = 0, \mathbf{x}, \vec{\omega}, \mathbf{x}', \vec{\omega}') = 0 $$
   Alternatively, $G$ can be split into unscattered and scattered parts using a transmission function $T$ [S4, unofficial]:
   $$
   G(s, \mathbf{x}, \hat{\mathbf{n}}; \mathbf{x}', \hat{\mathbf{n}}') = \delta(\mathbf{x} - \mathbf{x}' - \hat{\mathbf{n}}s) \delta(\hat{\mathbf{n}} - \hat{\mathbf{n}}') T(0, s, \mathbf{x}, \hat{\mathbf{n}}) + \Delta G(s, \mathbf{x}, \hat{\mathbf{n}}; \mathbf{x}', \hat{\mathbf{n}}')
   $$
   where $\Delta G$ is the scattered portion with $\Delta G(s=0) = 0$ [S4, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def green_propagator_no_scatter(s, x, omega, x_prime, omega_prime, c):
    """
    Computes the Green's propagator for a medium with no scattering (b=0).
    """
    # Check causality
    if s < norm(x - x_prime):
        return 0.0
    
    # Check direction match
    if not is_close(omega, omega_prime):
        return 0.0
    
    # Check position match along the ray
    # x should be x_prime + omega * s
    if not is_close(x, x_prime + omega * s):
        return 0.0
    
    # Compute optical depth (attenuation)
    # Integral from 0 to s of c(x - omega*(s - s')) ds'
    # Let t = s - s', dt = -ds'. When s'=0, t=s. When s'=s, t=0.
    # Integral becomes integral from 0 to s of c(x - omega*t) dt
    optical_depth = 0.0
    num_samples = 100 # Implementation detail for numerical integration
    dt = s / num_samples
    for i in range(num_samples):
        t = i * dt
        pos = x - omega * t
        optical_depth += c(pos) * dt
    
    return exp(-optical_depth)

def green_propagator_single_scatter(s, x, omega, x_prime, omega_prime, c, b, P):
    """
    Computes the Green's propagator for single scattering.
    """
    # Direct (no-scatter) term
    g_direct = green_propagator_no_scatter(s, x, omega, x_prime, omega_prime, c)
    
    # Single-scatter term
    # Integral over intermediate path length s' from 0 to s
    # Integral over intermediate position x'' on sphere |x'' - x'| = s'
    # Integral over intermediate directions omega'', omega'''
    
    g_scatter = 0.0
    num_s_samples = 50
    ds = s / num_s_samples
    
    for i in range(num_s_samples):
        s_prime = i * ds
        s_remaining = s - s_prime
        
        # Integrate over the sphere of radius s' centered at x'
        # This represents all possible scattering points x'' reachable from x' in distance s'
        # For numerical implementation, sample points on this sphere
        num_sphere_samples = 50
        for j in range(num_sphere_samples):
            x_double_prime = sample_point_on_sphere(x_prime, s_prime)
            
            # Check if x_double_prime is within the medium bounds (if applicable)
            if not is_in_medium(x_double_prime):
                continue
                
            # Attenuation from x' to x''
            g_in = green_propagator_no_scatter(s_prime, x_double_prime, omega_double_prime, x_prime, omega_prime, c)
            
            # Note: The formula integrates over omega'' and omega'''
            # The term G_noscatter(s-s', x, omega, x'', omega'') requires omega''
            # The term G_noscatter(s', x'', omega'', x', omega') requires omega''
            # We must integrate over all possible incoming directions omega'' at x''
            
            # Simplified numerical integration over directions
            num_dir_samples = 50
            for k in range(num_dir_samples):
                omega_double_prime = sample_direction_on_sphere()
                
                # Attenuation from x'' to x
                g_out = green_propagator_no_scatter(s_remaining, x, omega, x_double_prime, omega_double_prime, c)
                
                # Phase function P(x'', omega'', omega''')
                # Note: The source formula uses P(x'', omega'', omega''') where omega''' is the outgoing direction from x'' towards x
                # But G_noscatter(x, omega, x'', omega'') implies the ray arrives at x from x'' with direction omega.
                # So the outgoing direction from x'' must be (x - x'') / |x - x''|.
                # Let omega_out = normalize(x - x_double_prime)
                
                omega_out = normalize(x - x_double_prime)
                
                # Phase function P(x'', omega_in, omega_out)
                # Here omega_in is omega_double_prime (incoming to x'')
                # omega_out is the direction towards x
                phase = P(x_double_prime, omega_double_prime, omega_out)
                
                # Scattering coefficient b(x'')
                b_val = b(x_double_prime)
                
                # Contribution
                # The integral in the source is:
                # int ds' int_{|x''-x'|=s'} int_{S2} G_noscatter(s-s', x, omega, x'', omega'') * b(x'') * int_{S2} P(...) G_noscatter(s', x'', omega'', x', omega') domega'' domega''' dx''
                # Note: The source formula has a slight ambiguity in variable names for the inner integral.
                # Standard single scattering:
                # L = int ds' int dx'' G(x, x'') * b(x'') * P(x'', omega_in, omega_out) * G(x'', x')
                # Here G(x, x'') is the no-scatter propagator from x'' to x.
                # G(x'', x') is the no-scatter propagator from x' to x''.
                
                # The source formula integrates over omega'' (incoming to x'') and omega''' (outgoing from x'')?
                # Actually, the standard single scattering term is:
                # int ds' int dx'' G_noscatter(s-s', x, omega, x'', omega_out) * b(x'') * P(x'', omega_in, omega_out) * G_noscatter(s', x'', omega_in, x', omega')
                # where omega_out = normalize(x - x'') and omega_in is integrated over.
                
                # The source formula [S3, unofficial] Eq 7:
                # int ds' int_{|x''-x'|=s'} int_{S2} (G_noscatter(s-s', x, omega, x'', omega'') * b(x'') * int_{S2} P(x'', omega'', omega''') G_noscatter(s', x'', omega'', x', omega') domega'' domega''' dx'')
                # This seems to integrate over omega'' (incoming to x'') and omega''' (outgoing from x'').
                # But G_noscatter(s-s', x, omega, x'', omega'') implies the ray arrives at x from x'' with direction omega.
                # This requires the ray to leave x'' in direction omega. So omega''' should be omega.
                # And G_noscatter(s', x'', omega'', x', omega') implies the ray arrives at x'' from x' with direction omega''.
                # So the integral is over omega'' (incoming direction at x'').
                # The term P(x'', omega'', omega''') scatters from omega'' to omega'''.
                # And G_noscatter(s-s', x, omega, x'', omega''') requires the ray to leave x'' in direction omega''' and arrive at x in direction omega.
                # So omega''' must be equal to omega (normalized x - x'').
                
                # Therefore, the inner integral over omega''' collapses to a delta function or is fixed.
                # Let's assume the standard interpretation:
                # omega_out = normalize(x - x_double_prime)
                # omega_in = omega_double_prime
                
                # Contribution
                term = g_out * b_val * phase * g_in
                g_scatter += term * (ds * sphere_area / num_sphere_samples * (4*pi / num_dir_samples))
                
    return g_direct + g_scatter
```

### Parameters and typical values
- $c(\mathbf{x})$: Absorption coefficient. Typical values depend on the medium (e.g., fog, smoke).
- $b(\mathbf{x})$: Scattering coefficient.
- $P(\vec{\omega}, \vec{\omega}')$: Phase function (e.g., Henyey-Greenstein).
- $s$: Path length.

### Edge cases and pitfalls
- **Causality**: $G$ is zero for $s < |\mathbf{x} - \mathbf{x}'|$ [S4, unofficial].
- **Precision**: Numerical integration of the optical depth and scattering integrals requires sufficient sampling to avoid noise, especially for high optical depths [S3, unofficial].
- **Boundaries**: The propagator assumes an infinite medium or no nearby surfaces. If surfaces are present, boundary conditions must be handled separately [S4, unofficial].

## Subtopics

### Transport Operator
An operator $\mathbf{G}$ that acts on an outgoing radiance field $g$ (emission or scattering) to produce the incoming radiance field at a point, accounting for attenuation along the ray [S5, unofficial]. It is defined as [S5, unofficial]:
$$
<\mathbf{G} g>(\mathbf{x}, \boldsymbol{\omega}) := \int_0^{\|\mathbf{x}_S - \mathbf{x}\|} T(\mathbf{x}', \mathbf{x}) g(\mathbf{x}', -\boldsymbol{\omega}) \, ds + T(\mathbf{x}_S, \mathbf{x}) g(\mathbf{x}_S, -\boldsymbol{\omega})
$$
where $T$ is the transmission function and $\mathbf{x}_S$ is the surface intersection [S5, unofficial].

## Operating characteristics
- **Time Complexity**: Computing the full propagator for multiple scattering is generally intractable analytically and requires numerical approximation (e.g., path tracing, diffusion approximation). The no-scatter case is $O(1)$ if the medium is homogeneous, or $O(N)$ for numerical integration of optical depth. Single scattering is $O(N^2)$ or higher depending on sampling.
- **Memory Complexity**: Depends on the representation of the medium and the propagator. If stored explicitly, it is high. Usually, it is computed on the fly.
- **Strengths**: Provides a unified framework for light transport, separating medium properties from source properties. Useful for analytical solutions in simple media and for deriving numerical methods [S1][S3, unofficial].
- **Limitations**: The full propagator is complex to compute for multiple scattering. The no-scatter formulation is equivalent to simple raytracing with fog attenuation, which is efficient but limited [S2][S3, unofficial].

## Background
The concept of the Green function has been used in neutron transport theory, providing an approach to solving radiative transfer problems with arbitrary boundary conditions by first finding the solution $G$ of elementary transfer problems and then forming the complete solution using the superposition principle [S1]. The Green propagator formulation is equivalent to the idea of radiative process introduced by Preisendorfer [S1]. It is widely used in computer graphics for volume rendering, particularly in the context of single scattering and no-scattering approximations [S2][S3, unofficial].

## Sources
[S1] Path Integration for Light Transport in Volumes, https://doi.org/10.2312/egwr/egwr03/052-063, fetched 2026-10-26
[S2] PDF Practical Rendering of Multiple Scattering Effects in Participating Media, https://cseweb.ucsd.edu/~ravir/HRPIEG.pdf, fetched 2026-10-28
[S3] PDF Practical Rendering of Multiple Scattering Effects in ParticipatingMedia, https://www.cs.cornell.edu/courses/cs667/2005sp/readings/premoze04.pdf, fetched 2026-10-28 (unofficial)
[S4] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
[S5] ボリュームレンダリング方程式(Volume Rendering Equation) 2, https://rayspace.xyz/notes/VLTE2/, fetched 2026-10-30 (unofficial)

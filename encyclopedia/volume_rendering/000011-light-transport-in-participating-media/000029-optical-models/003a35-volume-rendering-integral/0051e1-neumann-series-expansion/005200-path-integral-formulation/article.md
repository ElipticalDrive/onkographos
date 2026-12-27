# Path Integral Formulation

Also called: Path Space Integral, Path Integral Representation, Path Integral Formulation for Volume Rendering, Sum over paths

## Overview
The Path Integral Formulation expresses the light transport integral equation as a sum over all possible light paths $\mathcal{P}$ connecting light sources to the sensor, where each path is weighted by its attenuation and scattering contributions [S1][S3, book][S4, unofficial]. It reformulates the integral equation of transfer as a sum over paths of scattering events, allowing for an arbitrary sequence of 2D surface locations and 3D positions in a participating medium [S3, book]. This formalism serves as a prerequisite for constructing participating medium-aware bidirectional integrators [S3, book].

## How it works

### Inputs and Outputs
**Inputs:**
*   Sensor importance function $W_e(\mathbf{x}_0, \mathbf{x}_1)$ [S1][S5, unofficial].
*   Emissive sources $L_e(\mathbf{x}_k, \mathbf{x}_{k-1})$ [S1][S5, unofficial].
*   Surface BSDF $f_s$ and volumetric phase function $f_p$ [S1][S3, book][S5, unofficial].
*   Scattering coefficient $\sigma_s(\mathbf{x})$ and extinction coefficient $c(\mathbf{x})$ [S1][S4, unofficial][S5, unofficial].
*   Geometry: Surface $\mathcal{M}$ and Volume $\mathcal{V}$ [S3, book][S5, unofficial].

**Output:**
*   Measured intensity $I$ [S1][S5, unofficial].

### Data Structures
The method operates on the **Path Space** $\mathcal{P}$, defined as the union of path spaces for all lengths $k$ and types $\vec{c}$:
$$ \mathcal{P} := \bigcup_{k=1}^\infty \bigcup_{\vec{c} \in \{0,1\}^{k+1}} \mathcal{P}_k^{\vec{c}} $$
[S5, unofficial]

*   **Path Type Vector $\vec{c}$**: A binary vector of length $k+1$ where $\vec{c}_i = 0$ indicates vertex $\mathbf{x}_i$ is on surface $\mathcal{M}$, and $\vec{c}_i = 1$ indicates it is in volume $\mathcal{V}$ [S5, unofficial].
*   **Path Space $\mathcal{P}_k^{\vec{c}}$**: The Cartesian product of domains for vertices $\mathbf{x}_0, \dots, \mathbf{x}_k$ based on $\vec{c}$ [S3, book][S5, unofficial].
*   **Measure $d\mu_k^{\vec{c}}$**: Defined as the product of area measures $dA$ for surface vertices and volume measures $dV$ for volume vertices [S3, book][S5, unofficial]:
    $$ d\mu_k^{\vec{c}}(\bar{\mathbf{x}}_k) := \prod_{i=0}^k \begin{cases} dA(\mathbf{x}_i) & \text{if } \vec{c}_i = 0 \\ dV(\mathbf{x}_i) & \text{if } \vec{c}_i = 1 \end{cases} $$
    [S5, unofficial]

### Generalized Scattering Function
To unify surface and volume interactions, a generalized scattering distribution function $\bar{f}$ is used [S3, book][S5, unofficial]:
$$ \bar{f}(\mathbf{x}' \to \mathbf{x} \to \mathbf{x}'') := \begin{cases} f_s(\mathbf{x}' \to \mathbf{x} \to \mathbf{x}'') & \mathbf{x} \in \mathcal{M} \\ \sigma_s(\mathbf{x}) f_p(\mathbf{x}' \to \mathbf{x} \to \mathbf{x}'') & \mathbf{x} \in \mathcal{V} \end{cases} $$
[S5, unofficial]

### Geometric Term
The geometric term $G$ depends on the location of the target vertex $\mathbf{x}_k$ in the connection $\mathbf{x}_{k-1} \to \mathbf{x}_k \to \mathbf{x}_{k+1}$ [S1]:
*   If $\mathbf{x}_k$ is on surface: $G(\mathbf{x}_{k-1}, \mathbf{x}_k) = \frac{N(\mathbf{x}_{k-1}) \cdot \omega_{\mathbf{x}_{k-1}\mathbf{x}_k} \, N(\mathbf{x}_k) \cdot \omega_{\mathbf{x}_k\mathbf{x}_{k+1}}}{\|\mathbf{x}_{k-1} - \mathbf{x}_k\|^2}$ [S1].
*   If $\mathbf{x}_k$ is in medium: $G(\mathbf{x}_{k-1}, \mathbf{x}_k) = \left( \int_0^{\|\mathbf{x}_{k-1}-\mathbf{x}_k\|} ds \right)^{-2}$ [S1].

### Formulas
The total intensity $I$ is the integral over the total path space $\mathcal{P}$ [S1][S5, unofficial]:
$$ I = \int_{\mathcal{P}} f(\bar{\mathbf{x}}) \, d\mu(\bar{\mathbf{x}}) $$
[S1]

Expanded by path length $k$ and type $\vec{c}$ [S5, unofficial]:
$$ I_j = \sum_{k=1}^\infty \sum_{\vec{c} \in \{0,1\}^{k+1}} \int_{\mathcal{P}_k^{\vec{c}}} f_j(\bar{\mathbf{x}}_k) \, d\mu_k^{\vec{c}}(\bar{\mathbf{x}}_k) $$
[S5, unofficial]

The integrand $f_j$ for a path $\bar{\mathbf{x}}_k = (\mathbf{x}_0, \dots, \mathbf{x}_k)$ is [S1][S5, unofficial]:
$$ f_j(\bar{\mathbf{x}}_k) = W_e^j(\mathbf{x}_1 \to \mathbf{x}_0) G(\mathbf{x}_1 \to \mathbf{x}_0) \prod_{i=1}^{k-1} \left[ \bar{f}(\mathbf{x}_{i+1} \to \mathbf{x}_i \to \mathbf{x}_{i-1}) G(\mathbf{x}_{i+1} \to \mathbf{x}_i) \right] L_e(\mathbf{x}_k \to \mathbf{x}_{k-1}) $$
[S5, unofficial]

### Functional Integral Formulation (Curved Paths)
For a more general treatment involving curved paths, the path is defined by a unit tangent vector $\hat{\beta}(s')$ [S4, unofficial]. The position is $\mathbf{x}' + \int_0^{s'} ds'' \hat{\beta}(s'')$ [S4, unofficial]. The propagator $\Delta G$ for multiple scattering ($L_{2+}$) is expressed as a functional integral over path tangents $\hat{\beta}$ and auxiliary momentum variables $\mathbf{p}$ [S4, unofficial]:

$$ \Delta G(s, \mathbf{x}, \hat{\mathbf{n}}; \mathbf{x}', \hat{\mathbf{n}}') = \int d\mu_\beta \int d\mu_p \, \delta \left( \mathbf{x} - \mathbf{x}' - \int_0^s ds' \hat{\beta}(s') \right) \delta(\hat{\beta}(0) - \hat{\mathbf{n}}') \delta(\hat{\beta}(s) - \hat{\mathbf{n}}) \times \mathcal{T}(\hat{\beta}) $$
[S4, unofficial]

Where $\mathcal{T}(\hat{\beta})$ is the transmissivity term using the Fourier transform of the phase function $\tilde{Z}(\mathbf{p})$ and the dimensionless scattering variable $\ell$ [S4, unofficial]:
$$ \mathcal{T}(\hat{\beta}) = \exp \left\{ -\ell \frac{\kappa_c}{\kappa_b} \right\} \exp \left( i \int_0^\ell d\ell' \mathbf{p}(\ell') \cdot \frac{d\hat{\beta}(\ell')}{d\ell'} \right) \left\{ \exp \left\{ \int_0^\ell d\ell' \tilde{Z}(\mathbf{p}(\ell')) \right\} - 1 \right\} $$
[S4, unofficial]

Here, $\ell'(s') = \int_0^{s'} ds'' b(\dots)$ is the dimensionless scattering variable representing the number of scattering lengths traversed [S4, unofficial]. The ratio $\kappa_c/\kappa_b$ and albedo $\omega_0$ relate extinction and scattering coefficients [S4, unofficial].

### Pseudocode
The following pseudocode computes the intensity $I$ by summing over path lengths and types, implementing the discrete path integral formulation [S1][S5, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def path_integral_formulation(sensor, scene, max_depth):
    """
    Computes intensity I using the Path Integral Formulation.
    sensor: Object with method importance(x0, x1) returning W_e.
    scene: Object with methods:
        - is_surface(x): bool
        - get_bsdf(x, wi, wo): float f_s
        - get_phase(x, wi, wo): float f_p
        - get_sigma_s(x): float sigma_s
        - get_extinction(x): float c
        - get_emission(x, wo): float L_e
        - get_normal(x): vec3
        - get_surface_domain(): domain
        - get_volume_domain(): domain
    max_depth: Integer maximum path length k.
    """
    total_intensity = 0.0
    
    # Sum over path lengths k = 1 to max_depth
    for k in range(1, max_depth + 1):
        # Sum over all path types c (binary vectors of length k+1)
        for c in binary_vectors(k + 1):
            
            # Define the specific path space P_k^c
            path_space = get_path_space(c, scene)
            
            # Integrate over this specific path space using Monte Carlo estimation [G]
            integral_value = monte_carlo_integrate(
                integrand=lambda x_bar: contribution_function(x_bar, sensor, scene),
                domain=path_space,
                measure=get_measure(c)
            )
            
            total_intensity += integral_value
            
    return total_intensity

def contribution_function(x_bar, sensor, scene):
    """
    Computes the integrand f(x_bar) for a path x_bar = [x_0, ..., x_k].
    x_0 is sensor, x_1 is first vertex, ..., x_k is last vertex.
    """
    k = len(x_bar) - 1
    
    # 1. Sensor Importance W_e(x_1 -> x_0)
    w_e = sensor.importance(x_bar[1], x_bar[0])
    
    # 2. Geometric term G(x_1 -> x_0) depends on target vertex x_0
    g_01 = geometric_term(x_bar[1], x_bar[0], x_bar[0])
    
    weight = w_e * g_01
    
    # 3. Product for i = 1 to k-1
    for i in range(1, k):
        x_prev = x_bar[i-1]
        x_curr = x_bar[i]
        x_next = x_bar[i+1]
        
        # Generalized scattering f_bar at x_curr
        f_bar = generalized_scattering(x_prev, x_curr, x_next, scene)
        
        # Geometric term G(x_{i+1} -> x_i) depends on target vertex x_i
        g_i = geometric_term(x_next, x_curr, x_curr)
        
        weight *= f_bar * g_i
        
    # 4. Emission L_e(x_k -> x_{k-1})
    l_e = scene.get_emission(x_bar[k], x_bar[k-1])
    
    weight *= l_e
    
    return weight

def geometric_term(x_from, x_to, x_target):
    """
    Calculates G(x_from, x_to) based on S1 Table 1.
    x_target determines whether the measure is surface or volume.
    """
    dist_sq = squared_distance(x_from, x_to)
    if dist_sq == 0:
        return 0.0
    
    if scene.is_surface(x_target):
        # Surface geometry: N(x) . w_xy N(y) . w_yz / dist^2
        n_from = scene.get_normal(x_from)
        n_to = scene.get_normal(x_to)
        w_from_to = normalize(x_to - x_from)
        w_to_from = normalize(x_from - x_to)
        
        cos_from = dot(n_from, w_from_to)
        cos_to = dot(n_to, w_to_from)
        
        if cos_from <= 0 or cos_to <= 0:
            return 0.0
            
        return (cos_from * cos_to) / dist_sq
    else:
        # Volume geometry: (integral_0^dist ds)^-2 = 1 / dist^2
        return 1.0 / dist_sq

def generalized_scattering(x_prev, x_curr, x_next, scene):
    """
    Returns f_bar(x_prev -> x_curr -> x_next).
    """
    if scene.is_surface(x_curr):
        return scene.get_bsdf(x_curr, x_prev, x_next)
    else:
        sigma_s = scene.get_sigma_s(x_curr)
        f_p = scene.get_phase(x_curr, x_prev, x_next)
        return sigma_s * f_p

def get_measure(c):
    """
    Returns the measure type for the path type c.
    In practice, sampling domains are selected based on c_i [G].
    """
    pass

def binary_vectors(n):
    """
    Generates all binary vectors of length n.
    """
    import itertools
    return itertools.product([0, 1], repeat=n)

def get_path_space(c, scene):
    """
    Returns the domain for each vertex based on c.
    c_i = 0 -> Surface M
    c_i = 1 -> Volume V
    """
    domains = []
    for bit in c:
        if bit == 0:
            domains.append(scene.get_surface_domain())
        else:
            domains.append(scene.get_volume_domain())
    return domains

def monte_carlo_integrate(integrand, domain, measure):
    """
    Standard Monte Carlo estimator for the path integral over domain [G].
    """
    samples = sample_from_domain(domain, measure)
    return sum(integrand(x) for x in samples) / len(samples)

def squared_distance(a, b):
    return dot(a - b, a - b)

def normalize(v):
    return v / sqrt(dot(v, v))

def dot(a, b):
    return a.x*b.x + a.y*b.y + a.z*b.z
```

### Edge Cases and Pitfalls
*   **Infinite-Dimensional Space**: The functional integral formulation involves an infinite-dimensional path space with a non-intuitive differential measure, making analytical evaluation complex [S2].
*   **Boundary Conditions**: The path integral enforces strict boundary conditions for position and direction using delta functions [S4, unofficial].
*   **Precision**: The change of variable to scattering length $\ell$ requires monotonicity ($d\ell'/ds' \ge 0$), which holds if $b(\mathbf{x}) \ge 0$ [S4, unofficial].
*   **Degenerate Input**: If the distance between vertices is zero, the geometric term $G$ becomes singular; a guard for `dist_sq == 0` is required [S1].

## Subtopics

### WKB Approximation
A method to approximate the path integral by assuming slowly varying density, using the scattering length variable $\ell$ to remove explicit spatial dependence from the integrand. Chosen when density varies smoothly and computational efficiency for global illumination is needed. WKB Approximation

### Fourier Phase Function Representation
A technique to express the phase function $P$ as a Fourier transform $\tilde{Z}(\mathbf{p})$, enabling the use of auxiliary momentum variables in the path integral [S4, unofficial]. Chosen for analytical derivations and small-angle approximations (e.g., deep ocean optics) [S4, unofficial]. [Fourier Phase Function](14598-fourier-phase-function.md)

## Operating characteristics

*   **Time Complexity**: Theoretically infinite due to the sum over all path lengths and types [S5, unofficial]. In practice, truncated at a maximum depth $K$ [S5, unofficial]. The number of path types for length $k$ is $2^{k+1}$, leading to exponential growth in the number of integrals if sampled separately [S5, unofficial].
*   **Memory Complexity**: Not given in the sources.
*   **Measured Performance**: Computing the total contribution of all scattering events beyond single scattering ($L_{2+}$) is no more difficult than computing the single scattering term ($L_1$), because the solid angle integration is not numerically intensive for limited light sources [S4, unofficial].
*   **Strengths**: Provides a rigorous mathematical framework for bidirectional integrators and handles arbitrary sequences of surface/volume interactions naturally [S3, book]. The change of variable to $\ell$ simplifies handling spatially varying density [S4, unofficial].
*   **Limitations**: The infinite-dimensional nature makes direct numerical integration difficult without approximation (e.g., WKB) or Monte Carlo sampling [S2]. The exponential number of path types $2^{k+1}$ can be challenging to sample uniformly [S5, unofficial].

## Background

The Path Integral Formulation for volume rendering was derived by Pauly et al. (2000) and further detailed in Chapter 3 of Wenzel Jakob’s Ph.D. thesis (2013) [S3, book]. It draws inspiration from quantum mechanical path integrals formulated by Feynman, where the propagator is expressed as a sum over all possible paths [S2][S4, unofficial]. The formulation is a prerequisite for constructing participating medium-aware bidirectional integrators [S3, book].

## Sources

[S1] Path tracing estimators for refractive radiative transfer, https://doi.org/10.1145/3414685.3417793, fetched 2026-10-29
[S2] Path Integration for Light Transport in Volumes, https://doi.org/10.2312/egwr/egwr03/052-063, fetched 2026-10-26
[S3] Light Transport II: Volume Rendering / The Equation of Transfer, https://www.pbr-book.org/3ed-2018/Light_Transport_II_Volume_Rendering/The_Equation_of_Transfer.html, fetched 2026-10-27 (book)
[S4] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
[S5] ボリュームレンダリング方程式(Volume Rendering Equation) 2, https://rayspace.xyz/notes/VLTE2/, fetched 2026-10-30 (unofficial)

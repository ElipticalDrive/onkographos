# Analytical Integration of Scattering Phase Function for Random Polygons

Also called: Calculating the scattering phase function, Projected area and diffuse/specular integration for random polygons

## Overview
This method computes the contribution of a random collection of small polygons (total area 1) to the radiative transfer equation by analytically integrating projected area, diffuse reflection, and specular terms over angular bins of surface normals [S1, book]. It neglects mutual occlusion, assuming the probability of random polygon overlap approaches zero in an infinitesimal slab [S1, book].

## How it works

### Inputs and Outputs
**Inputs:**
*   Viewing direction $\mathbf{V}$ (unit vector) [S1, book].
*   Light direction $\mathbf{L}$ (unit vector) [S1, book].
*   Surface normal distribution accumulated into angular bins $S_i = [\theta_i, \theta_{i+1}]$ on the unit sphere [S1, book].
*   Material coefficients: diffuse reflectivity $k_d$, specular exponent $c$, and optionally separate coefficients per wavelength band for reflection and transmission [S1, book].
*   Polygon type: one-sided (opaque solid) or two-sided (translucent leaf) [S1, book].

**Outputs:**
*   Integrated radiance contribution for each bin, normalized by the solid angle of the bin [S1, book].

### Data Structures
*   **Angular Bins:** A set of intervals $S_i$ covering the range of polar angles $\theta_N$ for surface normals [S1, book].
*   **Precomputed Table:** Values for the function $Q(t)$ used in specular integration [S1, book].

### Step-by-Step Method

1.  **Define Coordinate System and Normal/View Geometry:**
    Express the surface normal $\mathbf{N}$ and viewing direction $\mathbf{V}$ in spherical coordinates $(\theta_N, \phi_N)$ and $(\theta_V, \phi_V)$ respectively [S1, book]:
    $$ \mathbf{N} = (\sin \theta_N \cos \phi_N, \sin \theta_N \sin \phi_N, \cos \theta_N) $$
    $$ \mathbf{V} = (\sin \theta_V \cos \phi_V, \sin \theta_V \sin \phi_V, \cos \theta_V) $$
    The dot product is:
    $$ \mathbf{N} \cdot \mathbf{V} = \sin \theta_N \sin \theta_V (\cos \phi_N \cos \phi_V + \sin \phi_N \sin \phi_V) + \cos \theta_N \cos \theta_V $$

2.  **Determine Visible Range $R$:**
    Find the range of $\phi_N$ where $\mathbf{N} \cdot \mathbf{V} > 0$ [S1, book]. Solve $\mathbf{N} \cdot \mathbf{V} = 0$ for $\phi_N$ [S1, book]. Define $\Delta \phi = |\phi_N - \phi_V|$:
    $$ \Delta \phi = (\cos^{-1})(-\cot \theta_N \cot \theta_V) $$
    Where the function $(\cos^{-1})(x)$ is defined as:
    $$ (\cos^{-1})(x) = \begin{cases} \cos^{-1}(x) & \text{if } -1 < x < 1 \\ 0 & \text{if } x > 1 \\ \pi & \text{if } x < -1 \end{cases} $$
    The visible range is $R = [\phi_V - \Delta \phi, \phi_V + \Delta \phi]$ (modulo $2\pi$) [S1, book].

3.  **Compute Projected Area $\Delta A$:**
    *   **One-sided polygons:** Integrate $\mathbf{N} \cdot \mathbf{V}$ over $R$ [S1, book]. The total projected area $\Delta A_{one-sided}$ is:
        $$ \Delta A_{one-sided} = \frac{1}{\pi} \sin \theta_N \sin \theta_V \sin \Delta \phi + \frac{1}{\pi} \Delta \phi \cos \theta_N \cos \theta_V $$
    *   **Two-sided polygons:** Add the integral of $-\mathbf{N} \cdot \mathbf{V}$ over the complementary range $[0, 2\pi] - R$ [S1, book]. The total is:
        $$ \Delta A_{two-sided} = \frac{1}{\pi} \sin \theta_N \sin \theta_V \sin \Delta \phi + \frac{1}{\pi} (2\pi - \Delta \phi) \cos \theta_N \cos \theta_V $$

4.  **Compute Diffuse Reflection/Transmission:**
    *   **One-sided Opaque:** Integrate $(\mathbf{N} \cdot \mathbf{L})$ weighted by projected area $\mathbf{N} \cdot \mathbf{V}$ over the region $S$ where $\mathbf{N} \cdot \mathbf{L} > 0$ [S1, book]. Region $S = [\phi_L - \Delta \phi_L, \phi_L + \Delta \phi_L]$ where $\Delta \phi_L = (\cos^{-1})(-\cot \theta_N \cot \theta_L)$ [S1, book]. Divide by $\Delta A$ (the weight integral) [S1, book]. The product $(\mathbf{N} \cdot \mathbf{V})(\mathbf{N} \cdot \mathbf{L})$ is integrated over the intersection of $R$ and $S$ [S1, book].
    *   **Two-sided Translucent:** Divide the unit circle for $\phi_N$ into four ranges based on the overlap of $R$ (visible) and $S$ (lit): (1) front visible, front lit; (2) back visible, front lit; (3) front visible, back lit; (4) back visible, back lit [S1, book]. Integrate $|(\mathbf{N} \cdot \mathbf{V})(\mathbf{N} \cdot \mathbf{L})|$ over each range [S1, book]. Ranges (1) and (2) contribute to diffuse reflection; (3) and (4) contribute to diffuse transmission [S1, book].

5.  **Integrate Over Angular Bins:**
    For each bin $S_i = [\theta_i, \theta_{i+1}]$, integrate the computed $K$ (projected area) and diffuse terms using Simpson's rule with respect to $\theta_N$ [S1, book]. Divide the result by the solid angle of the band $S_i$ [S1, book].

6.  **Compute Specular Reflection:**
    *   **Blinn-Phong Term:** The term $(\mathbf{V} \cdot \mathbf{H})^c$ is constant on small circles centered at the half-vector $\mathbf{H} = (\mathbf{V}+\mathbf{L})/|\mathbf{V}+\mathbf{L}|$ [S1, book]. Flatten the unit sphere near $\mathbf{H}$ onto the tangent plane $T_H$ at $\mathbf{H}$ using map $p_H$, which maps great circle arclength distance to $r = \sqrt{x^2+y^2}$ [S1, book].
    *   Precompute and tabulate:
        $$ Q(t) = \int_0^t \frac{\cos^c(\phi) \sin(\phi)}{\phi} d\phi $$
    *   Find the integral over the band $S_i$ (approximated as between two parallel lines in the $(x,y)$ plane) using additions/subtractions of $Q(t)$ [S1, book].
    *   Multiply by $\mathbf{V} \cdot \mathbf{H}$ to account for foreshortening (assuming $\mathbf{N} \approx \mathbf{H}$ for significant highlights) [S1, book].
    *   Divide by the solid angle of the band $S_i$ [S1, book].
    *   **Phong Term:** For the Phong term $(\mathbf{V} \cdot \mathbf{R})^c$ where $\mathbf{R} = 2(\mathbf{N} \cdot \mathbf{L})\mathbf{N} - \mathbf{L}$, the method requires integrating over the map that takes $\mathbf{N}$ to $\mathbf{R}$ [S1, book].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def acos_clipped(x):
    if x > 1.0: return 0.0
    if x < -1.0: return math.pi
    return math.acos(x)

def delta_phi(theta_n, theta_v):
    cot_n = 1.0 / math.tan(theta_n) if math.sin(theta_n) != 0 else 0.0
    cot_v = 1.0 / math.tan(theta_v) if math.sin(theta_v) != 0 else 0.0
    return acos_clipped(-cot_n * cot_v)

def projected_area(theta_n, theta_v, two_sided):
    dp = delta_phi(theta_n, theta_v)
    term1 = (1.0 / math.pi) * math.sin(theta_n) * math.sin(theta_v) * math.sin(dp)
    if two_sided:
        term2 = (1.0 / math.pi) * (2.0 * math.pi - dp) * math.cos(theta_n) * math.cos(theta_v)
    else:
        term2 = (1.0 / math.pi) * dp * math.cos(theta_n) * math.cos(theta_v)
    return term1 + term2

def integrate_diffuse_polynomial(theta_n, theta_v, phi_v, theta_l, phi_l, phi_start, phi_end):
    # Expands (N.V)(N.L) into A*cos^2 + B*sin^2 + C*sin*cos + D*cos + E*sin + F
    # and integrates analytically over [phi_start, phi_end]
    cN, sN = math.cos(theta_n), math.sin(theta_n)
    cV, sV = math.cos(theta_v), math.sin(theta_v)
    cL, sL = math.cos(theta_l), math.sin(theta_l)
    
    # Coefficients for N.V = a1*cos + b1*sin + c1
    a1 = sN * sV * math.cos(phi_v)
    b1 = sN * sV * math.sin(phi_v)
    c1 = cN * cV
    
    # Coefficients for N.L = a2*cos + b2*sin + c2
    a2 = sN * sL * math.cos(phi_l)
    b2 = sN * sL * math.sin(phi_l)
    c2 = cN * cL
    
    # Product coefficients
    A = a1 * a2
    B = b1 * b2
    C = a1 * b2 + b1 * a2
    D = a1 * c2 + c1 * a2
    E = b1 * c2 + c1 * b2
    F = c1 * c2
    
    def trig_integrals(p0, p1):
        dp = p1 - p0
        sin2p0, cos2p0 = math.sin(2*p0), math.cos(2*p0)
        sin2p1, cos2p1 = math.sin(2*p1), math.cos(2*p1)
        sin_p0, cos_p0 = math.sin(p0), math.cos(p0)
        sin_p1, cos_p1 = math.sin(p1), math.cos(p1)
        
        I_cos2 = 0.5 * dp + 0.25 * (sin2p1 - sin2p0)
        I_sin2 = 0.5 * dp - 0.25 * (sin2p1 - sin2p0)
        I_sin_cos = 0.5 * (sin_p1**2 - sin_p0**2)
        I_cos = sin_p1 - sin_p0
        I_sin = -(cos_p1 - cos_p0)
        I_1 = dp
        return I_cos2, I_sin2, I_sin_cos, I_cos, I_sin, I_1

    I_cos2, I_sin2, I_sin_cos, I_cos, I_sin, I_1 = trig_integrals(phi_start, phi_end)
    return A * I_cos2 + B * I_sin2 + C * I_sin_cos + D * I_cos + E * I_sin + F * I_1

def diffuse_contribution(theta_n, theta_v, phi_v, theta_l, phi_l, two_sided):
    dp_v = delta_phi(theta_n, theta_v)
    dp_l = delta_phi(theta_n, theta_l)
    
    r_start, r_end = phi_v - dp_v, phi_v + dp_v
    s_start, s_end = phi_l - dp_l, phi_l + dp_l
    
    # Handle circular wrap-around by splitting intervals if necessary
    # For simplicity, assume standard intersection logic; implement modular split if needed
    inter_start = max(r_start, s_start)
    inter_end = min(r_end, s_end)
    
    if inter_start >= inter_end:
        return 0.0, 0.0
        
    num = integrate_diffuse_polynomial(theta_n, theta_v, phi_v, theta_l, phi_l, inter_start, inter_end)
    den = projected_area(theta_n, theta_v, two_sided)
    return num, den

def specular_contribution(theta_n, theta_v, theta_l, phi_v, phi_l, c, solid_angle):
    # Compute H
    hx = math.sin(theta_v)*math.cos(phi_v) + math.sin(theta_l)*math.cos(phi_l)
    hy = math.sin(theta_v)*math.sin(phi_v) + math.sin(theta_l)*math.sin(phi_l)
    hz = math.cos(theta_v) + math.cos(theta_l)
    h_len = math.sqrt(hx**2 + hy**2 + hz**2)
    if h_len == 0: return 0.0
    hx, hy, hz = hx/h_len, hy/h_len, hz/h_len
    
    # Great circle distance from H to N
    r = math.acos(max(-1.0, min(1.0, math.sin(theta_n)*(math.cos(phi_v)*hx + math.sin(phi_v)*hy) + math.cos(theta_n)*hz)))
    
    # Q(t) approximation using numerical integration if table not provided
    def Q(t, c):
        if t == 0: return 0.0
        return math.trapz([math.cos(c*phi)*math.sin(phi)/phi if phi > 1e-9 else 1.0 for phi in [t]], [t])
    
    # Integral over band using Q(t) difference
    band_integral = Q(r, c)
    
    # Foreshortening factor
    v_dot_h = math.sin(theta_v)*math.cos(phi_v)*hx + math.sin(theta_v)*math.sin(phi_v)*hy + math.cos(theta_v)*hz
    
    return band_integral * v_dot_h / solid_angle

def process_bin(theta_i, theta_i_plus_1, phi_v, theta_v, phi_l, theta_l, c, two_sided, solid_angle):
    theta_mid = (theta_i + theta_i_plus_1) / 2.0
    h = (theta_i_plus_1 - theta_i) / 2.0
    
    sum_k = 0.0
    sum_diffuse = 0.0
    sum_specular = 0.0
    
    for theta_n, w in zip([theta_i, theta_mid, theta_i_plus_1], [1, 4, 1]):
        k = projected_area(theta_n, theta_v, two_sided)
        sum_k += w * k
        
        num, den = diffuse_contribution(theta_n, theta_v, phi_v, theta_l, phi_l, two_sided)
        diffuse_val = num / den if den > 1e-9 else 0.0
        sum_diffuse += w * diffuse_val
        
        spec = specular_contribution(theta_n, theta_v, theta_l, phi_v, phi_l, c, solid_angle)
        sum_specular += w * spec
        
    return ((sum_k * h / 3.0) / solid_angle, 
            (sum_diffuse * h / 3.0) / solid_angle, 
            (sum_specular * h / 3.0) / solid_angle)
```

### Parameters
*   **Diffuse Coefficients:** Separate coefficients for diffuse reflection and transmission are allowed per wavelength band [S1, book].
*   **Optical Properties:** Front and back surfaces are assumed to have identical optical properties in the current implementation [S1, book].

### Edge Cases and Pitfalls
*   **Degenerate Angles:** When $\theta_N$ or $\theta_V$ is 0 or $\pi$, $\cot \theta$ is undefined [S1, book]. The $(\cos^{-1})$ function handles values outside $[-1, 1]$ by clamping to 0 or $\pi$, but care must be taken in computing $\cot$ [S1, book].
*   **Empty Intersections:** The intersection of ranges $R$ and $S$ may be empty, resulting in zero contribution for diffuse terms [S1, book].
*   **Precision:** The integration of the polynomial $(\mathbf{N} \cdot \mathbf{V})(\mathbf{N} \cdot \mathbf{L})$ requires careful handling of trigonometric identities to avoid precision loss [S1, book].

## Operating characteristics
*   **Time Complexity:** The method is $O(1)$ per bin per light/view pair if the precomputed $Q(t)$ table is used for specular terms, and $O(1)$ for diffuse terms if the polynomial integration is pre-derived [G]. The overall cost is proportional to the number of angular bins [S1, book].
*   **Memory Complexity:** Requires storage for the angular bin distribution and the precomputed $Q(t)$ table [S1, book].
*   **Strengths:** Provides exact analytical integration for geometric terms, avoiding noise from Monte Carlo methods [G]. Efficient for static scenes with known normal distributions [S1, book].
*   **Limitations:** Neglects mutual occlusion, which may be inaccurate for dense media [S1, book]. Assumes random polygon distribution [S1, book]. The specular integration relies on approximations (flattening to tangent plane) [S1, book].
*   **When to Use:** Suitable for global illumination in vegetation where normal distributions are known or can be accumulated, and real-time or efficient offline rendering is required [S1, book].
*   **When Not to Use:** For scenes with significant self-shadowing or non-random normal distributions [G].

## Background
This method originates from the work on plane parallel radiance transport for global illumination in vegetation [S1, book]. It was developed to efficiently compute light scattering in participating media, specifically modeling the interaction of light with leaf-like polygons [S1, book]. The approach leverages the analytical properties of spherical geometry to integrate the scattering phase function over angular bins, enabling the solution of the integro-differential radiative transfer equation for such media [S1, book].

## Sources

[S1] Plane parallel radiance transport for global illumination in vegetation, https://www.osti.gov/biblio/649229, fetched 2026-10-26 (book)

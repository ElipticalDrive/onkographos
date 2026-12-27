# Wavelet-space Volume Rendering with Newton-Cotes Quadrature

Also called: Wavelet-space Volume Rendering, B-spline Wavelet Volume Rendering with Newton-Cotes Quadrature

## Overview
A volume rendering technique where attenuation $\alpha$ and color source $q$ are decomposed into wavelet bases (B-splines), allowing for multiresolution analysis and exact gradient computation for shading, while using Newton-Cotes quadrature for numerical integration of the rendering equation [S1, unofficial]. It sets itself apart from sibling methods by performing the integration directly in the wavelet coefficient domain without explicit spatial reconstruction, utilizing specific error-bounded Newton-Cotes rules (Trapezoid and Simpson's) to approximate the volumetric integral [S1, unofficial].

## How it works
**Inputs:**
*   Sampled attenuation values $\alpha_{sampled}^3(x_p, y_q, z_r)$ and color values $q_{sampled}^{3,RGB}(x_p, y_q, z_r)$ on a grid $p, q, r \in \mathbf{Z}$ [S1, unofficial].
*   Ray defined by initial position $(ray_{initial,x}, ray_{initial,y}, ray_{initial,z})$ and direction $(ray_{direction,x}, ray_{direction,y}, ray_{direction,z})$ [S1, unofficial].
*   Wavelet decomposition parameters: coarsest level $M$, finest level $m_0$, and B-spline order $l$ (or $j$) [S1, unofficial].
*   Quadrature parameter $N$: number of sub-intervals per ray segment [S1, unofficial].

**Outputs:**
*   Final pixel intensity $I(t_0, t_{end})$ [S1, unofficial].
*   Surface normal $N(t)$ for shading [S1, unofficial].

**Data Structures:**
*   **Two-level linked list** for managing relevant basis functions [S1, unofficial].
    *   **Level 1:** List of levels $m$ and wavelet types [S1, unofficial].
    *   **Level 2:** Linked list of basis function elements for a specific level/type, sorted by $t_L$ (the ray parameter where the ray leaves the basis function's support) [S1, unofficial].
    *   **Element Fields:** Coefficient value, $t_L$ [S1, unofficial].
    *   **Management:** Elements are removed from the list when the current ray parameter $t > t_L$ [S1, unofficial].

**Steps:**

1.  **Projection into Scaling Functions:**
    Construct continuous functions $\alpha^3(x, y, z)$ and $q_{RGB}^3(x, y, z)$ by projecting sampled data onto 3D B-spline scaling functions $\phi_{m_0 p q r}^{3,[l]}$ [S1, unofficial]:
    $$ \alpha^3(x, y, z) := \sum_{p,q,r \in \mathbf{Z}} \alpha_{sampled}^3(x_p, y_q, z_r) \phi_{m_0 p q r}^{3,[l]}(x, y, z) $$
    $$ q_{RGB}^3(x, y, z) := \sum_{p,q,r \in \mathbf{Z}} q_{sampled}^{3,RGB}(x_p, y_q, z_r) \phi_{m_0 p q r}^{3,[l]}(x, y, z) $$
    [S1, unofficial]

2.  **Wavelet Decomposition:**
    Decompose the scaling function representations into wavelet coefficients $d$ for detail levels $m > m_0$ and scaling coefficients $c$ for the coarsest level $M$ [S1, unofficial]:
    $$ \alpha^3(x, y, z) = \sum_{m=m_0+1}^M \sum_{type=1}^7 \sum_{p,q,r \in \mathbf{Z}} d_{mpqr}^\alpha \psi_{mpqr}^{3,type,[l]}(x, y, z) + \sum_{p,q,r \in \mathbf{Z}} c_{Mpqr}^\alpha \phi_{Mpqr}^{3,[l]}(x, y, z) $$
    $$ q_{RGB}^3(x, y, z) = \sum_{m=m_0+1}^M \sum_{\text{type}=1}^7 \sum_{p,q,r \in \mathbf{Z}} d_{mpqr}^{q_{RGB}} \psi_{mpqr}^{3,\text{type},[i]}(x, y, z) + \sum_{p,q,r \in \mathbf{Z}} c_{Mpqr}^{q_{RGB}} \phi_{Mpqr}^{3,[i]}(x, y, z) $$
    [S1, unofficial]

3.  **Ray Tracing Setup:**
    For each ray segment $[t_{i-1}, t_i]$, define $N+1$ evenly spaced parameters $t_i^j$ where $t_i^j := t_{i-1} + j \cdot \Delta t$ and $\Delta t := \frac{t_i - t_{i-1}}{N}$ [S1, unofficial].

4.  **Identify Relevant Basis Functions:**
    For the current ray position $(x(t), y(t), z(t))$, identify all basis functions $f_{mpqr}$ (where $f \in \{\phi, \psi\}$) such that the position lies within their support [S1, unofficial].
    The support for a 1D basis function with dilation $m$ and translation $p$ is:
    $$ \text{supp}(f_{mp}) = \left[ (l_f + p)2^m, (r_f + p)2^m \right] $$
    where $[l_f, r_f]$ is the support of the prototype function $f_{m000}$ [S1, unofficial].
    The translation indices $p, q, r$ must satisfy:
    $$ \lfloor x/2^m - r_f \rfloor \leq p \leq \lfloor x/2^m - l_f \rfloor $$
    $$ \lfloor y/2^m - r_f \rfloor \leq q \leq \lfloor y/2^m - l_f \rfloor $$
    $$ \lfloor z/2^m - r_f \rfloor \leq r \leq \lfloor z/2^m - l_f \rfloor $$
    [S1, unofficial]

5.  **Compute Leaving Parameters ($t_L$):**
    For each identified basis function, compute the intersection parameter $t_{leaving,i}$ for each axis $i \in \{x, y, z\}$ where the ray leaves the prototype support region [S1, unofficial]:
    $$ t_{leaving,i} = \begin{cases} \frac{b_i - ray_{initial,i}}{ray_{direction,i}} & \text{if } ray_{direction,i} > 0 \\ \infty & \text{if } ray_{direction,i} = 0 \\ \frac{a_i - ray_{initial,i}}{ray_{direction,i}} & \text{if } ray_{direction,i} < 0 \end{cases} $$
    $$ dt_i := \begin{cases} \frac{b_i - a_i}{ray_{direction,i}} & \text{if } ray_{direction,i} \neq 0 \\ 0 & \text{if } ray_{direction,i} = 0 \end{cases} $$
    where $[a_i, b_i]$ is the support of the prototype function along axis $i$ [S1, unofficial].
    The intersection parameters for the specific basis function indexed by $p, q, r$ are:
    $$ t_x := t_{leaving,x} + p \cdot dt_x $$
    $$ t_y := t_{leaving,y} + q \cdot dt_y $$
    $$ t_z := t_{leaving,z} + r \cdot dt_z $$
    The leaving parameter $t_L$ is the minimum of these:
    $$ t_L = \min(t_x, t_y, t_z) $$
    [S1, unofficial]
    Insert the basis function into the two-level linked list sorted by $t_L$ [S1, unofficial].

6.  **Iterative Integration (Newton-Cotes Quadrature):**
    The rendering integral is solved iteratively [S1, unofficial]. The intensity at step $i$ is:
    $$ I(t_0, t_i) = I(t_0, t_{i-1}) + e^{-A(t_0, t_{i-1})} \int_{t_{i-1}}^{t_i} q(t) \alpha(t) e^{-A(t_{i-1}, t)} dt $$
    where accumulated attenuation $A(t_k, t_l) := \int_{t_k}^{t_l} \alpha(s) ds$ [S1, unofficial].
    
    **Accumulated Attenuation $A$:**
    Compute $A(t_{i-1}, t_i^j)$ using the chosen quadrature rule on the wavelet-expanded $\alpha$ function [S1, unofficial].
    
    **Intensity $I$:**
    Compute the integral term using the chosen quadrature rule on the product $q \alpha e^{-A}$ [S1, unofficial].

    **Trapezoid Rule:**
    Approximation for intensity:
    $$ I(t_0, t_i) \approx I(t_0, t_{i-1}) + e^{-A(t_0, t_{i-1})} \left[ q(t_i^0) \alpha(t_i^0) + 2 \sum_{j=1}^{N-1} q(t_i^j) \alpha(t_i^j) e^{-A(t_{i-1}, t_i^j)} + q(t_i^N) \alpha(t_i^N) e^{-A(t_{i-1}, t_i^N)} \right] \cdot \frac{\Delta t}{2} $$
    Remainder bound $R_I$:
    $$ R_I = \frac{(\Delta t)^2}{12} e^{-A(t_0, t_{i-1})} (q(\xi) \alpha(\xi) e^{-A(t_{i-1}, \xi)})^{(2)} \quad \xi \in (t_{i-1}, t_i) $$
    Approximation for attenuation:
    $$ A(t_{i-1}, t_i^j) \approx \left[ \alpha(t_{i-1}) + 2 \sum_{k=1}^{j-1} \alpha(t_i^k) + \alpha(t_i^j) \right] \cdot \frac{\Delta t}{2} $$
    Remainder bound $R_A$:
    $$ R_A = (\Delta t)^2 \frac{t_i^j - t_{i-1}}{12} \alpha^{(2)}(\xi) \quad \xi \in (t_{i-1}, t_i^j) $$
    [S1, unofficial]

    **Simpson's Rule:**
    Requires $N$ to be even. Define $P(t) := q(t) \alpha(t) e^{-A(t_{i-1}, t)}$ [S1, unofficial].
    Approximation for intensity:
    $$ I(t_0, t_i) \approx I(t_0, t_{i-1}) + \frac{\Delta t}{3} e^{-A(t_0, t_{i-1})} \left[ P(t_{i-1}) + 4 \sum_{k=1}^{N/2} P(t_i^{2k-1}) + 2 \sum_{k=1}^{N/2} P(t_i^{2k}) + P(t_i) \right] $$
    Remainder bound $R_I$:
    $$ R_I = e^{-A(t_0, t_{i-1})} (\Delta t)^4 \frac{t_i - t_{i-1}}{180} (q(\xi) \alpha(\xi) e^{-A(t_{i-1}, \xi)})^{(4)} \quad \xi \in (t_{i-1}, t_i) $$
    Approximation for attenuation:
    $$ A(t_{i-1}, t_j^i) \approx \left[ \alpha(t_{i-1}) + 4 \sum_{k=1}^{j/2} \alpha(t_{2k-1}^i) + 2 \sum_{k=1}^{j/2-1} \alpha(t_{2k}^i) + \alpha(t_j^i) \right] \cdot \frac{\Delta t}{3} $$
    Remainder bound $R_A$:
    $$ R_A = (\Delta t)^4 \frac{t_i^j - t_{i-1}}{180} \alpha^{(4)}(\xi) \quad \xi \in (t_{i-1}, t_i^j) $$
    [S1, unofficial]

    **Derivative Calculation:**
    The $n$-th derivative of a product of three functions $f, g, h$ is computed using the Leibniz rule:
    $$ \frac{d^n}{dx} f g h = \sum_{k=0}^n \sum_{i=0}^k \binom{n}{k} \binom{k}{i} f^{(i)} g^{(k-i)} h^{(n-k)} $$
    [S1, unofficial]

7.  **Gradient and Shading:**
    Compute the surface normal $N(t)$ by normalizing the gradient of the opacity function $\alpha$, computed analytically from the wavelet coefficients [S1, unofficial]:
    $$ N(t) := \frac{\nabla \alpha(t)}{|\nabla \alpha(t)|} $$
    The partial derivatives are computed by differentiating the wavelet expansion (Eq. 36/37) analytically [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def eval_basis(level, type_idx, p, q, r, x, y, z):
    """Evaluates a single B-spline wavelet basis function at (x,y,z). [G]"""
    # Standard B-spline basis evaluation logic [G]
    return 0.0  # Placeholder for standard B-spline math [G]

def compute_leaving_params(ray_pos, ray_dir, a, b):
    """Computes t_leaving and dt for one axis based on prototype support [a, b]."""
    if ray_dir > 0:
        return (b - ray_pos) / ray_dir, (b - a) / ray_dir
    elif ray_dir < 0:
        return (a - ray_pos) / ray_dir, (b - a) / ray_dir
    else:
        return float('inf'), 0.0

def render_ray(ray_origin, ray_direction, ray_length, alpha_coeffs, q_coeffs, prototype_support, N, quadrature_type):
    """Renders a single ray using Wavelet-space Volume Rendering with Newton-Cotes Quadrature."""
    I_total = 0.0
    A_total = 0.0
    
    # Divide ray into segments (e.g., fixed length or cell crossings)
    # For this implementation, we assume segments are processed iteratively.
    # Here we treat the whole ray as one segment for simplicity, 
    # but the logic applies per segment [t_{i-1}, t_i].
    t_start = 0.0
    t_end = ray_length
    delta_t = (t_end - t_start) / N
    t_points = [t_start + j * delta_t for j in range(N + 1)]
    
    # Precompute leaving parameters for the prototype support
    t_leaving_proto = []
    dt_proto = []
    for i in range(3):
        a, b = prototype_support[i]
        tl, dt = compute_leaving_params(ray_origin[i], ray_direction[i], a, b)
        t_leaving_proto.append(tl)
        dt_proto.append(dt)
        
    # Identify relevant basis functions and build sorted list by t_L
    basis_list = []
    for level, type_idx, p, q, r, alpha_val in alpha_coeffs:
        # Find corresponding q coefficient
        q_val = 0.0
        for l, t, p2, q2, r2, q_c in q_coeffs:
            if l == level and t == type_idx and p2 == p and q2 == q and r2 == r:
                q_val = q_c
                break
                
        # Compute t_L for this basis function
        t_x = t_leaving_proto[0] + p * dt_proto[0]
        t_y = t_leaving_proto[1] + q * dt_proto[1]
        t_z = t_leaving_proto[2] + r * dt_proto[2]
        t_L = min(t_x, t_y, t_z)
        
        basis_list.append({'t_L': t_L, 'level': level, 'type': type_idx, 'p': p, 'q': q, 'r': r, 'alpha': alpha_val, 'q': q_val})
    
    # Sort by t_L
    basis_list.sort(key=lambda b: b['t_L'])
    
    # Integration loop over segments
    # Note: The method processes the ray segment [t_{i-1}, t_i] iteratively.
    # We iterate over the quadrature points within the segment.
    for i in range(1, N + 1):
        t_prev = t_start + (i - 1) * delta_t
        t_curr = t_start + i * delta_t
        
        # Remove basis functions where t_L < t_prev
        basis_list = [b for b in basis_list if b['t_L'] >= t_prev]
        
        # Compute accumulated attenuation A(t_{i-1}, t_curr) and Intensity I(t_0, t_curr)
        # Using Newton-Cotes quadrature on the sub-points t_prev to t_curr
        
        seg_points = [t_prev + j * delta_t for j in range(N + 1)]
        
        if quadrature_type == 'trapezoid':
            # Trapezoid Rule for A
            sum_alpha = 0.0
            for j in range(N + 1):
                t_pt = seg_points[j]
                pos = (ray_origin[0] + ray_direction[0] * t_pt,
                       ray_origin[1] + ray_direction[1] * t_pt,
                       ray_origin[2] + ray_direction[2] * t_pt)
                alpha_val = sum(b['alpha'] * eval_basis(b['level'], b['type'], b['p'], b['q'], b['r'], *pos) for b in basis_list)
                if j == 0 or j == N:
                    sum_alpha += alpha_val
                else:
                    sum_alpha += 2 * alpha_val
            A_segment = sum_alpha * delta_t / 2.0
            
            # Trapezoid Rule for I
            sum_integrand = 0.0
            A_partial = 0.0
            for j in range(N + 1):
                t_pt = seg_points[j]
                pos = (ray_origin[0] + ray_direction[0] * t_pt,
                       ray_origin[1] + ray_direction[1] * t_pt,
                       ray_origin[2] + ray_direction[2] * t_pt)
                alpha_val = sum(b['alpha'] * eval_basis(b['level'], b['type'], b['p'], b['q'], b['r'], *pos) for b in basis_list)
                q_val = sum(b['q'] * eval_basis(b['level'], b['type'], b['p'], b['q'], b['r'], *pos) for b in basis_list)
                
                # Update partial attenuation for this point
                if j == 0:
                    A_partial = 0.0
                else:
                    prev_alpha = sum(b['alpha'] * eval_basis(b['level'], b['type'], b['p'], b['q'], b['r'], 
                        ray_origin[0] + ray_direction[0] * seg_points[j-1],
                        ray_origin[1] + ray_direction[1] * seg_points[j-1],
                        ray_origin[2] + ray_direction[2] * seg_points[j-1]) for b in basis_list)
                    A_partial += (prev_alpha + alpha_val) * delta_t / 2.0
                
                integrand = q_val * alpha_val * math.exp(-A_partial)
                if j == 0 or j == N:
                    sum_integrand += integrand
                else:
                    sum_integrand += 2 * integrand
            
            I_increment = math.exp(-A_total) * sum_integrand * delta_t / 2.0
            I_total += I_increment
            A_total += A_segment
            
        elif quadrature_type == 'simpson':
            if N % 2 != 0:
                raise ValueError("N must be even for Simpson's Rule")
            
            # Simpson's Rule for A
            sum_alpha = 0.0
            for j in range(N + 1):
                t_pt = seg_points[j]
                pos = (ray_origin[0] + ray_direction[0] * t_pt,
                       ray_origin[1] + ray_direction[1] * t_pt,
                       ray_origin[2] + ray_direction[2] * t_pt)
                alpha_val = sum(b['alpha'] * eval_basis(b['level'], b['type'], b['p'], b['q'], b['r'], *pos) for b in basis_list)
                if j == 0 or j == N:
                    sum_alpha += alpha_val
                elif j % 2 == 1:
                    sum_alpha += 4 * alpha_val
                else:
                    sum_alpha += 2 * alpha_val
            A_segment = sum_alpha * delta_t / 3.0
            
            # Simpson's Rule for I
            sum_integrand = 0.0
            A_partial = 0.0
            for j in range(N + 1):
                t_pt = seg_points[j]
                pos = (ray_origin[0] + ray_direction[0] * t_pt,
                       ray_origin[1] + ray_direction[1] * t_pt,
                       ray_origin[2] + ray_direction[2] * t_pt)
                alpha_val = sum(b['alpha'] * eval_basis(b['level'], b['type'], b['p'], b['q'], b['r'], *pos) for b in basis_list)
                q_val = sum(b['q'] * eval_basis(b['level'], b['type'], b['p'], b['q'], b['r'], *pos) for b in basis_list)
                
                if j == 0:
                    A_partial = 0.0
                else:
                    prev_alpha = sum(b['alpha'] * eval_basis(b['level'], b['type'], b['p'], b['q'], b['r'], 
                        ray_origin[0] + ray_direction[0] * seg_points[j-1],
                        ray_origin[1] + ray_direction[1] * seg_points[j-1],
                        ray_origin[2] + ray_direction[2] * seg_points[j-1]) for b in basis_list)
                    # Simpson's incremental A accumulation
                    if j == 1:
                        A_partial += (prev_alpha + 4 * alpha_val) * delta_t / 3.0
                    else:
                        A_partial += (prev_alpha + 4 * alpha_val) * delta_t / 3.0
                
                P_t = q_val * alpha_val * math.exp(-A_partial)
                if j == 0 or j == N:
                    sum_integrand += P_t
                elif j % 2 == 1:
                    sum_integrand += 4 * P_t
                else:
                    sum_integrand += 2 * P_t
            
            I_increment = math.exp(-A_total) * sum_integrand * delta_t / 3.0
            I_total += I_increment
            A_total += A_segment
            
    return I_total
```

## Operating characteristics
*   **Time Complexity:** Depends on the number of relevant wavelet basis functions per ray and the number of quadrature points $N$ [S1, unofficial]. The use of linked lists sorted by $t_L$ allows for efficient removal of inactive bases [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of wavelet coefficients [S1, unofficial]. The two-level linked list structure optimizes memory access for active bases [S1, unofficial].
*   **Precision:** Trapezoid Rule has an error bound proportional to $(\Delta t)^2$ and requires the second derivative of the integrand [S1, unofficial]. Simpson's Rule has an error bound proportional to $(\Delta t)^4$ and requires the fourth derivative, offering higher precision for smooth functions [S1, unofficial].
*   **Strengths:** Exact gradient computation for shading; no explicit reconstruction step required before integration; multiresolution analysis allows LOD [S1, unofficial].
*   **Limitations:** Requires computation of derivatives for error bounds; complex data structure management for basis functions [S1, unofficial].

## Background
Originated in the work on ray-tracing of multiresolution B-spline volumes [S1, unofficial]. The method leverages the properties of B-splines and wavelet transforms to enable efficient volume rendering of large datasets [S1, unofficial].

## Sources
[S1] Ray–tracing of multiresolution B–Spline volumes, https://doi.org/10.3929/ethz-a-006651431, fetched 2026-10-26 (unofficial)

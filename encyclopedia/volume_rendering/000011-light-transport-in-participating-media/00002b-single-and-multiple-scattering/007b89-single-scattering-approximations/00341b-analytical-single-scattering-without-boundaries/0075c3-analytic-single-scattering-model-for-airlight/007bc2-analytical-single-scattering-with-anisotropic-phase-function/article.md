# Analytical Single Scattering with Anisotropic Phase Function

Also called: Taylor Series Anisotropic Airlight

## Overview
This method provides a closed-form analytical solution for the single-scattering airlight integral in participating media with anisotropic phase functions [S1]. It extends the isotropic analytic model by expanding the phase function into a Taylor series polynomial, allowing the integral to be solved using the exponential integral function $Ei(z)$ [S1]. Unlike methods that expand the entire integrand or rely on precomputed tables, this approach offers a generic representation that avoids ghosting artifacts, negative estimates, and white spots associated with tabulated or truncated series expansions of the full integrand [S1].

## How it works
**Inputs:**
*   $I$: Light source intensity [S1].
*   $\kappa_s$: Scattering coefficient [S1].
*   $x_a, x_b$: Start and end points of the ray segment [S1].
*   $x_h$: Height of the light source (or reference height) [S1].
*   $\vec{\omega}$: View direction [S1].
*   $N$: Number of terms in the Taylor expansion of the phase function (Typical values: 3 or 6) [S1].
*   $c_n$: Taylor series coefficients of the phase function $\Phi_c$ [S1].
*   $H$: A parameter derived from the geometry and extinction coefficient [S1].
*   $v_a, v_b$: Integration limits in the transformed variable space [S1].

**Outputs:**
*   $L_m$: Scattered radiance at the viewer [S1].

**Data Structures:**
*   Coefficients $c_n$ for the phase function expansion [S1].
*   Constants: Euler-Mascheroni constant $\gamma \approx 0.577215664901532860606512$ [S1].

**Step 1: Phase Function Expansion**
Expand the anisotropic phase function $\Phi_c$ into a Taylor series polynomial in terms of the variable $v$:
$$ \Phi_c\left(\frac{1 - v^2}{1 + v^2}\right) = \sum_{n=0}^{N-1} c_n v^n $$
This transforms the radiance integral into a sum of integrals [S1]:
$$ L_m(x_a, x_b, \vec{\omega}) = I \frac{\kappa_s}{h} e^{\kappa_s(x_a-x_b)} 2 \sum_{n=0}^{N-1} c_n \int_{v_a}^{v_b} \frac{e^{-Hv}}{1 + v^2} v^n dv $$

**Step 2: Evaluate the Definite Integral**
The core integral $\int \frac{e^{av}}{1+v^2} v^n dv$ is solved analytically [S1]. The definite integral from $v_a$ to $v_b$ is computed as [S1]:
$$ \int_{v_a}^{v_b} \frac{e^{av}}{1+v^2} v^n dv = \left[ e^{av} \sum_{j=0}^{n-2} v^j c(a, j, n) \right]_{v_a}^{v_b} + (-1)^{\lfloor \frac{n \bmod 4}{2} \rfloor} I_{(n \bmod 2)}(a, v_a, v_b) $$
where $a = -H$ [S1]. The coefficient $c(a, j, n)$ is defined as [S1]:
$$ c(a, j, n) = \sum_{i=(n-2-j) \bmod 2}^{n-2-j} (-1)^{\frac{n-i-j}{2}} \frac{(i+j)!}{j!} \left( -\frac{1}{a} \right)^{i+1} $$
The summation index $i$ steps by 2, starting from $(n-2-j) \bmod 2$ [S1]. If the upper limit is less than the lower limit, the sum evaluates to zero [S1].

**Step 3: Compute $I_0$ and $I_1$**
Define the complex argument $z_v = av + ia$ [S1]. Convert to polar form $z_v = \rho_v e^{i\varphi_v}$:
$$ \rho_v = \sqrt{a^2(v^2+1)} $$
$$ \varphi_v = \text{atan2}(a, av) $$
The definite integrals $I_0$ and $I_1$ are computed simultaneously using the series expansions of the exponential integral [S1]:
$$ I_0(a, v_a, v_b) = \sin(a) \ln \left( \frac{\rho_{v_b}}{\rho_{v_a}} \right) - \cos(a)(\varphi_{v_b} - \varphi_{v_a}) + \sum_{k=1}^{\infty} \frac{1}{k k!} (\rho_{v_b}^k \sin(a - k\varphi_{v_b}) - \rho_{v_a}^k \sin(a - k\varphi_{v_a})) $$
$$ I_1(a, v_a, v_b) = \cos(a) \ln \left( \frac{\rho_{v_b}}{\rho_{v_a}} \right) + \sin(a)(\varphi_{v_b} - \varphi_{v_a}) + \sum_{k=1}^{\infty} \frac{1}{k k!} (\rho_{v_b}^k \cos(a - k\varphi_{v_b}) - \rho_{v_a}^k \cos(a - k\varphi_{v_a})) $$

**Step 4: Final Radiance Calculation**
Substitute the results back into the sum [S1]:
$$ L_m = I \frac{\kappa_s}{h} e^{\kappa_s(x_a-x_b)} 2 \sum_{n=0}^{N-1} c_n \left( \sum_{j=0}^{n-2} \left( e^{-Hv_b} v_b^j - e^{-Hv_a} v_a^j \right) c(-H, j, n) + (-1)^{\lfloor \frac{n \bmod 4}{2} \rfloor} I_{(n \bmod 2)}(-H, v_a, v_b) \right) $$

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

GAMMA = 0.577215664901532860606512

def compute_coefficient(a, j, n):
    """Computes c(a, j, n) for the polynomial part of the integral."""
    end_val = n - 2 - j
    if end_val < 0:
        return 0.0
    start_parity = end_val % 2
    total = 0.0
    for i in range(start_parity, end_val + 1, 2):
        term = ((-1) ** ((n - i - j) // 2)) * (math.factorial(i + j) / math.factorial(j)) * ((-1.0 / a) ** (i + 1))
        total += term
    return total

def compute_i0_i1(a, va, vb, precision=1e-7, max_iterations=100):
    """Computes I0(a, va, vb) and I1(a, va, vb) simultaneously."""
    sin_a = math.sin(a)
    cos_a = math.cos(a)
    
    rho_va = math.sqrt(a * a * (va * va + 1))
    rho_vb = math.sqrt(a * a * (vb * vb + 1))
    
    phi_va = math.atan2(a, a * va)
    phi_vb = math.atan2(a, a * vb)
    
    log_v = math.log(rho_vb / rho_va)
    phi_v = phi_vb - phi_va
    
    I0 = sin_a * log_v - cos_a * phi_v
    I1 = cos_a * log_v + sin_a * phi_v
    
    rho_va_k = 1.0
    rho_vb_k = 1.0
    
    for k in range(1, max_iterations + 1):
        denom = 1.0 / (k * math.factorial(k))
        rho_va_k *= rho_va
        rho_vb_k *= rho_vb
        
        phi_kva = a - k * phi_va
        phi_kvb = a - k * phi_vb
        
        I0 += (rho_vb_k * math.sin(phi_kvb) - rho_va_k * math.sin(phi_kva)) * denom
        I1 += (rho_vb_k * math.cos(phi_kvb) - rho_va_k * math.cos(phi_kva)) * denom
        
        indicator = (rho_vb_k + rho_va_k) * denom
        if indicator < precision:
            break
            
    return I0, I1

def compute_anisotropic_single_scattering(I, kappa_s, h, x_a, x_b, H, v_a, v_b, c_n, N):
    """Computes L_m using the analytical solution."""
    prefactor = I * (kappa_s / h) * math.exp(kappa_s * (x_a - x_b)) * 2
    
    I0_val, I1_val = compute_i0_i1(-H, v_a, v_b)
    
    total_radiance = 0.0
    for n in range(N):
        cn = c_n[n]
        
        poly_sum = 0.0
        if n >= 2:
            for j in range(n - 1):
                coeff = compute_coefficient(-H, j, n)
                term_b = math.exp(-H * v_b) * (v_b ** j)
                term_a = math.exp(-H * v_a) * (v_a ** j)
                poly_sum += (term_b - term_a) * coeff
                
        idx = n % 2
        sign = (-1) ** (math.floor((n % 4) / 2))
        
        I_term = I0_val if idx == 0 else I1_val
        n_term = poly_sum + sign * I_term
        total_radiance += cn * n_term
        
    return prefactor * total_radiance
```

**Edge Cases and Pitfalls:**
*   **Convergence:** The sine and cosine terms in the series increments for $I_0$ and $I_1$ may reach local minima, providing an erroneous indication of convergence [S1]. The convergence test must use the `indicator` variable, which is a conservative estimate of the potential amplitude of the increments when the two terms have opposite signs [S1].
*   **Performance Optimization:** The terms $I_0$ and $I_1$ are independent of the iteration variable $n$ and should be computed once before entering the loop over $n$ [S1].

## Operating characteristics
*   **Time Complexity:** The method involves a loop over $N$ terms (typically 3 or 6) and an inner loop for the series convergence of $I_0/I_1$ [S1]. The number of iterations for the series to reach 0.1% accuracy averages between 6 and 16 depending on the scene [S1].
*   **Memory Complexity:** Low. Requires storage for Taylor coefficients and a few scalar variables [S1].
*   **Measured Performance:**
    *   1024x512 resolution: 189 seconds, average error $1.9 \times 10^{-4}$ [S1].
    *   512x512 resolution (Scene 4): 35 seconds, average error $5.5 \times 10^{-4}$ [S1].
    *   512x512 resolution (Scene 5, Rayleigh phase): 98 seconds (3 coefficients, error $3.5 \times 10^{-3}$) and 100 seconds (6 coefficients, error $3.2 \times 10^{-4}$) [S1].
*   **Strengths:**
    *   Avoids ghosting artifacts and negative estimates found in Lecocq's method [S1].
    *   Avoids white spots and inaccuracies from table lookups found in Sun's method [S1].
    *   Generic representation for any anisotropic phase function via Taylor expansion, unlike Sun's method which requires precomputed tables for each parameter set [S1].
*   **Limitations:**
    *   Slower than Lecocq's method in some benchmarks (e.g., 189s vs 172s in Fig 3) [S1].
    *   Requires implementation of the exponential integral series, which is not standard in many libraries [S1].

## Background
*   **Origin:** This method was proposed as the first closed-form solution expressed in terms of well-known functions for the air-light integral under the assumptions of single scattering in anisotropic media [S1].
*   **Development:** It extends previous isotropic analytic solutions by using a Taylor series expansion of the phase function, avoiding the need to expand the entire integrand as done in Lecocq's approach [S1].
*   **Usage:** Implemented in a software ray-tracer running on an Intel Xeon 3.00GHz processor [S1].

## Sources
[S1] An Analytical Solution to Single Scattering in Participating Media, https://www.sci.utah.edu/~vpegorar/research/2009_EG.pdf, fetched 2026-11-02

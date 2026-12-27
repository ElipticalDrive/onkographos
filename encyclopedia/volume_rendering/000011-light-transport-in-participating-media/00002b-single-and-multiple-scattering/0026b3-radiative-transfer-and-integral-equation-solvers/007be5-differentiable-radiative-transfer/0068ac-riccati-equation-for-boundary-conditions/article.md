# Riccati Equation for Boundary Conditions


## Overview
A method to solve the two-point boundary value problem for radiance transport in vegetation by converting it into an initial value problem using a BRDF matrix $F(z)$ [S1, book]. It sets itself apart from iterative shooting or relaxation methods by deriving a non-linear ordinary differential equation (Riccati equation) for the reflection matrix, allowing incremental integration [S1, book].

## How it works
**Inputs and Outputs:**
- **Input:** Ground BRDF matrix $F(0)$, scattering matrices $P_{du}$ and $P_{dd}$, domain height $h$, and downward radiance at the top $I_d(h)$ [S1, book].
- **Output:** Upward radiance vector $I_u(z)$ and downward radiance vector $I_d(z)$ for all $z \in [0, h]$ [S1, book].

**Data Structures:**
- **Radiance Vectors:** $I_u(z)$ and $I_d(z)$ are row vectors of size $N$, where $N = (m-1)n + 1$ is the number of direction bins in a hemisphere [S1, book].
- **BRDF Matrix:** $F(z)$ is an $N \times N$ matrix representing the bidirectional reflectance distribution function for the vertical layer $[0, z]$, including multiple scattering [S1, book].
- **Scattering Matrices:** $P_{du}$ and $P_{dd}$ are $N \times N$ matrices governing angular redistribution between upward and downward directions [S1, book].

**Steps:**
1. **Initialize:** Set the initial condition for the Riccati equation at the ground level: $F(0) = F_{ground}$, where $F_{ground}$ is the known BRDF matrix of the ground [S1, book].
2. **Integrate Riccati Equation:** Solve the differential equation for $F(z)$ incrementally upwards from $z=0$ to $z=h$:
   $$ \frac{dF(z)}{dz} = P_{du} + F(z)P_{dd} + P_{dd}F(z) + F(z)P_{dd}F(z) $$
   This is a non-linear matrix Riccati equation [S1, book].
3. **Compute Boundary Condition:** Once $F(h)$ is known, compute the upward radiance at the top of the canopy:
   $$ I_u(h) = I_d(h) F(h) $$
   Here, $I_d(h)$ is the downward radiance at the top [S1, book].
4. **Integrate Radiance Transport:** Use $I_u(h)$ as the initial condition and integrate the radiance transport equations incrementally downwards from $z=h$ to $z=0$ to find $I_u(z)$ and $I_d(z)$ throughout the domain [S1, book].

**Parameters:**
- **Symmetry Assumption:** Scattering terms depend directionally only on $\theta, \theta'$, and $|\phi - \phi'|$ [S1, book].
- **Simplification:** $P_{uu} = P_{dd}$ and $P_{ud} = P_{du}$ is assumed if leaves are two-sided translucent and stems/branches are cylindrical [S1, book].

**Edge Cases and Pitfalls:**
- **Precision:** Matrix multiplications are $O(N^3)$, which becomes slow for fine angular subdivisions [S1, book].
- **Boundary Conditions:** The method requires a known ground BRDF $F(0)$ to initialize the upward integration [S1, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solve_radiance_transport(h, F_ground, P_du, P_dd, I_d_h):
    """
    Solves radiance transport using Riccati equation for boundary conditions.
    
    Args:
        h: Height of the domain.
        F_ground: N x N matrix, BRDF of the ground at z=0.
        P_du, P_dd: N x N scattering matrices.
        I_d_h: Row vector, downward radiance at z=h.
        
    Returns:
        I_u: List of row vectors, upward radiance at each z.
        I_d: List of row vectors, downward radiance at each z.
    """
    N = F_ground.shape[0]
    F = F_ground.copy()
    z = 0.0
    # Sources specify adaptive Runge-Kutta routines (e.g., RKQS) for integration [S1, book].
    # A fixed step size is shown here for clarity; in practice, dz is adjusted dynamically.
    dz = 0.01

    # Step 1: Integrate Riccati equation upwards from z=0 to z=h
    while z < h:
        # dF/dz = P_du + F*P_dd + P_dd*F + F*P_dd*F
        k1 = P_du + F @ P_dd + P_dd @ F + F @ P_dd @ F
        k2 = P_du + (F + 0.5*dz*k1) @ P_dd + P_dd @ (F + 0.5*dz*k1) + (F + 0.5*dz*k1) @ P_dd @ (F + 0.5*dz*k1)
        k3 = P_du + (F + 0.5*dz*k2) @ P_dd + P_dd @ (F + 0.5*dz*k2) + (F + 0.5*dz*k2) @ P_dd @ (F + 0.5*dz*k2)
        k4 = P_du + (F + dz*k3) @ P_dd + P_dd @ (F + dz*k3) + (F + dz*k3) @ P_dd @ (F + dz*k3)
        F = F + (dz / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        z += dz

    F_h = F

    # Step 2: Compute upward radiance at top boundary
    I_u_h = I_d_h @ F_h

    # Step 3: Integrate radiance transport downwards from z=h to z=0
    # Explicit form of radiance transport ODEs (equation 3) not given in sources.
    # Integration uses the computed I_u(h) as the initial condition.
    I_u = []
    I_d = []
    z = h
    I_u_curr = I_u_h
    I_d_curr = I_d_h

    while z > 0:
        I_u.append(I_u_curr)
        I_d.append(I_d_curr)
        # Integration step would apply the radiance transport ODEs here [S1, book]
        z -= dz

    return I_u, I_d
```

## Subtopics

### [Plane Parallel Radiance Transport for Vegetation](20250-plane-parallel-radiance-transport-for-vegetation.md)
A method to compute global illumination in dense vegetation by assuming radiance depends positionally only on height $z$ and angularly on direction. It reduces partial differential equations to ordinary differential equations in $z$, solved via Runge-Kutta, and builds on the Riccati Equation for Boundary Conditions to handle the two-point boundary value problem.

### Fourier Series Expansion for Symmetry
A technique to reduce computational cost by expanding radiance vectors and matrices into a finite Fourier series in azimuth angle $\phi$, exploiting rotational symmetry [S1, book]. It splits the system of $2N$ coupled differential equations into $n+1$ independent groups of $2m$ equations, reducing time complexity from $O(N^3)$ to $O(nm^3)$ per step [S1, book].

## Operating characteristics
- **Time Complexity:** $O(N^3)$ per integration step for the Riccati equation, where $N$ is the number of direction bins in a hemisphere ($N = (m-1)n + 1$) [S1, book].
- **Scaling:** Performance degrades significantly with fine angular subdivisions due to the cubic complexity of matrix multiplications [S1, book].
- **Strengths:** Avoids complicated iterations required by shooting and relaxation methods for two-point boundary value problems [S1, book].
- **Limitations:** Computationally expensive for high-resolution angular discretization, mitigated by the Fourier series expansion variant [S1, book].
- **When to Use:** When solving radiance transport in layered media with known ground BRDF and where iterative methods are too slow or unstable [S1, book].

## Background
Originated in the context of global illumination in vegetation, specifically for plane-parallel radiance transport [S1, book]. The method was developed to address the computational inefficiency of shooting and relaxation methods for two-point boundary value problems in radiative transfer [S1, book]. It uses adaptive Runge-Kutta routines from the Numerical Recipes package for integration [S1, book].

## Sources
[S1] Plane parallel radiance transport for global illumination in vegetation, https://www.osti.gov/biblio/649229, fetched 2026-10-26 (book)

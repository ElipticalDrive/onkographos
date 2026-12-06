# Neo-Hookean Elasticity
Also called: Neo-Hookean Model
## Overview
Neo-Hookean elasticity is a constitutive model for elastic objects using Cauchy stress defined by the deformation gradient $\mathbf{F}$ [S1, unofficial]. It is distinguished from linear elasticity by its finite strain formulation and from plasticity models by its reversible, energy-conserving nature [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Deformation gradient tensor $\mathbf{F}$ ($3 \times 3$ matrix); Young’s modulus $E$; Poisson’s ratio $\nu$ [S1, unofficial].
*   **Outputs:** Cauchy stress tensor $\mathbf{T}$ ($3 \times 3$ matrix) [S1, unofficial].

**Data Structures:**
*   $\mathbf{F}$: $3 \times 3$ array of floats [S1, unofficial].
*   $\mathbf{T}$: $3 \times 3$ array of floats [S1, unofficial].
*   $J$: Scalar float, determinant of $\mathbf{F}$ [S1, unofficial].

**Algorithm Steps:**
1. Compute the determinant $J = \det(\mathbf{F})$ [S1, unofficial].
2. Compute the right Cauchy-Green deformation tensor $\mathbf{C} = \mathbf{F}\mathbf{F}^T$ [S1, unofficial].
3. Compute the logarithmic term $\log(J)$ [S1, unofficial].
4. Compute the stress contribution from shear: $\mu \mathbf{C}$ [S1, unofficial].
5. Compute the stress contribution from volumetric change: $(\lambda \log(J) - \mu)\mathbf{I}$ [S1, unofficial].
6. Sum the contributions: $\mathbf{T} = \mu \mathbf{C} + (\lambda \log(J) - \mu)\mathbf{I}$ [S1, unofficial].

**Formulas:**
The Cauchy stress $\mathbf{T}$ is calculated as:
$$ \mathbf{T} = \mu(\mathbf{F}\mathbf{F}^T) + (\lambda \log(J) - \mu)\mathbf{I} $$
where $J = \det(\mathbf{F})$, $\mathbf{F}^T$ is the transpose of $\mathbf{F}$, and $\mathbf{I}$ is the $3 \times 3$ identity tensor [S1, unofficial].

**Parameters:**
*   $\mu$ (Shear modulus): Derived from $E$ and $\nu$ [S1, unofficial].
*   $\lambda$ (First Lamé parameter): Derived from $E$ and $\nu$ [S1, unofficial].
*   Typical values for $E$ and $\nu$ are not given in the sources.

**Edge Cases and Pitfalls:**
*   **Singularity:** If $J \le 0$, $\log(J)$ is undefined. Clamp $J$ to a small positive epsilon to prevent domain errors [G].
*   **Incompressibility:** As $\nu \to 0.5$, $\lambda \to \infty$, causing volumetric locking. Use penalty methods or mixed formulations for nearly incompressible materials [G].
*   **Precision:** Large deformations can ill-condition $\mathbf{F}$. Double precision is recommended for $J$ and $\mathbf{T}$ calculations when strains are large [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def neo_hookean_stress(F, E, nu):
    # F is a 3x3 list of lists
    # Calculate Lamé parameters
    mu = E / (2.0 * (1.0 + nu))
    lam = (nu * E) / ((1.0 + nu) * (1.0 - 2.0 * nu))

    # Compute determinant J of 3x3 matrix F
    J = (F[0][0] * (F[1][1]*F[2][2] - F[1][2]*F[2][1])
       - F[0][1] * (F[1][0]*F[2][2] - F[1][2]*F[2][0])
       + F[0][2] * (F[1][0]*F[2][1] - F[1][1]*F[2][0]))

    # Guard against non-positive determinant
    if J <= 0.0:
        J = 1e-6  # [G] numerical stability guard

    # Compute F * F^T
    C = [[0.0]*3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                C[i][j] += F[i][k] * F[j][k]

    # Compute Cauchy stress T
    log_J = math.log(J)
    I = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    T = [[0.0]*3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            T[i][j] = mu * C[i][j] + (lam * log_J - mu) * I[i][j]

    return T
```

## Subtopics

### Elastic Control
Disperses the human face into a large number of elastic units, constructs an implicit control signal field, applies stress to each unit, and calculates shape changes via physical simulation [S2].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] PAC-NeRF: Physics Augmented Continuum Neural Radiance Fields for Geometry-Agnostic System Identification, https://arxiv.org/abs/2303.05512v1, fetched 2026-10-26 (unofficial)
[S2] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26

# Progressive Refinement Solver

Also called: Shooting Perspective Solver

## Overview
The Progressive Refinement Solver is an iterative method for solving the recursive radiosity formulation in the shooting perspective, originally proposed by Cohen et al. [1988] for interactive rendering [S1]. It initializes radiosity as emission and iteratively selects a kernel to shoot its unshot radiance into all other kernels [S1]. It is distinguished from direct solvers by its incremental convergence and from pure Monte-Carlo methods by its deterministic, sorted selection of energy transfer paths [S1].

## How it works
**Inputs:**
- $N$: Number of kernels.
- $\mathbf{E}_j^c$: Emission radiance for kernel $j$ in coefficient space.
- $\mathbf{f}_j$: Bidirectional Reflectance Distribution Function (BRDF) for kernel $j$.
- $\mathbf{Y}$: Spherical harmonics basis.
- $V_{ij}$: Visibility/geometry term between kernel $i$ and kernel $j$.

**Outputs:**
- $\mathbf{B}_i^c$: Final outgoing radiance for kernel $i$.
- $\widehat{\mathbf{B}}_i^c$: Intermediate calculated radiance.
- $\mathbf{B}_i^r$: Remaining unshot radiance for kernel $i$.

**Data Structures:**
- $\mathbf{B}^c$: Array of size $N$, storing current radiance coefficients for each kernel.
- $\delta \mathbf{B}^c$: Array of size $N$, storing unshot outgoing radiance for each kernel.
- $\widehat{\mathbf{B}}^c$: Array of size $N$, storing intermediate radiance.
- $\mathbf{B}^r$: Array of size $N$, storing remaining radiance.

**Algorithm Steps:**

1. **Initialization**: Set the initial radiosity $\mathbf{B}_j^c$ for all kernels $j \in \{1, \dots, N\}$ to their emission $\mathbf{E}_j^c$ [S1].
   $$ \mathbf{B}_j^c \leftarrow \mathbf{E}_j^c $$

2. **Iterative Shooting**: Repeat for a fixed number of steps or until unshot radiance is negligible:
   a. **Select Shooting Index**: Choose a kernel $i$ to shoot [S1]. The selection is heuristic; a common strategy is to select the index with the largest intensity of unshot outgoing radiance $\delta \mathbf{B}_i^c$ [S1].
   b. **Calculate Transfer**: Compute the radiance transferred from kernel $i$ to all other kernels $j$ [S1]. This is governed by the forward rendering equation in shooting perspective [S1]:
      $$ \forall j \in \{1, \dots, N\}, \mathbf{B}_j^c \leftarrow \mathbf{B}_j^c + \int_{P_j} \int_{P_i} \mathbf{f}_j(\mathbf{Y}^T \mathbf{B}_i^c) V_{ij} d\mathbf{x}' d\mathbf{x} $$
      Here, $\mathbf{B}_i^c$ is the radiance of the source kernel $i$, and the integral accounts for the BRDF, spherical harmonics basis, and geometry/visibility [S1].
   c. **Update Unshot Radiance**: Reduce the unshot radiance $\delta \mathbf{B}_i^c$ for the shooting kernel $i$ by the amount transferred [S1].

3. **Hybrid/Recursive Step**: If the solver is hybridized (e.g., with Monte-Carlo) or if an intermediate solution is required, compute the remaining radiance $\mathbf{B}_i^r$ for each kernel $i$ using the recursive formula [S1]:
   $$ \mathbf{B}_i^r = \delta \mathbf{B}_i^c + \sum_{j=1}^N \int_{P_i} \int_{P_j} \mathbf{f}_i(\mathbf{Y}^T \mathbf{B}_j^r) V_{ji} d\mathbf{x}' d\mathbf{x} $$
   where $\mathbf{B}_j^r$ denotes the remaining radiance in the coefficient space of the spherical harmonics basis [S1].

4. **Final Radiance Calculation**: Compute the final outgoing radiance $\mathbf{B}_i^c$ using the intermediate calculated radiance $\widehat{\mathbf{B}}_i^c$, the remaining radiance $\mathbf{B}_i^r$, and the unshot radiance $\delta \mathbf{B}_i^c$ [S1]:
   $$ \mathbf{B}_i^c = \widehat{\mathbf{B}}_i^c + \mathbf{B}_i^r - \delta \mathbf{B}_i^c $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def progressive_refinement_solver(N, emission, brdf_func, basis, visibility_func, max_steps):
    # B_c: Current radiance coefficients, initialized to emission E^c [S1]
    B_c = list(emission)
    # delta_B_c: Unshot outgoing radiance, initialized to emission E^c [S1]
    delta_B_c = list(emission)
    # B_hat_c: Intermediate calculated radiance, initialized to 0 [S1]
    B_hat_c = [0.0] * N
    # B_r: Remaining radiance, initialized to 0 [S1]
    B_r = [0.0] * N

    for step in range(max_steps):
        # Step 2a: Select shooting index i with largest unshot radiance [S1]
        i = delta_B_c.index(max(delta_B_c))

        # Step 2b: Shoot radiance from kernel i to all j [S1]
        transfer = [0.0] * N
        for j in range(N):
            if j == i:
                continue
            # Evaluate the double integral over P_j and P_i.
            # The sources do not specify the numerical integration method [S1].
            sh_coeffs = basis.transform(B_c[i])
            f_val = brdf_func(j, sh_coeffs)
            V_val = visibility_func(i, j)
            # Approximate integral as product of BRDF and visibility for implementation [G]
            transfer[j] = f_val * V_val

        # Update radiance for all target kernels j [S1]
        for j in range(N):
            if j != i:
                B_c[j] += transfer[j]

        # Update unshot radiance for the shooting kernel i [S1]
        total_shot = sum(transfer)
        delta_B_c[i] -= total_shot
        if delta_B_c[i] < 0:
            delta_B_c[i] = 0.0

        # Track intermediate radiance for final calculation [S1]
        B_hat_c = list(B_c)

    # Step 3: Compute remaining radiance B_i^r recursively [S1]
    # B_i^r = delta_B_i^c + sum_j(integral(f_i(Y^T B_j^r) V_ji))
    # The sources do not provide a closed-form or iterative solver for this recursion [S1].
    # Implementation requires a separate solver (e.g., Monte-Carlo) [S1].

    # Step 4: Compute final outgoing radiance [S1]
    B_final = [B_hat_c[i] + B_r[i] - delta_B_c[i] for i in range(N)]
    return B_final
```

**Parameters:**
- **Shooting Index Selection**: Heuristic, e.g., selecting the index with the largest intensity of unshot outgoing radiance [S1].

**Edge Cases and Pitfalls:**
- **Precision**: Not given in the sources.
- **Boundaries**: Not given in the sources.
- **Degenerate Input**: Kernels with zero area or zero emission may cause division by zero or undefined behavior in the integral if not handled [G].

## Subtopics

### Hybrid Solvers
Combining Progressive Refinement with Monte-Carlo solvers to handle large numbers of kernels efficiently [S1].

### Monte-Carlo Solver
A complementary method that uses stochastic sampling to solve the remaining radiance equation [S1].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Measured Performance**: Not given in the sources.
- **Scaling**: Not given in the sources.
- **Strengths**: Interactive rendering capability due to incremental updates [S1].
- **Limitations**: Simply applying progressive refinement cannot efficiently reach the final converged solution for hundreds of thousands of kernels, requiring hybridization with other solvers [S1].
- **When to Use**: Interactive rendering [S1].
- **When Not to Use**: Not given in the sources.

## Background
The Progressive Refinement Solver was proposed by Cohen et al. [1988] for interactive rendering [S1]. It is based on the shooting perspective of the radiosity equation [S1]. The method has been adapted for differentiable light transport with Gaussian surfels [S1].

## Sources
[S1] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27

# Conjugate Gradient (CG)

## Overview
Conjugate Gradient (CG) is an iterative solver for tomographic reconstruction that minimizes the quadratic error functional $J(f) = ||proj - Rf||^2$ by solving the normal equations $R^T R f = R^T proj$ [S1, unofficial]. It converges rapidly but does not guarantee the positivity of estimated values [S2, unofficial]. It is significantly faster than [Expectation-Maximization (EM) Update](18232-expectation-maximization-em-update.md) [S2, unofficial].

## How it works
**Inputs:**
- $proj$: Vector of measured projection data.
- $R$: Forward projection operator (matrix or function).
- $R^T$: Backprojection operator (transpose of $R$).
- $f^{(0)}$: Initial estimate of the object (volume).

**Outputs:**
- $f^{(n)}$: Reconstructed object estimate at iteration $n$.

**Data Structures:**
- Vectors $f, r, p$ of size $N$ (number of voxels) [G].
- Scalars $\alpha_n, \beta_n$.

**Algorithm Steps:**
1. Initialize the residual $r_0$ and search direction $p_1$:
   $$r_0 = R^T (proj - R f^{(0)})$$
   $$p_1 = r_0$$
2. For iteration $n = 1, 2, \dots$ until convergence:
   a. Compute the residual $r_n$:
      $$r_n = R^T (proj - R f^{(n)})$$ [S1, unofficial]
   b. Compute the step size $\alpha_n$:
      $$\alpha_n = \frac{p_n^T p_n}{(R p_n)^T (R p_n)}$$ [S1, unofficial]
   c. Update the solution estimate:
      $$f^{(n+1)} = f^{(n)} + \alpha_n p_n$$ [S1, unofficial]
   d. Compute the conjugate coefficient $\beta_n$ (for $n > 1$):
      $$\beta_n = \frac{(R r_{n-1})^T (R p_n)}{(R p_{n-1})^T (R p_{n-1})}$$ [S1, unofficial]
   e. Update the search direction:
      $$p_{n+1} = r_n - \beta_n p_n$$ [S1, unofficial]
   Conditions: The directions satisfy $<p_{n+1}, r_n> = 0$ and $<p_{n+1}, R^T R p_n> = 0$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def conjugate_gradient(proj, R, R_T, f_init, max_iter):
    f = f_init.copy()
    r = R_T(proj - R(f))  # r_0
    p = r.copy()          # p_1 = r_0
    p_prev = r.copy()     # p_0 placeholder for beta calculation [G]

    for n in range(1, max_iter + 1):
        # r_n = R^T (proj - R f^{(n)})
        r_n = R_T(proj - R(f))

        # alpha_n = (p_n^T p_n) / ((R p_n)^T (R p_n))
        R_p = R(p)
        alpha_n = (p.dot(p)) / (R_p.dot(R_p))

        # f^{(n+1)} = f^{(n)} + alpha_n p_n
        f = f + alpha_n * p

        if n > 1:
            # beta_n = ((R r_{n-1})^T (R p_n)) / ((R p_{n-1})^T (R p_{n-1}))
            R_r_prev = R(r_prev)
            R_p_prev = R(p_prev)
            beta_n = (R_r_prev.dot(R_p)) / (R_p_prev.dot(R_p_prev))
            p_next = r_n - beta_n * p
        else:
            p_next = r_n  # p_2 = r_1 [G]

        r_prev = r_n
        p_prev = p
        p = p_next

        if r_n.dot(r_n) < 1e-12:  # Convergence check [G]
            break

    return f
```

**Edge Cases and Pitfalls:**
- **Positivity:** The additive correction term does not guarantee that the estimated values remain positive [S2, unofficial]. This is a significant pitfall for tomographic reconstruction where voxel values (density/attenuation) must be non-negative [G].
- **Convergence:** Non-convergence problems can appear faster with CG compared to EM [S2, unofficial].
- **Conditioning:** The method solves $R^T R f = R^T proj$. If $R^T R$ is ill-conditioned, convergence may be slow or unstable [G].

## Subtopics

### [Conjugate Gradient with Constraints](24216-conjugate-gradient-with-constraints.md)
Conjugate Gradient with Constraints (CCG) is an iterative tomographic reconstruction algorithm that minimizes a least-squares cost function by comparing measured projections $y$ with simulated projections $\tilde{y}$, using a conjugate gradient solver to update the object estimate $\tilde{x}$. It is distinguished from standard Conjugate Gradient (CG) by its ability to enforce user-specified constraints during the extremization process, ensuring the solution remains within physically or logically defined bounds. Unlike filtered back projection, CCG handles complex, non-linear absorption models and multi-material scenarios, though at the cost of significantly higher memory usage.

### Filtered Conjugate Gradient with Surface Projection
This variant solves linear equations with surface constraints without degrading system conditioning or losing positive definiteness [S3, unofficial]. It applies Lagrange multipliers to augment the linear equations system to enforce the constraint that particles remain on the surface [S3, unofficial]. During the conjugate gradient resolution, it projects the initial residual and successive iterative solutions along the surface tangent plane [S3, unofficial]. After the conjugate gradient resolution, it corrects particle positions by projecting them directly to the surface [S3, unofficial].

## Operating characteristics
- **Convergence Speed:** Converges rapidly for overdetermined systems [S2, unofficial]. Significantly faster than [Expectation-Maximization (EM) Update](18232-expectation-maximization-em-update.md) [S2, unofficial].
- **Limitations:** Does not guarantee positivity of the solution [S2, unofficial]. More prone to non-convergence issues than EM [S2, unofficial].
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.

## Background
Conjugate Gradient is a classic descent method used for tomographic reconstruction [S2, unofficial]. It is derived from the minimization of the quadratic error functional in the case of data overdetermination [S1, unofficial]. The method is equivalent to the Expectation-Maximization algorithm when a Gaussian distribution is chosen, though it converges much faster [S2, unofficial]. It is widely used in tomographic reconstruction due to its speed [S2, unofficial].

## Sources
[S1] Reconstruction Tomographique Mojette, https://theses.hal.science/tel-00426920v1, fetched 2026-10-26 (unofficial)
[S2] Élaboration d'une méthode tomographique de reconstruction 3D en vélocimétrie par image de particules basée sur les processus ponctuels marqués, https://hal.science/tel-01292656v3, fetched 2026-10-26 (unofficial)
[S3] Dynamic Triangulation of Implicit Surfaces: towards the handling of topology changes, https://inria.hal.science/inria-00132537, fetched 2026-10-26 (unofficial)

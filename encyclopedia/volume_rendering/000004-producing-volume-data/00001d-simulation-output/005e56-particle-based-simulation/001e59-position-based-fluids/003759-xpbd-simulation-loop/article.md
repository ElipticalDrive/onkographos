# XPBD Simulation Loop

Also called: Extended Position-Based Dynamics, Position-Based Dynamics (PBD) / Extended PBD (XPBD)

## Overview
The XPBD simulation loop is a time-stepping method that treats a dynamic system as a set of $N$ vertices and $M$ constraints, converting variational energy minimization into sequential constraint projections [S1]. It is widely used for fluid simulation, rigid bodies, and hyperelastic objects [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** Current particle positions $x_n$, velocities $v_n$, external forces $f_{ext}(x)_n$, time step $\Delta t$, lumped mass matrix $M$, constraint vector $C(x)$, compliance matrix $\alpha$, and solver iteration count `solverIterations` [S1].
- **Outputs:** Updated positions $x_{n+1}$ and velocities $v_{n+1}$ [S1].

**Data Structures:**
- **Positions ($x$):** Vector of size $3N$ storing vertex coordinates [S1].
- **Velocities ($v$):** Vector of size $3N$ storing vertex velocities [S1].
- **Mass Matrix ($M$):** Lumped diagonal mass matrix of size $N \times N$ (or $3N \times 3N$ with repeated masses) [S1].
- **Constraints ($C$):** Vector of size $M$, where each element $C_j(x)$ evaluates the violation of the $j$-th constraint [S1].
- **Compliance ($\alpha$):** Diagonal matrix of size $M \times M$ (or scalar per constraint), representing the inverse of constraint stiffness [S1].
- **Multipliers ($\lambda$):** Vector of size $M$, storing constraint force multipliers [S1].

**Numbered Steps:**

1.  **Predict Position:** Compute the predicted position $\tilde{x}$ by integrating velocities and external forces:
    $$ \tilde{x} \leftarrow x_n + \Delta t v_n + \Delta t^2 M^{-1} f_{ext}(x)_n $$
    [S1]

2.  **Initialize Solve Variables:** Set the current position estimate $x_0$ to the predicted position $\tilde{x}$ and initialize the constraint multipliers $\lambda_0$ to zero:
    $$ x_0 \leftarrow \tilde{x}, \quad \lambda_0 \leftarrow 0 $$
    [S1]

3.  **Iterative Constraint Projection:** For $i = 0$ to `solverIterations` - 1:
    a. **Compute Multiplier Update ($\Delta \lambda$):** In the parallel Gauss-Seidel-like scheme, each constraint $j$ is updated independently [S1]:
    $$ \Delta \lambda_j \leftarrow \frac{-\Delta t^2 C_j(x_i) - \alpha_j}{\Delta t^2 \nabla C_j(x_i) M^{-1} \nabla C_j(x_i)^\top + \alpha_j} $$
    where $\nabla C_j(x_i)$ is the gradient of the $j$-th constraint with respect to positions at iteration $i$, and $\alpha_j$ is the compliance for constraint $j$ [S1].
    b. **Compute Primal Variable Update ($\Delta x$):** Calculate the position correction using the computed multipliers:
    $$ \Delta x = M^{-1} \nabla C(x_i)^\top \Delta \lambda $$
    [S1]
    c. **Update Multipliers:**
    $$ \lambda_{i+1} \leftarrow \lambda_i + \Delta \lambda $$
    [S1]
    d. **Update Positions:**
    $$ x_{i+1} \leftarrow x_i + \Delta x $$
    [S1]

4.  **Finalize Step:** Update the final positions and compute new velocities:
    $$ x_{n+1} \leftarrow x_i \quad (\text{where } i = \text{solverIterations}) $$
    $$ v_{n+1} \leftarrow \frac{x_{n+1} - x_n}{\Delta t} $$
    [S1]

**Parameters:**
- `solverIterations`: Number of iterations for the XPBD solver. Set to 10 for fluids and 50 for solids [S1].
- $\Delta t$: Simulation time step size. Set to 0.005 seconds [S1].

**Edge Cases and Pitfalls:**
- **Singularity:** If the mass matrix $M$ is singular (zero mass), $M^{-1}$ is undefined. Ensure all particles have non-zero mass [G].
- **Constraint Violation:** If constraints are too stiff (small $\alpha$) and iterations are insufficient, the system may exhibit jitter or instability [G].
- **Gradient Computation:** $\nabla C_j(x)$ must be computed accurately. For SPH-based density constraints, the gradient involves kernel derivatives [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def xpbd_simulation_loop(x_n, v_n, f_ext, dt, m_inv, constraints, alphas, solver_iterations):
    """
    x_n: list of 3D position tuples (N,)
    v_n: list of 3D velocity tuples (N,)
    f_ext: list of 3D force tuples (N,)
    dt: float, time step size
    m_inv: list of floats, inverse mass for each particle (N,)
    constraints: list of constraint objects, each with evaluate(x) and gradient(x)
    alphas: list of floats, compliance values per constraint (M,)
    solver_iterations: int
    """
    N = len(x_n)
    M = len(constraints)
    
    # 1. Predict Position
    x_pred = []
    for i in range(N):
        x_pred.append(tuple(x_n[i][d] + dt * v_n[i][d] + dt**2 * m_inv[i] * f_ext[i][d] for d in range(3)))
        
    # 2. Initialize Solve Variables
    x_curr = list(x_pred)
    lambdas = [0.0] * M
    
    # 3. Iterative Constraint Projection
    for i in range(solver_iterations):
        delta_lambda = [0.0] * M
        delta_x = [0.0, 0.0, 0.0] * N  # Flattened or list of tuples; using list of tuples for clarity
        
        # 3a. Compute Multiplier Update (Parallel Gauss-Seidel)
        for j in range(M):
            c_j = constraints[j].evaluate(x_curr)
            grad_c_j = constraints[j].gradient(x_curr)  # Returns list of 3D tuples, length N
            
            # Compute denominator: dt^2 * sum_k (m_inv[k] * dot(grad_c_j[k], grad_c_j[k])) + alpha_j
            denom = alphas[j]
            for k in range(N):
                g = grad_c_j[k]
                denom += dt**2 * m_inv[k] * (g[0]**2 + g[1]**2 + g[2]**2)
            
            # Numerator: -dt^2 * C_j - alpha_j
            num = -dt**2 * c_j - alphas[j]
            delta_lambda[j] = num / denom
            
        # 3b. Compute Primal Variable Update
        delta_x = [[0.0, 0.0, 0.0] for _ in range(N)]
        for j in range(M):
            grad_c_j = constraints[j].gradient(x_curr)
            dl_j = delta_lambda[j]
            for k in range(N):
                g = grad_c_j[k]
                delta_x[k][0] += m_inv[k] * g[0] * dl_j
                delta_x[k][1] += m_inv[k] * g[1] * dl_j
                delta_x[k][2] += m_inv[k] * g[2] * dl_j
                
        # 3c. Update Multipliers
        for j in range(M):
            lambdas[j] += delta_lambda[j]
            
        # 3d. Update Positions
        for k in range(N):
            x_curr[k] = tuple(x_curr[k][d] + delta_x[k][d] for d in range(3))
            
    # 4. Finalize Step
    x_n_plus_1 = list(x_curr)
    v_n_plus_1 = []
    for k in range(N):
        v_n_plus_1.append(tuple((x_n_plus_1[k][d] - x_n[k][d]) / dt for d in range(3)))
        
    return x_n_plus_1, v_n_plus_1
```

## Subtopics

### [Mass-Spring System Simulation](21252-mass-spring-system-simulation.md)
A deformation method where a coarse tetrahedral mesh serves as a geometric proxy for simulation, configured as a mass-spring system to balance computational efficiency with accurate representation of complex deformations.

## Operating characteristics
- **Time Complexity:** $O(I \cdot M \cdot N)$ per time step, where $I$ is the number of solver iterations, $M$ is the number of constraints, and $N$ is the number of particles [G].
- **Memory Complexity:** $O(N + M)$ to store positions, velocities, masses, and constraints [G].
- **Measured Performance:** The method is designed for real-time simulation. Using 10 iterations for fluids and 50 for solids allows for stable simulation at $\Delta t = 0.005$ seconds [S1].
- **Strengths:** Easy to implement; parallelizable via Gauss-Seidel scheme; versatile for fluids, rigid bodies, and hyperelastic objects [S1].
- **Limitations:** Requires careful tuning of compliance and iterations; accuracy depends on the number of iterations [G].
- **When to use:** Real-time simulation of deformable bodies and fluids where stability is more critical than exact physical accuracy [G].
- **When not to use:** When high-fidelity physical accuracy is required for stiff materials with very few time steps, or when the constraint graph is dense and non-sparse [G].

## Background
XPBD (Extended Position-Based Dynamics) was introduced as an extension of PBD to handle compliance, allowing for more realistic simulation of materials with varying stiffness [S1]. It is widely used in computer graphics for fluid simulation, rigid body dynamics, and hyperelastic object simulation [S1]. The method converts variational optimization into constraint projections, making it computationally efficient [S1].

## Sources
[S1] Gaussian Splashing: Unified Particles for Versatile Motion Synthesis and Rendering, https://doi.org/10.1109/CVPR52734.2025.00057, fetched 2026-10-29

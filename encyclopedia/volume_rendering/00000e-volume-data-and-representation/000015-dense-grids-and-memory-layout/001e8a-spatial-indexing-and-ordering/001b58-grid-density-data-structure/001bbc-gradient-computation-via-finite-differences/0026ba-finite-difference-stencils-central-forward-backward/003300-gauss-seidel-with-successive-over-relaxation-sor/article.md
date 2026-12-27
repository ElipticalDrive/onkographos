# Gauss-Seidel with Successive Over-Relaxation (SOR)
Also called: Gauss-Seidel SOR, Gauss-Seidel with Successive Over-Relaxation (SOR) for 3D Heat Conduction, Iterative Laplace Solver

## Overview
Gauss-Seidel with Successive Over-Relaxation (SOR) is an iterative numerical method for solving the steady-state heat equation (Laplace equation $\nabla^2 T = 0$) on a 3D uniform grid [S1, unofficial]. It updates grid points using the most recently computed neighbor values and accelerates convergence by over-relaxing the update step with a parameter $\omega$, reducing iteration counts compared to standard Jacobi methods [S1, unofficial].

## How it works
**Inputs:**
- A 3D scalar field $T$ on a uniform Cartesian grid with dimensions $n_x \times n_y \times n_z$ [S1, unofficial].
- Boundary conditions: Dirichlet (fixed values) on top/bottom faces and Neumann (zero gradient/adiabatic) on side walls [S1, unofficial].
- SOR relaxation parameter $\omega$, convergence tolerance $\epsilon$, and maximum iteration limit [S1, unofficial].

**Outputs:**
- The converged 3D scalar field $T$ satisfying the discrete Laplace equation [S1, unofficial].

**Data Structures:**
- `temperature`: A 3D array of shape $(n_x, n_y, n_z)$ with floating-point values, where indices correspond to grid points $(i, j, k)$ [S1, unofficial].

**Formulas:**
The discrete Laplace equation for a uniform grid is:
$$ T[i,j,k] = \frac{1}{6} \left( T[i+1,j,k] + T[i-1,j,k] + T[i,j+1,k] + T[i,j-1,k] + T[i,j,k+1] + T[i,j,k-1] \right) $$
The SOR update rule is:
$$ T_{new}[i,j,k] = (1 - \omega) T_{old}[i,j,k] + \omega \left( \frac{1}{6} \sum_{\text{neighbors}} T \right) $$
The convergence residual is:
$$ \text{residual} = | T_{new}[i,j,k] - T_{old}[i,j,k] | $$

**Parameters:**
- $\omega$: SOR relaxation parameter. Typical value is $1.5$. Range is $1 < \omega < 2$. Optimal is approximately $1.5$–$1.9$ [S1, unofficial].
- `tolerance`: Convergence criterion based on max equation residual. Typical value is $10^{-5}$ [S1, unofficial].
- `max_iterations`: Maximum number of iterations allowed. Typical value is $5000$ [S1, unofficial].

**Steps:**
1. Initialize the temperature field with linear interpolation between boundaries: $T[:, :, k] = t_{hot} + (t_{cold} - t_{hot}) \times \frac{k}{n_z - 1}$ [S1, unofficial].
2. Apply Dirichlet boundary conditions: set the bottom face ($k=0$) to $t_{hot}$ and the top face ($k=n_z-1$) to $t_{cold}$ [S1, unofficial].
3. Apply Neumann (adiabatic) boundary conditions on side walls by copying values from adjacent interior cells: $x=0$ copies from $x=1$, $x=n_x-1$ copies from $x=n_x-2$, $y=0$ copies from $y=1$, and $y=n_y-1$ copies from $y=n_y-2$ [S1, unofficial].
4. Loop over interior points $i \in [1, n_x-2]$, $j \in [1, n_y-2]$, $k \in [1, n_z-2]$ [S1, unofficial].
5. Calculate the neighbor sum: $S = T[i+1,j,k] + T[i-1,j,k] + T[i,j+1,k] + T[i,j-1,k] + T[i,j,k+1] + T[i,j,k-1]$ [S1, unofficial].
6. Calculate the tentative new value: $t_{new} = S / 6.0$ [S1, unofficial].
7. Calculate the residual: $r = | t_{new} - T[i,j,k] |$ and track the maximum residual [S1, unofficial].
8. Apply the SOR update: $T[i,j,k] = (1 - \omega) T[i,j,k] + \omega t_{new}$ [S1, unofficial].
9. After updating all interior points, re-apply the boundary conditions [S1, unofficial].
10. Check if the maximum residual is less than $\epsilon$; if not, repeat from step 4, otherwise terminate [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solve_sor(nx: int, ny: int, nz: int, t_hot: float, t_cold: float, 
              omega: float, tolerance: float, max_iterations: int) -> tuple:
    """
    Solves the 3D steady-state heat equation using Gauss-Seidel with SOR.
    """
    # Initialize 3D array with zeros
    temperature = [[[0.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
    
    # Linear interpolation between boundaries
    for k in range(nz):
        z_ratio = k / (nz - 1)
        for i in range(nx):
            for j in range(ny):
                temperature[i][j][k] = t_hot + (t_cold - t_hot) * z_ratio
                
    # Apply initial boundary conditions
    for i in range(nx):
        for j in range(ny):
            temperature[i][j][0] = t_hot
            temperature[i][j][nz - 1] = t_cold
    for j in range(ny):
        for k in range(nz):
            temperature[0][j][k] = temperature[1][j][k]
            temperature[nx - 1][j][k] = temperature[nx - 2][j][k]
    for i in range(nx):
        for k in range(nz):
            temperature[i][0][k] = temperature[i][1][k]
            temperature[i][ny - 1][k] = temperature[i][ny - 2][k]
            
    max_residual = float('inf')
    iterations = 0
    
    for iteration in range(1, max_iterations + 1):
        max_residual = 0.0
        
        # Update interior points
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                for k in range(1, nz - 1):
                    # Sum of six neighbors
                    neighbor_sum = (
                        temperature[i + 1][j][k] +
                        temperature[i - 1][j][k] +
                        temperature[i][j + 1][k] +
                        temperature[i][j - 1][k] +
                        temperature[i][j][k + 1] +
                        temperature[i][j][k - 1]
                    )
                    
                    # New value from Laplace equation
                    t_new = neighbor_sum / 6.0
                    
                    # Compute residual
                    residual = abs(t_new - temperature[i][j][k])
                    if residual > max_residual:
                        max_residual = residual
                        
                    # SOR update
                    temperature[i][j][k] = (1 - omega) * temperature[i][j][k] + omega * t_new
        
        # Re-apply boundary conditions after each iteration
        for i in range(nx):
            for j in range(ny):
                temperature[i][j][0] = t_hot
                temperature[i][j][nz - 1] = t_cold
        for j in range(ny):
            for k in range(nz):
                temperature[0][j][k] = temperature[1][j][k]
                temperature[nx - 1][j][k] = temperature[nx - 2][j][k]
        for i in range(nx):
            for k in range(nz):
                temperature[i][0][k] = temperature[i][1][k]
                temperature[i][ny - 1][k] = temperature[i][ny - 2][k]
        
        iterations = iteration
        
        if max_residual < tolerance:
            break
            
    return temperature, iterations
```

**Edge Cases and Pitfalls:**
- Boundary conditions must be reapplied after each iteration to maintain fixed Dirichlet values and zero-gradient Neumann conditions [S1, unofficial].
- A linear initial guess reduces the number of iterations required for convergence compared to a uniform initial condition [S1, unofficial].

## Operating characteristics
- Time and memory complexity: Not given in the sources. [G]
- Measured performance with hardware, resolution, and scene: Not given in the sources. [G]
- Scaling: Not given in the sources. [G]
- Strengths and limitations: Not given in the sources. [G]
- When to use and when not: Not given in the sources. [G]

## Background
The method originates from numerical analysis for solving partial differential equations, specifically the steady-state heat equation [S1, unofficial]. It combines the Gauss-Seidel iterative method, which updates variables using the most recent values, with Successive Over-Relaxation (SOR), a technique to accelerate convergence by extrapolating the update step [S1, unofficial].

## Sources
[S1] Vtk-Examples/src/02_advanced_shapes/volume_rendering.py at main ..., https://github.com/djeada/VTK-Examples/blob/main/src/02_advanced_shapes/volume_rendering.py, fetched 2026-10-29 (unofficial)

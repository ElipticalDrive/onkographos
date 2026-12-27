# SDF Optimization via Finite Differences

Also called: Finite Difference SDF Optimization, Mesh-Difference SDF Training

## Overview
This method optimizes SDF values and learnable weights to minimize the geometric difference between an extracted mesh and a target reference mesh [S1, unofficial]. It differs from standard SDF evaluation by treating SDF values as learnable parameters updated via gradient descent, computing gradients using finite differences rather than analytical derivatives [S1, unofficial]. It builds on [Implicit Surface Field Function Evaluation](1599-implicit-surface-field-function-evaluation.md) [G].

## How it works
**Inputs:**
- Initial learnable weights: $\beta$ (size `num_cubes` $\times$ 12), $\alpha$ (size `num_cubes` $\times$ 8), $\gamma$ (size `num_cubes`) [S1, unofficial].
- Target mesh geometry for loss computation [S1, unofficial].
- Initial SDF values (vector) [G].

**Outputs:**
- Optimized SDF values [S1, unofficial].
- Optimized weights $\beta, \alpha, \gamma$ [S1, unofficial].

**Data Structures:**
- `sdf`: Vector of SDF values [S1, unofficial].
- `beta`: Matrix, size `num_cubes` $\times$ 12, RowMajor [S1, unofficial].
- `alpha`: Matrix, size `num_cubes` $\times$ 8, RowMajor [S1, unofficial].
- `gamma`: Vector, size `num_cubes` [S1, unofficial].

**Parameters:**
- `eps`: Finite difference step size, $10^{-4}$ [S1, unofficial].
- `clamp_range`: SDF value bounds, $[-1.0, 1.0]$ [S1, unofficial].
- `max_updates`: Number of SDF values to update per iteration, $\min(100, \text{sdf.size()})$ [S1, unofficial].

**Steps:**
1. **Initialization:** Set $\beta, \alpha, \gamma$ to zero [S1, unofficial]. Add noise: $\beta_{i,j} \leftarrow \beta_{i,j} + \text{noise}() \times 0.1$, $\alpha_{i,j} \leftarrow \alpha_{i,j} + \text{noise}() \times 0.1$, $\gamma_i \leftarrow \gamma_i + \text{noise}() \times 0.1$ for all $i, j$ [S1, unofficial].
2. **Gradient Computation:** Loop $i$ from $0$ to `max_updates` - 1:
   a. Perturb: `sdf[i] += eps`.
   b. Extract mesh `mesh_plus` using current SDF and weights [G].
   c. Compute loss `loss_plus` between `mesh_plus` and target [G].
   d. Perturb: `sdf[i] -= 2 * eps` (resulting in `sdf[i] = original - eps`).
   e. Extract mesh `mesh_minus` [G].
   f. Compute loss `loss_minus` [G].
   g. Reset: `sdf[i] += eps` (restoring original value) [S1, unofficial].
   h. Compute gradient: `sdf_grad[i] = (loss_plus - loss_minus) / (2 * eps)` [S1, unofficial].
3. **Optimization Step:** Apply gradient step to update SDF values [S1, unofficial].
4. **Clamping:** Clamp all SDF values to $[-1.0, 1.0]$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def optimize_sdf_finite_difference(sdf, beta, alpha, gamma, target_mesh, eps=1e-4, clamp_min=-1.0, clamp_max=1.0, max_updates=100, num_iterations=1000, learning_rate=1e-3):
    """
    Optimizes SDF values and weights using finite difference gradients.
    """
    num_cubes = beta.shape[0]
    N_sdf = len(sdf)
    
    # Initialization
    beta[:] = 0.0
    alpha[:] = 0.0
    gamma[:] = 0.0
    
    # Add noise
    beta += np.random.randn(*beta.shape) * 0.1
    alpha += np.random.randn(*alpha.shape) * 0.1
    gamma += np.random.randn(*gamma.shape) * 0.1
    
    for iteration in range(num_iterations):
        sdf_grad = np.zeros_like(sdf)
        limit = min(max_updates, N_sdf)
        
        # Loop i from 0 to min(100, sdf.size())-1
        for i in range(limit):
            sdf_orig = sdf[i]
            
            # Perturb sdf[i] += eps
            sdf[i] = sdf_orig + eps
            # Extract mesh_plus using current SDF and weights [G]
            # Sources do not specify the exact mesh extraction implementation.
            mesh_plus = None
            # Compute loss between mesh_plus and target [G]
            # Sources do not specify the exact loss computation.
            loss_plus = 0.0
            
            # Perturb sdf[i] -= 2*eps
            sdf[i] = sdf_orig - eps
            # Extract mesh_minus [G]
            # Sources do not specify the exact mesh extraction implementation.
            mesh_minus = None
            # Compute loss_minus [G]
            # Sources do not specify the exact loss computation.
            loss_minus = 0.0
            
            # Reset sdf[i] += eps
            sdf[i] = sdf_orig
            
            # Compute gradient
            sdf_grad[i] = (loss_plus - loss_minus) / (2 * eps)
            
        # Apply gradient step (standard SGD update) [G]
        sdf -= learning_rate * sdf_grad
        
        # Clamp SDF values to [-1.0, 1.0]
        np.clip(sdf, clamp_min, clamp_max, out=sdf)
        
    return sdf, beta, alpha, gamma
```

**Edge Cases and Pitfalls:**
- Precision: The finite difference step `eps` must be small enough to approximate the derivative but large enough to avoid numerical noise in mesh extraction and loss computation [S1, unofficial].
- Boundaries: SDF values are clamped to $[-1.0, 1.0]$, which may affect gradients near the boundaries [S1, unofficial].
- Degenerate Input: If the target mesh is empty or invalid, the loss computation may fail [G].

## Subtopics

### [Gradient-Based Mesh Optimization](4628-gradient-based-mesh-optimization.md)
Gradient-Based Mesh Optimization reconstructs unknown 3D geometry by optimizing a parameterized representation, typically a Signed Distance Field (SDF), to minimize geometric discrepancies between rendered multi-view images and a reference mesh. It sets itself apart from this method by directly optimizing SDF values or mesh parameters against multiview mask and depth losses, often incorporating specific regularizers for fabricability or pipeline stability.

## Operating characteristics
- **Time Complexity:** Each gradient computation for one SDF value requires two mesh extractions and two loss computations [S1, unofficial]. With `max_updates` = 100, this is $O(100 \cdot (M_{extract} + L_{compute}))$ per iteration, where $M_{extract}$ is mesh extraction cost and $L_{compute}$ is loss computation cost [S1, unofficial].
- **Memory Complexity:** Stores SDF, beta, alpha, gamma, and temporary meshes for perturbation [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Updating only 100 SDF values per iteration allows for faster convergence or larger grids, but may slow down global convergence [S1, unofficial].
- **Strengths:** Does not require analytical gradients for the SDF or mesh extraction, making it applicable to complex implicit surface definitions [S1, unofficial].
- **Limitations:** Computationally expensive due to repeated mesh extractions. Gradient noise may affect stability [G].
- **When to use:** When analytical gradients are unavailable or too complex to derive, and the SDF representation is flexible enough to be optimized directly [S1, unofficial].
- **When not to use:** When real-time performance is critical, or when the SDF is defined by simple primitives with known analytical gradients [G].

## Background
This method is associated with the FlexiCubes framework, which uses a learnable SDF representation for mesh optimization [S1, unofficial]. The approach of optimizing SDF values directly via finite differences is a technique used in neural implicit surface reconstruction and mesh optimization pipelines [S1, unofficial].

## Sources
[S1] ddiakopoulos/flexicubes_cpp, https://github.com/ddiakopoulos/flexicubes_cpp, fetched 2026-10-27 (unofficial)

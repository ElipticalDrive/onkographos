# FISTA (Fast Iterative Shrinkage-Thresholding Algorithm)
Also called: FISTA reconstruction, Fast Iterative Shrinkage-Thresholding Algorithm

## Overview
FISTA is an iterative optimization algorithm for solving inverse problems in tomographic reconstruction, combining gradient descent with Nesterov’s momentum acceleration to handle constraints via projection or proximal operators [S1, unofficial]. It is implemented within the `flextomo` project for volume reconstruction [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** `projections` (measured sinogram data), `volume` (initial volume estimate), `geometry` (scanner geometry parameters defining forward and adjoint operators), `iterations` (integer count of steps), `lmbda` (regularization parameter, default $10^{-3}$), `bounds` (optional min/max intensity constraints), `subsets` (integer, default 10) [S1, unofficial].
- **Outputs:** Reconstructed `volume` array.

**Data Structures:**
- `volume`: Float32 array of shape `[vrt, mag, hrz]` representing the 3D volume.
- `volume_t`: Float32 array of shape `[vrt, mag, hrz]` for the extrapolated variable.
- `volume_old`: Float32 array of shape `[vrt, mag, hrz]` for the previous iteration's volume.
- `volume_tv`: Float32 array of shape `[3, vrt, mag, hrz]` for gradient storage (used if TV minimization is implemented, though noted as not implemented in the primary source version) [S1, unofficial].

**Algorithm Steps:**
1. Initialize `volume_old` and `volume_t` as copies of the initial `volume` [S1, unofficial].
2. Initialize `volume_tv` as a zero-filled float32 array with shape `[3, vrt, mag, hrz]` [S1, unofficial].
3. Initialize momentum parameter $t$ [G].
4. Initialize `rnorms` list to store residual norms [S1, unofficial].
5. Loop for `ii` from 0 to `iterations - 1`:
   a. Compute Lipschitz constant $L = 1 / \text{subsets}$ [S1, unofficial].
   b. Compute gradient term $\nabla f = A^*(A(\text{volume}_t) - \text{projections})$ and its norm via `l2_update` [S1, unofficial].
   c. If norm is non-zero, append it to `rnorms` [S1, unofficial].
   d. If `lmbda > 0`, apply L1/TV proximal update to `volume_t` using `volume`, `L`, and `lmbda` [S1, unofficial]. Note: The source explicitly states TV minimization is not implemented in this version [S1, unofficial].
   e. Else if `bounds` are defined, clip `volume_t` between `bounds[0]` and `bounds[1]` in-place [S1, unofficial].
   f. Else, assign `volume[:] = volume_t[:]` [S1, unofficial].
   g. Update momentum parameter: $t_{\text{old}} = t$; $t = \frac{1 + \sqrt{1 + 4 t^2}}{2}$ [S1, unofficial].
   h. Update extrapolated variable: $\text{volume}_t[:] = \text{volume} + \frac{t_{\text{old}} - 1}{t} (\text{volume} - \text{volume}_{\text{old}})$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fista(projections, volume, geometry, iterations, lmbda=1e-3, bounds=None, subsets=10):
    # Initialize data structures
    volume_old = volume.copy()
    volume_t = volume.copy()
    volume_tv = numpy.zeros((3, *volume.shape), dtype=numpy.float32)
    
    # Momentum parameter (standard initialization)
    t = 1.0
    
    # Residual norms storage
    rnorms = []
    
    for ii in range(iterations):
        # 1. Compute Lipschitz constant
        L = 1.0 / subsets
        
        # 2. Compute gradient term: A*(A(x) - y) and its norm
        forward = geometry.forward(volume_t)
        residual = forward - projections
        gradient = geometry.adjoint(residual)
        norm = numpy.linalg.norm(gradient)
        
        if norm:
            rnorms.append(norm)
            
        # 3. Gradient descent step
        volume_t[:] = volume_t - (1.0 / L) * gradient
        
        # 4. Regularization / Constraints
        if lmbda > 0:
            # Apply L1/TV proximal update
            # Note: TV minimization is explicitly not implemented in the source
            volume[:] = proximal_l1_update(volume_t, lmbda * L)
        elif bounds is not None:
            volume[:] = numpy.clip(volume_t, a_min=bounds[0], a_max=bounds[1])
        else:
            volume[:] = volume_t
            
        # 5. Momentum update
        t_old = t
        t = (1.0 + numpy.sqrt(1.0 + 4.0 * t**2)) / 2.0
        
        # 6. Extrapolation
        volume_t[:] = volume + ((t_old - 1.0) / t) * (volume - volume_old)
        
    return volume

def proximal_l1_update(x, threshold):
    # Standard soft-thresholding proximal operator for L1 norm [G]
    return numpy.sign(x) * numpy.maximum(numpy.abs(x) - threshold, 0.0)
```

**Parameters:**
- `lmbda`: Regularization parameter controlling sparsity threshold. Default: $10^{-3}$ [S1, unofficial].
- `iterations`: Number of optimization steps [S1, unofficial].
- `subsets`: Number of subsets for block coordinate descent. Default: 10 [S1, unofficial].

**Edge Cases and Pitfalls:**
- The source explicitly notes that TV minimization is not implemented in the provided version, so `lmbda` may only affect L1 regularization or be ignored if not implemented [S1, unofficial].
- Boundary conditions for `bounds` must be consistent with the data type of `volume` [S1, unofficial].

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources.
- **Measured Performance:** Performance depends on the geometry and number of subsets [S1, unofficial].
- **Strengths:** Handles constraints via projection, modular with proximal operators [S1, unofficial].
- **Limitations:** Requires tuning of `lmbda` and `subsets`. TV minimization is not implemented in the reference source, limiting its ability to enforce total variation sparsity [S1, unofficial].
- **When to Use:** Suitable for tomographic reconstruction where the problem can be formulated as a composite minimization with a smooth data fidelity term and a non-smooth regularizer [S1, unofficial].
- **When Not to Use:** When TV regularization is critical and not implemented, or when the problem requires a primal-dual approach for better handling of complex constraints [S1, unofficial].

## Background
FISTA is an iterative reconstruction algorithm for solving inverse problems, supporting blocking and subsets [S1, unofficial]. It combines gradient descent with momentum acceleration (Nesterov's acceleration) and handles constraints via projection or proximal operators [S1, unofficial]. The implementation described here is from the `flextomo` project, an open-source tool for tomographic reconstruction [S1, unofficial].

## Sources
[S1] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)

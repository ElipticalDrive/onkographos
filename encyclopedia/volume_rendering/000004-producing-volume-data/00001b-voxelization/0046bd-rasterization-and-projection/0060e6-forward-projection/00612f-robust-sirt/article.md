# Robust SIRT

Also called: Students-T robust SIRT, StudentsT

## Overview
Robust SIRT is an iterative reconstruction method that configures a projector with a `student` flag for robust mode and a `subsets` parameter, then executes the SIRT solver [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** `proj` (projection data), `vol_rec` (initial volume estimate), `geom` (geometry object defining ray paths and voxel grid), `iterations` (number of SIRT steps, $K$) [S1, unofficial].
- **Outputs:** `vol_rec` (reconstructed volume) [S1, unofficial].

**Data Structures:**
The method relies on a projector settings object [S1, unofficial]. Key fields include:
- `subsets`: Integer controlling the number of subsets [S1, unofficial].
- `student`: Boolean flag enabling the robust weighting mode [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
- `subsets`: Set to 10 [S1, unofficial].
- `iterations` ($K$): Number of update steps [S1, unofficial].
- `student`: Set to `True` [S1, unofficial].

**Steps:**
1. Set `projector.settings.subsets = 10` [S1, unofficial].
2. Enable robust mode: `projector.settings.student = True` [S1, unofficial].
3. Call `projector.SIRT(proj, vol_rec, geom, iterations=K)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def robust_sirt(proj, vol_rec, geom, iterations=100):
    # Step 1: Set subset count
    projector_settings = {'subsets': 10}
    # Step 2: Enable robust mode
    projector_settings['student'] = True
    # Step 3: Execute SIRT reconstruction
    # [G] The sources do not provide the internal SIRT update logic,
    # robust weighting formula, or back-projection implementation.
    for k in range(iterations):
        # Standard SIRT iteration:
        # 1. Forward project vol_rec using geom to get simulated projections.
        # 2. Compute residual: proj - simulated_projections.
        # 3. Apply robust weighting based on projector_settings['student'].
        # 4. Back-project weighted residuals using geom.
        # 5. Normalize by ray-voxel intersection counts.
        # 6. Update vol_rec += normalized_back_projection.
        pass
    return vol_rec
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### Component Averaging Method (CAV)
A SIRT variant using a diagonal sparsity scaling matrix to scale updates based on the intersection density of line-of-sight rays [S2, unofficial]. The modified row norm for the weighting is defined as $\|S_M F_{i,*}\|^2_2 = \sum_j s_j F_{i,j}^2$, where $s_j$ is the number of non-zero elements in the $j$-th column of the forward operator $F$ [S2, unofficial]. Weighting matrices: $T$ is the identity matrix ($T_{j,j} = 1$), and $M$ has diagonal elements $M_{i,i} = \|S_M F_{i,*}\|^{-2}_2$ [S2, unofficial].

### Cimmino Method
A SIRT variant where the weighting depends on the number of measurements related to the spray layer [S2, unofficial]. Weighting matrices: $T$ is the identity matrix ($T_{j,j} = 1$), and $M$ has diagonal elements $M_{i,i} = m^{-1} \|F_{i,*}\|^{-2}_2$, where $m$ is the number of measurements and $\|F_{i,*}\|_2$ is the L2-norm of the $i$-th row of $F$ [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)
[S2] Tomographic Reconstruction of Infrared Radiance from Axisymmetric Sprays in a Hot Environment Using Multi-Parameter Regularization, https://doi.org/10.21203/rs.3.rs-10907544/v1, fetched 2026-10-26 (unofficial)

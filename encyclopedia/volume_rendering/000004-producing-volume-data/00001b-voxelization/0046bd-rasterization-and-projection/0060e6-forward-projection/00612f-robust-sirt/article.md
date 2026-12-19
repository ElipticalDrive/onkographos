# Robust SIRT

Also called: Students-T robust SIRT, StudentsT

## Overview
Robust SIRT is an iterative reconstruction method that applies robust weighting during updates to mitigate the influence of outliers [S1, unofficial]. It extends standard SIRT by enabling a `student` flag for robust mode and supports subset processing for memory efficiency [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** `proj` (projection data), `vol_rec` (initial volume estimate), `geom` (geometry object defining ray paths and voxel grid), `iterations` (number of SIRT steps, $K$) [S1, unofficial].
- **Outputs:** `vol_rec` (reconstructed volume) [S1, unofficial].

**Data Structures:**
The method relies on a projector settings object [S1, unofficial]. Key fields include:
- `subsets`: Integer controlling the number of subsets for memory efficiency [S1, unofficial].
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
    # Step 1: Set subset count for memory efficiency
    projector_settings = {'subsets': 10}
    # Step 2: Enable robust mode
    projector_settings['student'] = True
    # Step 3: Execute SIRT reconstruction
    # [G] The projector handles forward projection, residual calculation,
    # robust weighting, back-projection, and normalization internally.
    for k in range(iterations):
        vol_rec = projector.SIRT(proj, vol_rec, geom, projector_settings)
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
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)
[S2] Tomographic Reconstruction of Infrared Radiance from Axisymmetric Sprays in a Hot Environment Using Multi-Parameter Regularization, https://doi.org/10.21203/rs.3.rs-10907544/v1, fetched 2026-10-26 (unofficial)

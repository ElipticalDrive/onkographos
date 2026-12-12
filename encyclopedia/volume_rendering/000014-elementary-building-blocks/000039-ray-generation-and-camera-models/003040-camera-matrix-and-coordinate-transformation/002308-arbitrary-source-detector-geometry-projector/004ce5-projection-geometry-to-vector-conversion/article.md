# Projection Geometry to Vector Conversion


## Overview
This method converts a dictionary-based projection geometry specification into a compact 12-element vector array for each projection angle, supporting both cone and parallel3D beam geometries [S1, unofficial]. It explicitly parameterizes the source position, detector center, and detector basis vectors for arbitrary angles, distinguishing it from sibling methods like [t-beam projectors](3067-t-beam-projectors.md), [TIGRE Geometry Setup](5605-tigre-geometry-setup.md), and [ConeBeamGeometry](12312-conebeamgeometry.md) that rely on fixed geometric assumptions or complex class hierarchies [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A dictionary `proj_geom` containing `type` ('cone' or 'parallel3d'), `ProjectionAngles` (array), `DistanceOriginSource` ($D_{OS}$), `DistanceOriginDetector` ($D_{OD}$), `DetectorSpacingX` ($D_{DX}$), `DetectorSpacingY` ($D_{DY}$), `DetectorRowCount`, and `DetectorColCount` [S1, unofficial].
*   **Output:** A dictionary with keys `type`, `DetectorRowCount`, `DetectorColCount`, `Vectors` (NumPy array of shape `(nangles, 12)`), `DetectorSpacingY`, and `DetectorSpacingX` [S1, unofficial].

**Data Structures:**
The `Vectors` array stores 12 floats per angle in the order: Source Position $S = (S_x, S_y, S_z)$, Detector Center $D = (D_x, D_y, D_z)$, Detector X-axis Basis $U = (U_x, U_y, U_z)$, and Detector Y-axis Basis $V = (V_x, V_y, V_z)$ [S1, unofficial].

**Steps:**
1. Initialize `Vectors` of shape `(len(ProjectionAngles), 12)`.
2. For each angle index $i$ and angle $\theta$ in `ProjectionAngles`:
   a. If `type` is `'cone'`:
      i. Compute Source Position: $S = (\sin(\theta) D_{OS}, -\cos(\theta) D_{OS}, 0)$ [S1, unofficial].
      ii. Compute Detector Center: $D = (-\sin(\theta) D_{OD}, \cos(\theta) D_{OD}, 0)$ [S1, unofficial].
      iii. Compute Detector X-basis: $U = (\cos(\theta) D_{DX}, \sin(\theta) D_{DX}, 0)$ [S1, unofficial].
      iv. Compute Detector Y-basis: $V = (0, 0, D_{DY})$ [S1, unofficial].
   b. If `type` is `'parallel3d'`:
      i. Compute Ray Direction: $R = (\sin(\theta), -\cos(\theta), 0)$ [S1, unofficial].
      ii. Compute Detector Center: $D = (0, 0, 0)$ [S1, unofficial].
      iii. Compute Detector X-basis: $U = (\cos(\theta) D_{DX}, \sin(\theta) D_{DX}, 0)$ [S1, unofficial].
      iv. Compute Detector Y-basis: $V = (0, 0, D_{DY})$ [S1, unofficial].
   c. Store results in `Vectors[i, :]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math

def projection_geometry_to_vector(proj_geom):
    angles = proj_geom['ProjectionAngles']
    n_angles = len(angles)
    vectors = np.zeros((n_angles, 12))
    
    type_geom = proj_geom['type']
    d_os = proj_geom['DistanceOriginSource']
    d_od = proj_geom['DistanceOriginDetector']
    d_dx = proj_geom['DetectorSpacingX']
    d_dy = proj_geom['DetectorSpacingY']
    
    for i, theta in enumerate(angles):
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        
        if type_geom == 'cone':
            vectors[i, 0] = sin_t * d_os
            vectors[i, 1] = -cos_t * d_os
            vectors[i, 2] = 0.0
            vectors[i, 3] = -sin_t * d_od
            vectors[i, 4] = cos_t * d_od
            vectors[i, 5] = 0.0
            vectors[i, 6] = cos_t * d_dx
            vectors[i, 7] = sin_t * d_dx
            vectors[i, 8] = 0.0
            vectors[i, 9] = 0.0
            vectors[i, 10] = 0.0
            vectors[i, 11] = d_dy
        elif type_geom == 'parallel3d':
            vectors[i, 0] = sin_t
            vectors[i, 1] = -cos_t
            vectors[i, 2] = 0.0
            vectors[i, 3] = 0.0
            vectors[i, 4] = 0.0
            vectors[i, 5] = 0.0
            vectors[i, 6] = cos_t * d_dx
            vectors[i, 7] = sin_t * d_dx
            vectors[i, 8] = 0.0
            vectors[i, 9] = 0.0
            vectors[i, 10] = 0.0
            vectors[i, 11] = d_dy
        else:
            raise ValueError(f"Unsupported geometry type: {type_geom}")
            
    return {
        'type': type_geom,
        'DetectorRowCount': proj_geom['DetectorRowCount'],
        'DetectorColCount': proj_geom['DetectorColCount'],
        'Vectors': vectors,
        'DetectorSpacingY': d_dy,
        'DetectorSpacingX': d_dx
    }
```

**Edge Cases and Pitfalls:**
*   Parallel geometry stores the ray direction in the first three slots instead of a physical source point; downstream code must interpret these values accordingly [S1, unofficial].
*   The method assumes angles are provided in radians, consistent with standard mathematical trigonometric functions [G].
*   Degenerate detector bounds (e.g., zero height) are not handled by this conversion step itself but may cause issues in downstream reconstruction kernels [G].

## Subtopics

### Optimal Projection Crop Calculation
This variant calculates the bounding box of the object's projection for a subset of angles to optimize memory usage during reconstruction [S2, unofficial]. It selects specific angles: if `is_simple_parallel_tomo` is true, it computes indices for angles at multiples of 45 degrees using `projs_per_45 = self.args.number / self.args.overall_angle * np.pi / 4`, `stop = 4 if self.args.overall_angle <= np.pi else 8`, and `indices = projs_per_45 * np.arange(1, stop, 2)`; otherwise it uses all angles via `indices = list(range(self.args.number))` [S2, unofficial]. For each selected angle `i`, it computes `extrema_0 = self._compute_one_parameter(region[0], i)` and `extrema_1 = self._compute_one_parameter(region[1], i)`, appending both to `extrema` [S2, unofficial]. It then computes bounds via `minima = np.min(extrema, axis=0)` and `maxima = np.max(extrema, axis=0)` [S2, unofficial]. If `maxima[-1] == minima[2]`, it sets `maxima[-1] += 1` to prevent zero height [S2, unofficial]. Finally, it returns `tuple(minima[::2]) + tuple(maxima[1::2])` [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Explicit parameterization of source position, detector center, and basis vectors for arbitrary angles; supports both cone and parallel3D beam geometries [S1, unofficial].
*   **Limitations:** Not given in the sources.

## Background
This method originates from the `ShapeFromProjections` library, which focuses on differentiable tomography and shape reconstruction from projections [S1, unofficial]. It is used to standardize geometry specification for downstream projection and backprojection kernels [S1, unofficial].

## Sources
[S1] jakeoung/ShapeFromProjections, https://github.com/jakeoung/ShapeFromProjections, fetched 2026-10-26 (unofficial)
[S2] ufo-kit/tofu, https://github.com/ufo-kit/tofu, fetched 2026-10-26 (unofficial)

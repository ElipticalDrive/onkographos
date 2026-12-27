# NPR Gabor Noise
Also called: Gabor Noise for NPR
## Overview
NPR Gabor Noise is a variant of Gabor noise designed for coherent stylization in non-photorealistic rendering (NPR) [S1, S2]. It preserves the 2D aspect of the noise and the 3D motion of the scene by defining noise parameters in 2D screen space and point distribution in 3D object space [S1, S2]. It builds on [Gabor Noise Surface Filtering](16556-gabor-noise-surface-filtering.md) [G].
## How it works
**Inputs and Outputs:**
- Input: 3D point coordinates in object space, camera parameters, and noise parameters defined in 2D screen space [S1, S2].
- Output: A scalar noise value at the given 3D point.

**Data Structures:**
Not given in the sources. [G]

**Steps:**
1. Define noise parameters in 2D screen space [S1, S2].
2. Define the point distribution in 3D object space [S1, S2].
3. For a given 3D point in object space, map it to 2D screen space coordinates using the camera's view and projection matrices [G].
4. Evaluate the Gabor noise function using the screen-space coordinates and the screen-space noise parameters [G].
5. Return the resulting noise value.

**Formulas:**
Not given in the sources. [G]

**Parameters:**
Noise parameters are defined in 2D screen space [S1, S2]. Point distribution is defined in 3D object space [S1, S2]. Typical values are not given in the sources. [G]

**Edge cases and pitfalls:**
Precision, boundaries, and degenerate input are not given in the sources. [G]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mat_vec_mul(M, v):
    return [sum(M[i][j] * v[j] for j in range(4)) for i in range(4)]

def evaluate_npr_gabor_noise(point_3d, view_matrix, projection_matrix, screen_noise_params):
    # point_3d: list [x, y, z] in object space
    # view_matrix, projection_matrix: 4x4 lists of lists
    # screen_noise_params: container with parameters defined in 2D screen space
    point_4d = [point_3d[0], point_3d[1], point_3d[2], 1.0]
    clip_space = mat_vec_mul(projection_matrix, mat_vec_mul(view_matrix, point_4d))
    if clip_space[3] == 0.0:
        return 0.0
    ndc_x = clip_space[0] / clip_space[3]
    ndc_y = clip_space[1] / clip_space[3]
    screen_u = (ndc_x + 1.0) / 2.0
    screen_v = (ndc_y + 1.0) / 2.0
    # Evaluate Gabor noise using screen coordinates and parameters;
    # the exact evaluation formula is defined in the parent article [Gabor Noise Surface Filtering](16556-gabor-noise-surface-filtering.md) [G]
    return 0.0
```
## Subtopics
## Operating characteristics
**Time and memory complexity:**
Not given in the sources. [G]
**Measured performance:**
Not given in the sources. [G]
**Scaling:**
Not given in the sources. [G]
**Strengths and limitations:**
- Strengths: Preserves the 2D aspect of the noise and the 3D motion of the scene [S1, S2].
- Limitations: Not given in the sources. [G]
**When to use it and when not:**
- Use for coherent stylization in NPR where screen-space consistency is desired despite 3D motion [S1, S2].
- When not to use: Not given in the sources. [G]
## Background
**Origin:**
Presented by Benard et al. [BLV∗ 10] [S2].
**History and development:**
It is a variant of Gabor noise for coherent stylization in non-photorealistic rendering (NPR) [S1, S2].
**Where it is used:**
Non-photorealistic rendering (NPR) [S1, S2].
## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] PDF A Survey of Procedural Noise Functions, https://www.cs.umd.edu/~zwicker/publications/SurveyProceduralNoise-CGF10.pdf, fetched 2026-10-27

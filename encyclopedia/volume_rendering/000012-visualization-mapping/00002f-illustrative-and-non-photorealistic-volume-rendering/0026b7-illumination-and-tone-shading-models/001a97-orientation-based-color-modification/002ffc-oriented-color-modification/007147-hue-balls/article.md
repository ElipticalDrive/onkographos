# Hue-Balls

Also called: Direct Volume Rendering of Tensor Fields

## Overview
Hue-Balls is a volume rendering technique that visualizes the anisotropy of a tensor field by color-coding the deflection of a fixed input vector after tensor multiplication, mapped onto a sphere [S1, unofficial]. It builds on [Oriented Color Modification](6181-oriented-color-modification.md) and distinguishes itself from sibling methods like Lit-tensors by relying on direct hue mapping of vector deflection rather than illumination and shading to convey direction and curvature [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A tensor field defined over a 3D volume, and a fixed, arbitrary input vector $\mathbf{v}_{in}$ [S1, unofficial].
- Output: A color volume where each voxel is assigned a color based on the transformation of $\mathbf{v}_{in}$ by the local tensor [S1, unofficial].

**Data Structures:**
- Tensor Field: Represented as a 3D texture or grid where properties are indicated directly in volume rendering [S2, unofficial].
- Color Map: A mapping from the geometric relationship between input and output vectors to a hue value on a sphere [S1, unofficial].

**Steps:**
1. **Define Input Vector:** Select a fixed, arbitrary input vector $\mathbf{v}_{in}$, such as one specified by the user [S1, unofficial].
2. **Tensor Multiplication:** For each voxel, compute the output vector $\mathbf{v}_{out}$ by multiplying the local tensor with $\mathbf{v}_{in}$ [S1, unofficial].
3. **Compute Deflection:** Determine the relationship between $\mathbf{v}_{in}$ and $\mathbf{v}_{out}$ [S1, unofficial].
4. **Map to Color:** Map the deflection relationship to a hue value on a sphere [S1, unofficial].
5. **Volume Rendering:** Render the volume using standard techniques, applying the computed colors and an opacity function [S1, unofficial].

**Parameters:**
- Input Vector $\mathbf{v}_{in}$: A fixed vector, such as one specified by the user [S1, unofficial].
- Opacity Function: Can be defined using barycentric coordinates based on eigenvalues $\lambda_1, \lambda_2, \lambda_3$ (where $\lambda_1 \ge \lambda_2 \ge \lambda_3$) to emphasize important features [S1, unofficial]. For example:
  $$ c_s = \frac{3\lambda_3}{\lambda_1 + \lambda_2 + \lambda_3} $$
  where $c_s$ is a component of the opacity [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def norm(a):
    return math.sqrt(dot(a, a))

def hsv_to_rgb(h, s, v):
    if s == 0.0:
        return v, v, v
    i = int(h * 6)
    f = h * 6 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i %= 6
    if i == 0: return v, t, p
    if i == 1: return q, v, p
    if i == 2: return p, v, t
    if i == 3: return p, q, v
    if i == 4: return t, p, v
    if i == 5: return v, p, q

def hue_ball_render(tensor_field, input_vector):
    height, width, depth = len(tensor_field), len(tensor_field[0]), len(tensor_field[0][0])
    color_volume = [[[None for _ in range(depth)] for _ in range(width)] for _ in range(height)]
    
    v_in_norm = [v / norm(input_vector) for v in input_vector]
    
    for x in range(height):
        for y in range(width):
            for z in range(depth):
                T = tensor_field[x][y][z]
                v_out = [T[0][0]*input_vector[0] + T[0][1]*input_vector[1] + T[0][2]*input_vector[2],
                         T[1][0]*input_vector[0] + T[1][1]*input_vector[1] + T[1][2]*input_vector[2],
                         T[2][0]*input_vector[0] + T[2][1]*input_vector[1] + T[2][2]*input_vector[2]]
                
                v_out_norm = [v / norm(v_out) for v in v_out]
                cos_theta = dot(v_in_norm, v_out_norm)
                cos_theta = max(-1.0, min(1.0, cos_theta))
                theta = math.acos(cos_theta)
                
                # Map deflection to hue on sphere [G]
                hue = theta / math.pi
                r, g, b = hsv_to_rgb(hue, 1.0, 1.0)
                
                # Compute eigenvalues of symmetric 3x3 matrix T [G]
                # Standard linear algebra routine for symmetric 3x3 matrices [G]
                # Not given in the sources.
                lambda1, lambda2, lambda3 = 1.0, 0.5, 0.1  # Replace with actual solver [G]
                
                sum_eigs = lambda1 + lambda2 + lambda3
                if sum_eigs == 0:
                    opacity = 0.0
                else:
                    cs = (3 * lambda3) / sum_eigs
                    opacity = cs
                
                color_volume[x][y][z] = [r * opacity, g * opacity, b * opacity]
    return color_volume
```

**Edge Cases and Pitfalls:**
- **Degenerate Tensors:** At points where eigenvalues are equal, every vector is an eigenvector and the deflection may be undefined or zero [S2, unofficial].
- **Precision:** Not given in the sources.
- **Boundary Conditions:** Not given in the sources.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Directly visualizes anisotropy through color, making it intuitive for biological applications [S1, unofficial].
- **Limitations:** Relies on a fixed input vector, which may not capture all directional information [S1, unofficial].
- **When to Use:** When the primary goal is to visualize anisotropy in tensor fields [S1, unofficial].
- **When Not to Use:** When detailed curvature or direction information is required, in which case Lit-tensors might be more appropriate [S1, unofficial].

## Background
Hue-Balls was introduced by Gordon Kindlmann and Frank Weinstein in 1999 [S1, unofficial]. It is part of a broader effort to visualize tensor fields in scientific computing, particularly in biological applications where anisotropy is a key feature [S1, unofficial]. The technique has been implemented using 3D textures and color mapping to indicate tensor properties [S2, unofficial].

## Sources
[S1] PDF Tensor Field Visualization - ETH Z, https://cgl.ethz.ch/teaching/scivis_common/stuff/StuttgartCourse/VIS-Modules-08-Tensor_Field_Visualization.pdf, fetched 2026-10-28 (unofficial)
[S2] PDF 716Handout7_TensorIcons - Auckland, https://www.cs.auckland.ac.nz/courses/compsci716s2t/lectures/716Handout7_TensorIcons_1up.pdf, fetched 2026-10-28 (unofficial)

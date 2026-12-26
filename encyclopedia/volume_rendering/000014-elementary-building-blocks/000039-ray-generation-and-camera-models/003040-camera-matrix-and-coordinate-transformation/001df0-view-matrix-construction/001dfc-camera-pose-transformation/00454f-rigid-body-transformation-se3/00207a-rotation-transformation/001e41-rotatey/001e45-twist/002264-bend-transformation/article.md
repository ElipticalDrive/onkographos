# Bend Transformation
## Overview
The Bend Transformation bends 3D space along the X-axis around the Y-axis [S1, unofficial].
## How it works
**Inputs:**
- `p`: Input 3D coordinate vector $(x, y, z)$.
- `k`: Bend strength parameter (scalar).

**Outputs:**
- `p'`: Transformed 3D coordinate vector $(x', y', z')$.

**Data Structures:**
- `Vec3`: A 3D vector type with components `x`, `y`, `z` of type `float`.

**Steps:**
1. Calculate the rotation angle based on the X-coordinate and the bend strength:
   $$ \theta = k \cdot p.x $$
2. Compute the sine and cosine of the angle:
   $$ c = \cos(\theta) $$
   $$ s = \sin(\theta) $$
3. Apply the rotation in the XY plane. The Z-coordinate remains unchanged:
   $$ p'.x = c \cdot p.x - s \cdot p.y $$
   $$ p'.y = s \cdot p.x + c \cdot p.y $$
   $$ p'.z = p.z $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x: float, y: float, z: float):
        self.x = x
        self.y = y
        self.z = z

def bend_transformation(p: Vec3, k: float) -> Vec3:
    angle = k * p.x
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    new_x = cos_a * p.x - sin_a * p.y
    new_y = sin_a * p.x + cos_a * p.y
    new_z = p.z
    return Vec3(new_x, new_y, new_z)
```

**Parameters:**
- `k`: Bend strength. Not given in the sources.

**Edge Cases and Pitfalls:**
- Not given in the sources.
## Subtopics

### [XYZ Transform](18419-xyz-transform.md)
The XYZ Transform is a module that modifies 3D coordinate space before it reaches a 3D Mask, enabling spatial operations such as moving, rotating, repeating, folding, wrapping, bending, twisting, or distorting (via noise or sine functions) the input coordinates. It sets itself apart from sibling methods by acting as a general-purpose coordinate modifier that feeds into specific shape definitions (Masks), allowing a single shape definition to produce complex, repeated, or distorted instances without altering the underlying distance field logic.

## Operating characteristics
Not given in the sources.
## Background
Not given in the sources.
## Sources
[S1] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)

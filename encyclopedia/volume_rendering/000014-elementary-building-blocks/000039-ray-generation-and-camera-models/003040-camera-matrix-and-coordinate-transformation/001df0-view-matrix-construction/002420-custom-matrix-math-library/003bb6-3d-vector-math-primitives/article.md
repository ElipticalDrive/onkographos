# 3D Vector Math Primitives

Also called: Geometric Utilities, Vector3d Operations

## Overview
This article describes a `Vector3d` class providing component-wise arithmetic, dot product, normalization, rotation, and element-wise min/max operations for 3D vectors [S1, unofficial]. It serves as a lightweight mathematical foundation for geometry processing and ray marching without external dependencies [S1, unofficial].

## How it works
**Inputs and Outputs:**
The structure stores three floating-point components `x`, `y`, `z` [S1, unofficial]. Operations accept `Vector3d` instances and scalars, returning new `Vector3d` instances or scalar values [S1, unofficial].

**Data Structures:**
`Vector3d` contains fields `x`, `y`, `z` of floating-point type [S1, unofficial].

**Numbered Steps & Formulas:**
1. **Addition/Subtraction:** Vector-vector addition/subtraction is component-wise [S1, unofficial]. Vector-scalar addition/subtraction adds or subtracts the scalar to all components [S1, unofficial]. Unary negation inverts all components [S1, unofficial].
2. **Multiplication/Division:** Component-wise multiplication `operator*(Vector3d v)` returns $(x \cdot v.x, y \cdot v.y, z \cdot v.z)$ [S1, unofficial]. Component-wise division `operator/(Vector3d& v)` returns $(x / v.x, y / v.y, z / v.z)$ [S1, unofficial].
3. **Modular Arithmetic:** `operator%(float A)` applies the modulo operation to each component [S1, unofficial].
4. **Dot Product:** `Dot(A)` computes $x \cdot A.x + y \cdot A.y + z \cdot A.z$ [S1, unofficial].
5. **Length and Normalization:** `Length()` computes the Euclidean norm $\sqrt{x^2 + y^2 + z^2}$ [S1, unofficial]. `Normalize()` returns the unit vector $\frac{v}{|v|}$ [S1, unofficial].
6. **Rotation:** Rotations occur around the X, Y, or Z axis [S1, unofficial]. Angles convert from degrees to radians via `theta /= DEG_TO_RAD` [S1, unofficial]. The X-axis rotation applies:
   $$
   \begin{aligned}
   y' &= \cos(\theta)y - \sin(\theta)z \\
   z' &= \sin(\theta)y + \cos(\theta)z
   \end{aligned}
   $$
   [S1, unofficial]. Y and Z rotation formulas are not explicitly provided in the source but function signatures `rotate_y` and `rotate_z` exist [S1, unofficial].
7. **Element-wise Min/Max:** `Max(v, a)` returns a vector where each component is $\max(v_i, a)$ [S1, unofficial]. `Min(v, a)` returns $\min(v_i, a)$ per component [S1, unofficial].

**Parameters:**
The degree-to-radian conversion factor `DEG_TO_RAD` equals $\pi / 180$ [G].

**Edge Cases and Pitfalls:**
Normalizing a zero-length vector causes division by zero; the implementation returns a zero vector as a guard [G]. Component-wise division by a vector containing zero components requires explicit handling or will raise a runtime error [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vector3d:
    def __init__(self, x: float, y: float, z: float):
        self.x = x
        self.y = y
        self.z = z

    def __add__(self, other):
        if isinstance(other, Vector3d):
            return Vector3d(self.x + other.x, self.y + other.y, self.z + other.z)
        elif isinstance(other, (int, float)):
            return Vector3d(self.x + other, self.y + other, self.z + other)
        return NotImplemented

    def __sub__(self, other):
        if isinstance(other, Vector3d):
            return Vector3d(self.x - other.x, self.y - other.y, self.z - other.z)
        elif isinstance(other, (int, float)):
            return Vector3d(self.x - other, self.y - other, self.z - other)
        return NotImplemented

    def __neg__(self):
        return Vector3d(-self.x, -self.y, -self.z)

    def __mul__(self, other):
        if isinstance(other, Vector3d):
            return Vector3d(self.x * other.x, self.y * other.y, self.z * other.z)
        return NotImplemented

    def __truediv__(self, other):
        if isinstance(other, Vector3d):
            return Vector3d(self.x / other.x, self.y / other.y, self.z / other.z)
        return NotImplemented

    def __mod__(self, other):
        if isinstance(other, (int, float)):
            return Vector3d(
                math.fmod(self.x, other),
                math.fmod(self.y, other),
                math.fmod(self.z, other)
            )
        return NotImplemented

    def dot(self, other: 'Vector3d') -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def length(self) -> float:
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)

    def normalize(self) -> 'Vector3d':
        l = self.length()
        if l == 0.0:
            return Vector3d(0.0, 0.0, 0.0)
        return Vector3d(self.x / l, self.y / l, self.z / l)

    def rotate_x(self, ang_deg: float) -> 'Vector3d':
        theta = ang_deg / (math.pi / 180.0)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        new_y = cos_t * self.y - sin_t * self.z
        new_z = sin_t * self.y + cos_t * self.z
        return Vector3d(self.x, new_y, new_z)

    # rotate_y and rotate_z signatures exist in source but formulas not provided [S1, unofficial]

    @staticmethod
    def max_component(v: 'Vector3d', a: float) -> 'Vector3d':
        return Vector3d(
            v.x if v.x > a else a,
            v.y if v.y > a else a,
            v.z if v.z > a else a
        )

    @staticmethod
    def min_component(v: 'Vector3d', a: float) -> 'Vector3d':
        return Vector3d(
            v.x if v.x < a else a,
            v.y if v.y < a else a,
            v.z if v.z < a else a
        )
```

## Subtopics

### [3D Vector Math Utilities](24678-3d-vector-math-utilities.md)
Defines a `vec3` data structure and associated component-wise arithmetic, rotation, and modular operations for 3D vector manipulation in ray marching and volume rendering. It provides CUDA-compatible execution and flexible memory access via anonymous union members.

## Operating characteristics
Time and memory complexity are $O(1)$ per operation by definition of fixed-size arithmetic [G]. Measured performance, scaling behavior, strengths, limitations, and precision characteristics are Not given in the sources.

## Background
Origin, history, development, and specific application environments are Not given in the sources.

## Sources
[S1] JamesRicher/TerminalSignedDistanceFieldRenderer, https://github.com/JamesRicher/TerminalSignedDistanceFieldRenderer, fetched 2026-10-27 (unofficial)

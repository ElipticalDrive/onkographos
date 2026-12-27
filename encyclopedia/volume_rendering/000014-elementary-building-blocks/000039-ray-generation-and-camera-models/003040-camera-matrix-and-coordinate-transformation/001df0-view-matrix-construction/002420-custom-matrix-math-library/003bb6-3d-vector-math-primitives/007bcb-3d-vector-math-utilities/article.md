# 3D Vector Math Utilities

Also called: ray::vec3, vec3

## Overview
Defines a `vec3` data structure and associated component-wise arithmetic, rotation, and modular operations for 3D vector manipulation in ray marching and volume rendering [S1, unofficial]. It provides CUDA-compatible execution and flexible memory access via anonymous union members [S1, unofficial].

## How it works
**Inputs and Outputs:** All functions operate on `vec3` instances and return `vec3` or `float` results [S1, unofficial].

**Data Structures:** The `vec3` struct uses a union to allow flexible memory access patterns while maintaining a contiguous 12-byte layout (3 × `float`) [S1, unofficial].
*   **Layout:**
    *   `x`, `y`, `z`: Individual float components [S1, unofficial].
    *   `v[3]`: Array access for iteration [S1, unofficial].
    *   `r`, `g`, `b`: Color channel access [S1, unofficial].
*   **Initialization:** Default constructor sets all components to 0 [S1, unofficial]. Parameterized constructor accepts `_x`, `_y`, `_z` [S1, unofficial].
*   **Execution Context:** Marked `__device__ __host__` for dual compilation on CPU and GPU [S1, unofficial].

**Operations:**

1.  **Component-wise Multiplication (`step`):**
    Multiplies corresponding components of two vectors [S1, unofficial].
    $$ \text{result} = (v_1.x \cdot v_2.x, \ v_1.y \cdot v_2.y, \ v_1.z \cdot v_2.z) $$

2.  **Axis-Aligned Rotation:**
    Rotates the vector around a specific axis by an angle $\theta$ using computed `cos`/`sin` values applied to the two affected axes [S1, unofficial].
    *   **Axis 0 (X-axis):** Affects $y$ and $z$ [S1, unofficial].
    *   **Axis 1 (Y-axis):** Affects $x$ and $z$ with sign pattern $(c \cdot x + s \cdot z, \ y, \ -s \cdot x + c \cdot z)$ [S1, unofficial].
    *   **Axis 2 (Z-axis):** Affects $x$ and $y$ [S1, unofficial].

3.  **Modulo Operation:**
    Computes the remainder of division by a scalar, handling negative values correctly via floor [S1, unofficial].
    $$ \text{result}_i = p_i - \text{scalar} \cdot \lfloor p_i / \text{scalar} \rfloor $$
    Where $i \in \{x, y, z\}$.

4.  **Fract Operation:**
    Returns the fractional part of each component [S1, unofficial].
    $$ \text{result}_i = p_i - \lfloor p_i \rfloor $$

**Parameters:** Not given in the sources.

**Edge cases and pitfalls:** Precision issues may arise with very large coordinates in modulo operations due to floating-point representation limits [G]. Division by zero in modulo or fract operations must be guarded against [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class vec3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = x
        self.y = y
        self.z = z
        # Union aliases: self.v[0]=x, self.v[1]=y, self.v[2]=z
        # Union aliases: self.r=x, self.g=y, self.b=z

    def step(self, other):
        """Component-wise multiplication."""
        return vec3(
            self.x * other.x,
            self.y * other.y,
            self.z * other.z
        )

    def rotate(self, axis, angle):
        """Rotate around axis 0(X), 1(Y), or 2(Z)."""
        c = math.cos(angle)
        s = math.sin(angle)
        
        if axis == 0: # Rotate around X (affects y, z)
            y_new = self.y * c - self.z * s
            z_new = self.y * s + self.z * c
            return vec3(self.x, y_new, z_new)
        elif axis == 1: # Rotate around Y (affects x, z)
            x_new = self.x * c + self.z * s
            z_new = -self.x * s + self.z * c
            return vec3(x_new, self.y, z_new)
        elif axis == 2: # Rotate around Z (affects x, y)
            x_new = self.x * c - self.y * s
            y_new = self.x * s + self.y * c
            return vec3(x_new, y_new, self.z)
        else:
            raise ValueError("Axis must be 0, 1, or 2")

    def modulo(self, scalar):
        """Component-wise modulo with floor division."""
        if scalar == 0:
            raise ValueError("Scalar cannot be zero")
        return vec3(
            self.x - scalar * math.floor(self.x / scalar),
            self.y - scalar * math.floor(self.y / scalar),
            self.z - scalar * math.floor(self.z / scalar)
        )

    def fract(self):
        """Component-wise fractional part."""
        return vec3(
            self.x - math.floor(self.x),
            self.y - math.floor(self.y),
            self.z - math.floor(self.z)
        )
```

## Operating characteristics
*   **Time Complexity:** $O(1)$ for all operations [G].
*   **Memory Complexity:** $O(1)$ per vector instance (12 bytes) [S1, unofficial].
*   **Performance:** Optimized for CUDA `__device__` execution [S1, unofficial]. The union layout allows the compiler to optimize memory access patterns depending on whether the vector is used as a geometric point or a color value [S1, unofficial].
*   **Limitations:** Precision issues may arise with very large coordinates in modulo operations due to floating-point representation limits [G].

## Background
Defined in the `ray` namespace of the referenced repository [S1, unofficial]. It provides low-level vector arithmetic required for higher-level ray generation and transformation logic [G].

## Sources
[S1] TheOneAndOnlyZestro/RaymarchingRenderer, https://github.com/TheOneAndOnlyZestro/RaymarchingRenderer, fetched 2026-11-03 (unofficial)

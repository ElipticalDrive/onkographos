# Translation Transformation


## Overview
A geometric transformation that moves a shape by a given vector [S1, unofficial]. It solves the problem of repositioning objects in 3D space without altering their orientation or scale [G]. Unlike [Rotation Transformation](2279-rotation-transformation.md), which changes orientation, translation only affects position [G]. It differs from [Coordinate Translation](2281-translation-transformation.md) by operating on matrix algebra within the homogeneous coordinate system rather than directly manipulating coordinate data frames [G].

## How it works
**Inputs and Outputs:**
*   Input: A point $p = [x, y, z]^T$ and a translation vector $t = [t_x, t_y, t_z]^T$ [G].
*   Output: The translated point $p' = [x', y', z']^T$ [G].

**Data Structures:**
The transformation is represented by a $4 \times 4$ homogeneous matrix $T$ [G].
$$
T = \begin{bmatrix}
1 & 0 & 0 & t_x \\
0 & 1 & 0 & t_y \\
0 & 0 & 1 & t_z \\
0 & 0 & 0 & 1
\end{bmatrix}
$$
The input point $p$ is embedded as a homogeneous vector $p_h = [x, y, z, 1]^T$ [G].

**Steps:**
1.  Embed the 3D point $p$ into homogeneous coordinates: $p_h = [x, y, z, 1]^T$ [G].
2.  Construct the translation matrix $T$ using the vector $t$ [G].
3.  Compute the product $p'_h = T p_h$ [G].
4.  Extract the first three components of $p'_h$ to obtain $p'$ [G].

**Formulas:**
The transformation is defined as:
$$
p' = p + t
$$
In homogeneous coordinates:
$$
\begin{bmatrix} x' \\ y' \\ z' \\ 1 \end{bmatrix} = \begin{bmatrix}
1 & 0 & 0 & t_x \\
0 & 1 & 0 & t_y \\
0 & 0 & 1 & t_z \\
0 & 0 & 0 & 1
\end{bmatrix} \begin{bmatrix} x \\ y \\ z \\ 1 \end{bmatrix} = \begin{bmatrix} x + t_x \\ y + t_y \\ z + t_z \\ 1 \end{bmatrix}
$$
Where $x' = x + t_x$, $y' = y + t_y$, and $z' = z + t_z$ [G]. Source [S1, unofficial] notes a subtraction step, but this contradicts the standard homogeneous transformation and the provided code which uses addition; the standard additive form is used here [G].

**Parameters:**
*   $t$: The translation vector [G].

**Edge Cases and Pitfalls:**
*   **Vector vs. Point:** Vectors (directions) have a $w$ component of 0 [G]. Translating a vector results in no change, as $t$ is multiplied by 0 [G]. Ensure points are embedded with $w=1$ [G].
*   **Precision:** Floating-point errors may accumulate in repeated translations [G]. Use double precision for critical path calculations if necessary [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def translate_point(point: list[float], translation: list[float]) -> list[float]:
    """
    Translates a 3D point by a given 3D vector.
    
    Args:
        point: A list of 3 floats [x, y, z].
        translation: A list of 3 floats [tx, ty, tz].
        
    Returns:
        A list of 3 floats [x', y', z'] representing the translated point.
    """
    x, y, z = point
    tx, ty, tz = translation
    
    # Homogeneous transformation: p' = p + t
    x_prime = x + tx
    y_prime = y + ty
    z_prime = z + tz
    
    return [x_prime, y_prime, z_prime]
```

## Subtopics

### [Translation Matrix Construction](2873-translation-matrix-construction.md)
Constructs a $4 \times 4$ homogeneous transformation matrix that represents a pure translation by a given 4D vector. It solves the problem of embedding a 3D displacement vector into a 4x4 linear algebra structure compatible with standard graphics pipelines, allowing translation to be composed with other affine transformations via matrix multiplication [G]. It differs from [Coordinate Translation](2281-translation-transformation.md) by operating on matrix algebra rather than directly manipulating coordinate data frames [G].

### Pinch Translation
A translation technique where the user assumes a pinch posture with the dominant hand [S2]. Moving the hand in any direction moves the model the same distance in that direction [S2]. A 'scrub' gesture translates the model towards or away from the user along the vector defined by the index finger [S2]. Steps: 1. User enters pinch posture with dominant hand [S2]. 2. Moving the hand translates the model in the same direction [S2]. 3. To translate towards/away from the user, user performs a 'scrub' gesture; direction determines translation along the index finger vector [S2]. 4. Translation stops when the hand leaves the pinch posture and is not scrubbing [S2]. 5. If the non-dominant hand's index finger is in a curl posture, translation freezes (clutching mechanism) [S2]. Pitfalls: Entering or exiting the pinch posture can cause unwanted translations [S2]. This is handled by a clutching mechanism that freezes the model when the non-dominant hand's index finger is curled [S2].

## Operating characteristics
**Time and Memory Complexity:**
*   Time: $O(1)$ for point translation [G]. $O(1)$ for matrix construction [G].
*   Memory: $O(1)$ for point storage [G]. 16 floats for the matrix [G].

**Measured Performance:**
Not given in the sources.

**Scaling:**
Linear scaling with the number of points [G]. Independent of scene complexity [G].

**Strengths and Limitations:**
*   Strengths: Simple, computationally inexpensive, preserves shape and orientation [G].
*   Limitations: Cannot change orientation or scale [G].

**When to use it and when not:**
Use for repositioning objects in world space [G]. Do not use for changing object orientation (use Rotation) or size (use Scale) [G].

## Background
Origin: Not given in the sources.
History: Not given in the sources.
Usage: Not given in the sources.

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] Multi-finger gestural interaction with 3d volumetric displays, https://doi.org/10.1145/1029632.1029644, fetched 2026-10-28

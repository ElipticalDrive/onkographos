# Translation Transformation

Also called: Translation, Shift, Displacement

## Overview
A geometric transformation that moves a shape or coordinate system by a given vector [S1, unofficial]. It solves the problem of repositioning objects in 3D space without altering their orientation or scale. Unlike [Rotation Transformation](2279-rotation-transformation.md), which changes orientation, translation strictly alters position. It differs from [Coordinate Translation](2281-translation-transformation.md) by operating on matrix algebra within the homogeneous coordinate framework rather than directly manipulating coordinate data frames [G].

## How it works
**Inputs and Outputs:**
- Input: A point $p = (x, y, z)$ or vector $v = (x, y, z)$, and a translation vector $t = (t_x, t_y, t_z)$ [S1, unofficial].
- Output: The transformed point $p'$ or vector $v'$ [S1, unofficial].

**Data Structures:**
Points and vectors are represented in homogeneous coordinates to allow linear matrix multiplication [G].
- Point $p$: $p_h = [x, y, z, 1]^T$
- Vector $v$: $v_h = [x, y, z, 0]^T$
- Translation Matrix $T$: A $4 \times 4$ matrix where the rotation component $R$ is the identity matrix $I_3$, and the translation component is $t$ [G].

$$T = \begin{bmatrix} 1 & 0 & 0 & t_x \\ 0 & 1 & 0 & t_y \\ 0 & 0 & 1 & t_z \\ 0 & 0 & 0 & 1 \end{bmatrix}$$

**Steps:**
1. Construct the homogeneous translation matrix $T$ using the identity rotation and the translation vector $t$ [G].
2. Convert the input point $p$ to homogeneous coordinates $p_h$ [G].
3. Perform matrix multiplication: $p'_h = T \cdot p_h$ [G].
4. Extract the Cartesian coordinates from $p'_h$ by dividing by the fourth component (which remains 1) [G].

**Formulas:**
For a point $p$:
$$p' = p + t$$
$$\begin{bmatrix} x' \\ y' \\ z' \\ 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 & 0 & t_x \\ 0 & 1 & 0 & t_y \\ 0 & 0 & 1 & t_z \\ 0 & 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x \\ y \\ z \\ 1 \end{bmatrix} = \begin{bmatrix} x + t_x \\ y + t_y \\ z + t_z \\ 1 \end{bmatrix}$$

For a vector $v$, the translation component is multiplied by 0, resulting in no change:
$$v' = v$$
$$\begin{bmatrix} x' \\ y' \\ z' \\ 0 \end{bmatrix} = \begin{bmatrix} 1 & 0 & 0 & t_x \\ 0 & 1 & 0 & t_y \\ 0 & 0 & 1 & t_z \\ 0 & 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x \\ y \\ z \\ 0 \end{bmatrix} = \begin{bmatrix} x \\ y \\ z \\ 0 \end{bmatrix}$$

**Parameters:**
- $t$: The translation vector. The second argument in the transformation function [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Vector vs Point:** Applying translation to a direction vector (homogeneous w=0) must result in no change. If the implementation fails to distinguish between points and vectors, directions will be incorrectly shifted [G].
- **Precision:** Accumulating many small translations can lead to floating-point drift. Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def translate_point(point: Vector3, translation: Vector3) -> Vector3:
    """
    Translates a 3D point by a given vector.
    
    Args:
        point: The original 3D point (x, y, z).
        translation: The translation vector (tx, ty, tz).
        
    Returns:
        The translated 3D point.
    """
    # Direct addition is equivalent to homogeneous matrix multiplication for points
    return Vector3(
        point.x + translation.x,
        point.y + translation.y,
        point.z + translation.z
    )

def translate_vector(vector: Vector3, translation: Vector3) -> Vector3:
    """
    Translates a 3D direction vector.
    Translation should not affect direction vectors.
    
    Args:
        vector: The original 3D direction vector (x, y, z).
        translation: The translation vector (tx, ty, tz).
        
    Returns:
        The unchanged direction vector.
    """
    # Translation does not apply to vectors
    return vector

def construct_translation_matrix(translation: Vector3) -> Matrix4x4:
    """
    Constructs a 4x4 homogeneous translation matrix.
    
    Args:
        translation: The translation vector (tx, ty, tz).
        
    Returns:
        A 4x4 matrix representing the translation.
    """
    tx, ty, tz = translation.x, translation.y, translation.z
    return Matrix4x4([
        [1.0, 0.0, 0.0, tx],
        [0.0, 1.0, 0.0, ty],
        [0.0, 0.0, 1.0, tz],
        [0.0, 0.0, 0.0, 1.0]
    ])
```

## Subtopics

### Pinch Translation
A translation technique used in gestural interaction with 3D volumetric displays [S2]. It allows the user to move a model by assuming a pinch posture with the dominant hand [S2]. Moving the hand in any direction moves the model the same distance in that direction [S2]. A 'scrub' gesture translates the model towards or away from the user along the vector defined by the index finger [S2]. Translation stops when the hand leaves the pinch posture and is not scrubbing [S2]. A clutching mechanism freezes the model when the non-dominant hand's index finger is in a curl posture, preventing unwanted translations during entry or exit of the pinch posture [S2].

## Operating characteristics
- **Time Complexity:** $O(1)$ per point/vector transformation.
- **Memory Complexity:** $O(1)$ for the transformation matrix storage.
- **Strengths:** Simple, computationally inexpensive, and intuitive for repositioning objects.
- **Limitations:** Does not handle scaling or rotation; purely positional.
- **When to use:** When repositioning objects in world space or camera space without changing their orientation.
- **When not to use:** When orientation needs to change (use [Rotation Transformation](2279-rotation-transformation.md)) or when scaling is required.

## Background
Translation is a fundamental concept in geometry and computer graphics, forming part of the Special Euclidean group $SE(3)$ along with rotation [G]. It is used in virtually all 3D rendering pipelines for camera movement, object positioning, and coordinate system transformations. The specific implementation via homogeneous coordinates allows it to be composed with other affine transformations via matrix multiplication [G].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] Multi-finger gestural interaction with 3d volumetric displays, https://doi.org/10.1145/1029632.1029644, fetched 2026-10-28

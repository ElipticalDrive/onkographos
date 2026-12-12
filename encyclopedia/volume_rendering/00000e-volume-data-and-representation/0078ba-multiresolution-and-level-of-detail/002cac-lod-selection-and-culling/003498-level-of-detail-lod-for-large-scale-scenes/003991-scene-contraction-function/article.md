# Scene Contraction Function
Also called: Contract(p)
## Overview
The Scene Contraction Function maps points from an unbounded world space into a finite, bounded cubic domain, enabling the use of sparse voxel structures for distant scene content without distorting near-field geometry [S1]. It differs from spherical contraction methods by using the $L_\infty$ norm to preserve cubic grid alignment, which is convenient for grid-based representations [S1, Parent].
## How it works
**Inputs and Outputs**
- Input: A 3D position vector $p \in \mathbb{R}^3$ in world space.
- Output: A contracted position vector $p' \in \mathbb{R}^3$ bounded within a cube of size 2, which is then reduced to a cube of size 1 for coding implementation reasons [S1].

**Formulas**
The function uses the $L_\infty$ norm, defined as $||p||_\infty = \max(|p_x|, |p_y|, |p_z|)$ [S1].

The contraction function is defined as [S1]:
$$
\text{contract}(p) = 
\begin{cases} 
p & \text{if } ||p||_\infty \leq 1 \\
\left(2 - \frac{1}{||p||_\infty}\right) \frac{p}{||p||_\infty} & \text{if } ||p||_\infty > 1
\end{cases}
$$

Note that this function bounds the scene into a cube of size 2, which is then reduced to a cube of size 1 for coding implementation reasons [S1]. This scaling introduces a factor of 2 in subsequent Level of Detail (LOD) computations [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def contract(p):
    """
    Contracts a 3D point p into a bounded cube using the L-infinity norm.
    
    Args:
        p: A list or tuple of 3 floats [x, y, z].
        
    Returns:
        A list or tuple of 3 floats representing the contracted point.
    """
    # Calculate L-infinity norm: ||p||_inf = max(|x|, |y|, |z|)
    norm_inf = max(abs(p[0]), abs(p[1]), abs(p[2]))
    
    if norm_inf <= 1.0:
        return p
    else:
        # Scale factor: (2 - 1/||p||_inf)
        scale = 2.0 - (1.0 / norm_inf)
        
        # Normalize p by L-infinity norm and scale
        inv_norm = 1.0 / norm_inf
        return [
            scale * p[0] * inv_norm,
            scale * p[1] * inv_norm,
            scale * p[2] * inv_norm
        ]
```

**Parameters**
- Norm type: $L_\infty$ (L-infinity) [S1].
- Boundary: The function maps the region $||p||_\infty > 1$ into the shell $1 < ||p'||_\infty \leq 2$ before the implicit reduction to size 1 mentioned in the source context [S1].

**Edge Cases and Pitfalls**
- Factor of 2: The source notes that the scene is bounded to a cube of size 2 and then reduced to size 1 for coding implementation reasons, adding a factor of 2 in the LOD computation formula which is often overlooked [S1].

## Subtopics

### [Contract Function for Unbounded Scenes](21418-contract-function-for-unbounded-scenes.md)
The Contract Function for Unbounded Scenes maps points from an unbounded world space into a finite, bounded cubic domain. This transformation allows distant scene content to be indexed by the same sparse voxel structures without distorting near-field geometry. It differs from spherical contraction methods by using the $L_\infty$ norm to preserve the cubic grid alignment, which is convenient for grid-based representations [Parent].

### LOD Computation in Contracted Space
**Formula**
The Level of Detail $L$ is computed based on the grid configuration, sample position, and image resolution [S1]. The general formula derived from the Jacobian determinant of the contraction is [S1]:
$$
L = - \frac{\log(d \cdot c \cdot b \cdot \sqrt[3]{\det(J(p))})}{\log(f)}
$$
Where:
- $L$: Level of Detail.
- $d$: Distance from the camera.
- $c$: Contraction factor (related to the scaling of the bounded cube).
- $b$: Base resolution.
- $f$: Growth factor.
- $\det(J(p))$: Determinant of the Jacobian of the contraction function at $p$.

Substituting the specific contraction function, the LOD becomes [S1]:
$$
L = 
\begin{cases} 
- \frac{\log(d \cdot c \cdot b)}{\log(f)} & \text{if } ||p||_\infty \leq 1 \\
- \frac{\log(d \cdot c \cdot b) + 2\log\left(2 - \frac{1}{||p||_\infty}\right) - 4\log(||p||_\infty)}{\log(f)} & \text{if } ||p||_\infty > 1
\end{cases}
$$

**Pitfall**
In the contracted space ($||p||_\infty > 1$), the LOD $L$ might increase with distance due to the $\log(||p||_\infty^4)$ term [S1]. This occurs because the fixed volume of a grid cell represents an increasing volume of the scene as distance increases, clashing with the idea that further samples need lower LOD [S1]. The contraction function eventually takes advantage over the distance term [S1].

**Comparison**
Without contraction, resolute grids would only be used for near objects [S1]. With contraction, resolute grids are used for both near objects and further areas, providing a more optimal use of the grid hierarchy with less unused parameters [S1].

## Operating characteristics
**Time and Memory Complexity**
Not given in the sources.

**Measured Performance**
Not given in the sources.

**Scaling**
Not given in the sources.

**Strengths and Limitations**
- Strengths: Allows sparse voxel structures to index distant scene content without distortion; preserves cubic grid alignment via $L_\infty$ norm; provides more optimal use of grid hierarchy by utilizing resolute grids for further areas [S1, Parent].
- Limitations: In the contracted space, LOD may increase with distance due to the geometric properties of the contraction, which can be counter-intuitive [S1].

**When to Use**
Use when rendering large-scale scenes with grid-based representations, as it enables resolute grids to be used for both near objects and further areas, providing a more optimal use of the grid hierarchy [S1, Parent].

**When Not to Use**
Not given in the sources.

## Background
The Scene Contraction Function was originally defined in Mip-NeRF and adopted in Nerfstudio’s implementation [S1]. It is employed in RING-NeRF for novel view synthesis and anti-aliasing experiments [S1].

## Sources
[S1] RING-NeRF : Rethinking Inductive Biases for Versatile and Efficient Neural Fields, https://doi.org/10.1007/978-3-031-72761-0_9, fetched 2026-10-30

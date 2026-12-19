# Focus Point Calculation
Also called: focal axis nearest point

## Overview
Focus Point Calculation finds the 3D point that minimizes the distance to all camera focal axes in a set of poses [S1, S2, S3, S4, unofficial]. It computes a single central reference point from a camera cluster.

## How it works
**Inputs:** A set of $N$ camera poses, represented as an array of shape $(N, 4, 4)$ [S2, S3, S4, unofficial].
**Outputs:** A 3D vector $\text{focus\_pt} \in \mathbb{R}^3$ [S1, S2, S3, S4, unofficial].

**Data Structures:**
- `poses`: Array of shape $(N, 4, 4)$ containing camera transformation matrices.
- `directions`: Array of shape $(N, 3)$, extracted from index 2 (the third column) of the pose matrices [S2, S3, S4, unofficial].
- `origins`: Array of shape $(N, 3)$, extracted from index 3 (the fourth column) of the pose matrices [S2, S3, S4, unofficial].
- $m$: $3 \times 3$ projection matrix for a single camera.
- $M$: Accumulated $3 \times 3$ matrix.
- $\mathbf{b}$: Accumulated $3 \times 1$ vector.

**Steps:**
1. Extract the forward direction $\mathbf{d}_i$ and origin $\mathbf{o}_i$ for each camera $i \in \{0, \dots, N-1\}$ from the pose matrices [S2, S3, S4, unofficial].
2. Compute the projection matrix $m_i$ that projects a vector onto the plane perpendicular to the focal axis:
   $$ m_i = I - \mathbf{d}_i \mathbf{d}_i^\top $$
   where $I$ is the $3 \times 3$ identity matrix [S1, S2, S3, S4, unofficial].
3. Accumulate the mean of the outer products of these projection matrices:
   $$ M = \frac{1}{N} \sum_{i=0}^{N-1} m_i^\top m_i $$
   Since $m_i$ is symmetric ($m_i^\top = m_i$), this is equivalent to $M = \frac{1}{N} \sum_{i=0}^{N-1} m_i^2$ [S1, S2, S3, S4, unofficial].
4. Accumulate the mean of the projected origins:
   $$ \mathbf{b} = \frac{1}{N} \sum_{i=0}^{N-1} m_i \mathbf{o}_i $$
5. Solve for the focus point by inverting $M$ and multiplying by $\mathbf{b}$:
   $$ \text{focus\_pt} = M^{-1} \mathbf{b} $$
   [S1, S2, S3, S4, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def calculate_focus_point(poses: np.ndarray) -> np.ndarray:
    """
    Calculate the 3D point nearest to all camera focal axes.
    
    Args:
        poses: Array of shape (N, 4, 4) containing camera poses.
               Index 2 (third column) is the forward direction, index 3 (fourth column) is the origin.
               
    Returns:
        focus_pt: Array of shape (3,) representing the focus point.
    """
    # Extract directions (N, 3) and origins (N, 3)
    directions = poses[:, :3, 2]  # Shape (N, 3)
    origins = poses[:, :3, 3]     # Shape (N, 3)
    
    N = directions.shape[0]
    I = np.eye(3)
    
    M = np.zeros((3, 3))
    b = np.zeros((3, 1))
    
    for i in range(N):
        d = directions[i]
        o = origins[i]
        
        # Compute projection matrix m = I - d * d^T
        d_col = d.reshape(-1, 1)
        m = I - d_col @ d_col.T  # Shape (3, 3)
        
        # Accumulate M = mean(m^T @ m)
        Mt_m = m.T @ m
        M += Mt_m
        
        # Accumulate b = mean(m @ o)
        b += m @ o.reshape(-1, 1)
        
    # Compute means
    M = M / N
    b = b / N
    
    # Solve for focus_pt = inv(M) @ b
    M_inv = np.linalg.inv(M)
    focus_pt = M_inv @ b
    
    return focus_pt.flatten()
```

**Parameters:**
- $N$: Number of cameras. Not given in the sources [S1, S2, S3, S4, unofficial].
- $I$: $3 \times 3$ identity matrix.

**Edge Cases and Pitfalls:**
- **Singular Matrix:** If all camera focal axes are parallel, $M$ will be singular and non-invertible [G].
- **Coordinate System:** The method assumes the forward direction corresponds to index 2 of the pose matrix. If the coordinate system uses a different axis for forward, the extraction indices must be adjusted [S2, S3, S4, unofficial].

## Subtopics

### Bounding Sphere Estimation
Computes the radius and center of the smallest sphere enclosing all camera origins. Use when a volumetric bound is needed for frustum culling or grid initialization. Link: [Bounding Sphere Estimation](7056-bounding-sphere-estimation.md).

## Operating characteristics
Time and memory complexity are not given in the sources [S1, S2, S3, S4, unofficial]. Usage criteria are not given in the sources [S1, S2, S3, S4, unofficial].

## Background
The method is derived from the geometric principle of finding the point of closest approach to a set of lines in 3D space [G]. It is implemented in various open-source repositories for 3D reconstruction and novel view synthesis [S1, S2, S3, S4, unofficial].

## Sources
[S1] meshroomHub/mrGSplat, https://github.com/meshroomHub/mrGSplat, fetched 2026-10-27 (unofficial)
[S2] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
[S3] ziplab/VolSplat, https://github.com/ziplab/VolSplat, fetched 2026-10-27 (unofficial)
[S4] pulangk97/VoLoDSplat, https://github.com/pulangk97/VoLoDSplat, fetched 2026-10-27 (unofficial)

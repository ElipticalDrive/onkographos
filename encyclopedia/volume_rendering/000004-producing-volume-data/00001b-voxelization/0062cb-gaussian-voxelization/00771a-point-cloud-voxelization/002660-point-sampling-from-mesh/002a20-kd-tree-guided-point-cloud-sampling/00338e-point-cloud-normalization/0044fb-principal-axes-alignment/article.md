# Principal Axes Alignment
## Overview
Principal Axes Alignment computes a $4 \times 4$ SE(3) transform that aligns a point cloud to its principal axes of covariance while centering it at the median [S1, unofficial]. It differs from sibling normalization methods by explicitly using the median for centering rather than the mean [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: An $N \times 3$ point cloud matrix $P$, where each row is a 3D coordinate [S1, unofficial].
- Output: A $4 \times 4$ homogeneous transformation matrix $T$ (SE(3)) that aligns the point cloud to its principal axes and centers it at the median [S1, unofficial].

**Data Structures**
- $P$: $N \times 3$ float array of point coordinates.
- $C$: $1 \times 3$ centroid vector.
- $\Sigma$: $3 \times 3$ covariance matrix.
- $E$: $3 \times 3$ matrix of eigenvectors (columns).
- $\Lambda$: $1 \times 3$ vector of eigenvalues.
- $T$: $4 \times 4$ identity matrix initialized, then modified.

**Steps**
1. **Compute Centroid**: Calculate the median of the point cloud along the point axis [S1, unofficial].
   $$ C = \text{median}(P, \text{axis}=0) $$
   [S1, unofficial]
2. **Translate to Centroid**: Subtract the centroid from all points to center the cloud at the origin [S1, unofficial].
   $$ P' = P - C $$
   [S1, unofficial]
3. **Compute Covariance Matrix**: Calculate the covariance matrix of the centered points [S1, unofficial].
   $$ \Sigma = \text{cov}(P', \text{rowvar}=False) $$
   [S1, unofficial]
4. **Eigen Decomposition**: Compute eigenvalues and eigenvectors of $\Sigma$ [S1, unofficial].
   $$ \Lambda, E = \text{eigh}(\Sigma) $$
   [S1, unofficial]
   Note: `eigh` returns eigenvalues in ascending order [S1, unofficial].
5. **Sort Eigenvectors**: Sort the eigenvectors corresponding to eigenvalues in descending order so the z-axis corresponds to the smallest eigenvalue [S1, unofficial].
   $$ \text{sort\_indices} = \text{argsort}(\Lambda)[::-1] $$
   $$ E_{sorted} = E[:, \text{sort\_indices}] $$
   [S1, unofficial]
6. **Ensure Right-Handed System**: Check the determinant of the eigenvector matrix [S1, unofficial]. If $\det(E_{sorted}) < 0$, flip the sign of the first eigenvector to ensure a right-handed coordinate system [S1, unofficial].
   $$ \text{if } \det(E_{sorted}) < 0: \quad E_{sorted}[:, 0] *= -1 $$
   [S1, unofficial]
7. **Construct Transform**: Build the $4 \times 4$ SE(3) transform [S1, unofficial]. The rotation part is $R = E_{sorted}^T$ [S1, unofficial]. The translation part maps the original centroid to the origin [S1, unofficial].
   $$ R = E_{sorted}^T $$
   $$ T = \begin{bmatrix} R & -R C \\ 0 & 1 \end{bmatrix} $$
   [S1, unofficial]

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def principal_axes_alignment(point_cloud: np.ndarray) -> np.ndarray:
    """
    Aligns a point cloud to its principal axes and centers it at the median.
    
    Args:
        point_cloud: (N, 3) array of points.
        
    Returns:
        T: (4, 4) SE(3) transformation matrix.
    """
    # Step 1: Compute centroid as median
    centroid = np.median(point_cloud, axis=0)
    
    # Step 2: Translate point cloud to centroid
    translated_point_cloud = point_cloud - centroid
    
    # Step 3: Compute covariance matrix
    covariance_matrix = np.cov(translated_point_cloud, rowvar=False)
    
    # Step 4: Compute eigenvectors and eigenvalues
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    
    # Step 5: Sort eigenvectors by eigenvalues in descending order
    # The z-axis is the principal axis with the smallest eigenvalue
    sort_indices = eigenvalues.argsort()[::-1]
    eigenvectors = eigenvectors[:, sort_indices]
    
    # Step 6: Ensure right-handed coordinate system
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 0] *= -1
        
    # Step 7: Create rotation matrix and SE(3) transform
    rotation_matrix = eigenvectors.T
    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix
    transform[:3, 3] = -rotation_matrix @ centroid
    
    return transform
```
[S1, unofficial]

**Parameters**
Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls**
- **Determinant Check**: The check `np.linalg.det(eigenvectors) < 0` is critical to ensure a right-handed coordinate system [S1, unofficial].

## Subtopics

### [Object Coarse Geometry Prediction](17357-object-coarse-geometry-prediction.md)
Object Coarse Geometry Prediction initializes the 6-DoF pose (rotation and translation) and scale of individual objects within a scene by fitting a parametric mesh to an approximate point cloud derived from image segmentation. It serves as the initialization step for differentiable rendering optimization, ensuring that subsequent gradient-based refinement starts from a geometrically plausible state rather than a random or poorly scaled configuration. It differs from sibling methods by explicitly decoupling scale initialization (via median-based radius matching) from rotational initialization (via discrete search over vertical-axis rotations), and by incorporating heuristic constraints for floor contact and floating objects to stabilize the optimization landscape.

## Operating characteristics
- Time and memory complexity: Not given in the sources [S1, unofficial].
- Measured performance, scaling, strengths, limitations, and usage guidelines: Not given in the sources [S1, unofficial].

## Background
Principal Axes Alignment is used in the preprocessing pipeline for 3D Gaussian Splatting optimization to initialize the pose and scale of objects in a scene [S1, unofficial]. The method relies on the statistical properties of the point cloud (covariance) to determine its dominant orientation [S1, unofficial].

## Sources
[S1] meshroomHub/mrGSplat, https://github.com/meshroomHub/mrGSplat, fetched 2026-10-27 (unofficial)

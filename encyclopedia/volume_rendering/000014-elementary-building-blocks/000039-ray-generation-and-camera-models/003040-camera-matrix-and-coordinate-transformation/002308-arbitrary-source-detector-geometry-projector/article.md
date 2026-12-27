# Arbitrary Source-Detector Geometry Projector

Also called: Arbitrary Source-Detector Geometry

## Overview
The Arbitrary Source-Detector Geometry Projector defines the relationship between 3D voxel coordinates and 2D detector pixel coordinates using homogeneous projection matrices for a flat-panel detector, allowing the user to specify the 3D location and orientation of every individual source-detector pair [S1][S2, S3, unofficial]. It sets itself apart from fixed geometry models (like [ConeBeamGeometry](12312-conebeamgeometry.md) or [TIGRE Geometry Setup](5605-tigre-geometry-setup.md)) by overriding standard geometric assumptions to support arbitrary 3D detector shifts, non-equispaced projection angles, and complex trajectories where each ray is defined by its specific source-detector pair [S2, S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $M$ projection matrices $\mathbf{P}_m$ for $m \in \{1, \dots, M\}$, where each $\mathbf{P}_m$ is a $3 \times 4$ matrix [S1]. The input voxel coordinates are $\mathbf{x} = (x, y, z)^\top \in \mathbb{R}^3$ [S1].
*   **Output:** Homogeneous detector coordinates $\mathbf{u}_h = (su, sv, s)^\top \in \mathbb{R}^3$ [S1]. The physical detector coordinates are $(u, v) = (su/s, sv/s)$ [S1].

**Data Structures:**
*   **Projection Matrix ($\mathbf{P}_m$):** A $3 \times 4$ matrix. It is decomposed into intrinsic parameters $\mathbf{P}_i$ and extrinsic parameters $\mathbf{P}_e$ [S1].
    *   $\mathbf{P}_i = \begin{pmatrix} \alpha & 0 & u_0 \\ 0 & -\alpha & v_0 \\ 0 & 0 & 1 \end{pmatrix}$ [S1].
    *   $\mathbf{P}_e$ relates the world volume coordinates $(x, y, z)$ to the source-attached coordinates $(x_0, y_0, z_0)$ [S1].
*   **Coordinate Systems:**
    *   **World Space:** $(O, x, y, z)$, where $O$ is the center of the volume and rotation [S1].
    *   **Source Space:** $(S_m, x_0, y_0, z_0)$, attached to the source position $S_m$ [S1].
    *   **Detector Space:** $(u, v)$ on the detection plane $\Pi_m$ [S1].

**Steps:**
1.  **Forward Projection:** For each projection matrix $\mathbf{P}_m$:
    1.  Convert voxel coordinates to homogeneous world coordinates: $\mathbf{x}_h = (x, y, z, 1)^\top$ [S1].
    2.  Multiply by the projection matrix: $\mathbf{u}_h = \mathbf{P}_m \mathbf{x}_h$ [S1].
    3.  Extract homogeneous detector coordinates: $\mathbf{u}_h = (su, sv, s)^\top$ [S1].
    4.  Compute physical coordinates: $u = su/s$, $v = sv/s$ [S1].
    5.  Note: $s=0$ corresponds to the focus point $S_m$ on the optical axis [S1].
2.  **Backprojection:**
    1.  Initialize the reconstruction volume to zero.
    2.  For each projection matrix $\mathbf{P}_m$ and its corresponding projected image:
        1.  Perform backprojection using $\mathbf{P}_m$ to map the 2D image data back to the 3D volume [S1].
    3.  Sum the backprojected results from all $M$ matrices [S1].

**Parameters:**
*   $\alpha$: Intrinsic scaling factor [S1].
*   $u_0, v_0$: Principal point offsets [S1].
*   $M$: Number of projections/source-detector pairs [S1].

**Edge Cases and Pitfalls:**
*   **Coordinate System Alignment:** All projection matrices must operate on the same coordinate system $(O, x, y, z)$ where $z$ is an axis of rotation always aligned with the detector axis $v$ [S1].
*   **Singularity:** If $s=0$, the point lies at the source focus, and division by $s$ is undefined [S1].
*   **Independence:** Forward projection with one matrix is independent of others, but backprojection requires summing over all $M$ matrices [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward_project_arbitrary(voxel_coords: list, projection_matrices: list) -> list:
    """
    Performs forward projection for arbitrary source-detector geometry.
    
    Args:
        voxel_coords: List of (x, y, z) tuples in world space.
        projection_matrices: List of M 3x4 numpy arrays (P_m).
        
    Returns:
        List of lists of (u, v) coordinates for each projection.
    """
    M = len(projection_matrices)
    num_voxels = len(voxel_coords)
    projected_coords = [[None] * num_voxels for _ in range(M)]
    
    for m in range(M):
        P_m = projection_matrices[m]
        for i, (x, y, z) in enumerate(voxel_coords):
            x_h = [x, y, z, 1.0]
            su = sum(P_m[0][j] * x_h[j] for j in range(4))
            sv = sum(P_m[1][j] * x_h[j] for j in range(4))
            s = sum(P_m[2][j] * x_h[j] for j in range(4))
            
            if s != 0:
                projected_coords[m][i] = (su / s, sv / s)
            else:
                projected_coords[m][i] = None
                
    return projected_coords

def backproject_arbitrary(projections: list, projection_matrices: list, volume_shape: tuple) -> list:
    """
    Performs backprojection for arbitrary source-detector geometry.
    
    Args:
        projections: List of M 2D arrays (images) corresponding to P_m.
        projection_matrices: List of M 3x4 numpy arrays (P_m).
        volume_shape: Tuple (D, H, W) for the 3D volume.
        
    Returns:
        3D list/array representing the reconstructed volume.
    """
    volume = [[[0.0 for _ in range(volume_shape[2])] for _ in range(volume_shape[1])] for _ in range(volume_shape[0])]
    M = len(projection_matrices)
    
    for m in range(M):
        P_m = projection_matrices[m]
        image = projections[m]
        
        for z in range(volume_shape[0]):
            for y in range(volume_shape[1]):
                for x in range(volume_shape[2]):
                    x_h = [x, y, z, 1.0]
                    su = sum(P_m[0][j] * x_h[j] for j in range(4))
                    sv = sum(P_m[1][j] * x_h[j] for j in range(4))
                    s = sum(P_m[2][j] * x_h[j] for j in range(4))
                    
                    if s != 0:
                        u = su / s
                        v = sv / s
                        # The sources do not specify the interpolation logic for backprojection.
                        # A standard implementation would interpolate the image value at (u, v)
                        # and accumulate it into volume[z][y][x] [G].
                        
    return volume
```

## Subtopics

### [t-beam projectors](3067-t-beam-projectors.md)
t-beam projectors integrate the source-to-pixel segment along a ray for volume rendering or projection in arbitrary source-detector geometries. They differ from standard fixed-camera models by allowing explicit definition of every source-detector pair, supporting complex trajectories (circular, spiral, saddle) and parameterized detector surfaces while maintaining exact cell-constant integration. Choose this method when exact cell-constant integration over arbitrary trajectories is required.

### [TIGRE Geometry Setup](5605-tigre-geometry-setup.md)
TIGRE Geometry Setup configures a TIGRE geometry object from a configuration dictionary, setting detector, voxel, and offset parameters for cone or parallel beam modes. It defines the spatial parameters for the projector, mapping 3D voxel coordinates to 2D detector pixels [G]. It differs from [ConeBeamGeometry](12312-conebeamgeometry.md) by providing a specific configuration interface for the TIGRE library ecosystem, and from [Arbitrary Source-Detector Geometry Projector](2975-arbitrary-source-detector-geometry-projector.md) by assuming a standard rigid scanner geometry rather than per-ray source-detector pairs [G]. Choose this method when working within the TIGRE library ecosystem.

### [ConeBeamGeometry](12312-conebeamgeometry.md)
ConeBeamGeometry defines the physical and geometric parameters for a cone-beam CT acquisition, including projection angles and fixed distances. It provides the source-to-detector and source-to-isocenter distances, along with detector dimensions, required to map 3D coordinates to 2D detector pixels in divergent beam systems. Choose this method for standard divergent beam systems with fixed geometric assumptions.

### [Projection Geometry to Vector Conversion](13361-projection-geometry-to-vector-conversion.md)
This method converts a dictionary-based projection geometry specification into a compact 12-element vector array for each projection angle, supporting both cone and parallel3D beam geometries. It explicitly parameterizes the source position, detector center, and detector basis vectors for arbitrary angles, distinguishing it from sibling methods like [t-beam projectors](3067-t-beam-projectors.md), [TIGRE Geometry Setup](5605-tigre-geometry-setup.md), and [ConeBeamGeometry](12312-conebeamgeometry.md) that rely on fixed geometric assumptions or complex class hierarchies. Choose this method when a compact vector representation of arbitrary projection geometry is needed.

### DRR Geometry and Coordinate Transformation
DRR Geometry and Coordinate Transformation computes detector pixel positions in world coordinates and ray directions for Digital Reconstructed Radiographs [S5, unofficial]. It calculates y_coords and x_coords using linspace based on detector_size and pixel_size, creates a meshgrid with 'ij' indexing, sets the z coordinate to center_offset_z (sid), and stacks them into an (h, w, 3) array with order [Z, Y, X] [S5, unofficial]. For each pixel, it computes the ray direction as `ray_dir = detector_pixel - source`, normalizes it, and uses it for projection [S5, unofficial]. Choose this method when generating virtual X-ray images from 3D CT/MRI data for clinical comparison.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Forward projection is performed independently for each of the $M$ projection matrices [S1]. Backprojection requires summing contributions from all $M$ matrices [S1].
*   **Memory Complexity:** Requires storing $M$ projection matrices of size $3 \times 4$ [S1]. Storage for intermediate projected images is implied for backprojection but not explicitly detailed [S1].
*   **Strengths:** Supports arbitrary 3D detector shifts, non-equispaced projection angles, and complex source-detector orientations [S2, S3, unofficial]. Provides a precise, compact way to capture cone-beam geometry in continuous space [S1].
*   **Limitations:** Requires accurate measurement or specification of all projection matrices [S1]. Backprojection is computationally intensive as it sums over all $M$ matrices [S1].
*   **When to Use:** When the scanner geometry is non-standard, flexible, or dynamically changing, such as in complex trajectories or custom CT systems [S2, S3, unofficial].
*   **When Not to Use:** For standard parallel-beam or simple cone-beam geometries where fixed geometry models are more efficient and simpler to implement [S2, S3, unofficial].

## Background
The Arbitrary Source-Detector Geometry Projector is a method for defining CT geometry types in software packages, allowing flexible specification including arbitrary 3D detector shifts and non-equispaced projection angles [S2, S3, unofficial]. It was implemented in software packages supporting 3D XCT, covering applications like parallel-beam, axial cone-beam, and flexible cone-beam geometries [S2, S3, unofficial]. The method uses homogeneous coordinates and projection matrices to map 3D voxel coordinates to 2D detector pixels [S1]. It is used in X-ray cone beam computed tomography with flat-panel detectors [S1].

## Sources
[S1] Magnification-driven B-spline Interpolation for Cone Beam Projection and Backprojection, https://doi.org/10.1002/mp.15179, fetched 2026-10-26
[S2] PDF Differentiable Forward Projector for X-ray Computed Tomography, https://differentiable.xyz/papers-2023/paper_48.pdf, fetched 2026-10-29 (unofficial)
[S3] Differentiable Forward Projector for X-ray Computed ..., https://openreview.net/forum?id=dX8khDFGHv, fetched 2026-11-06 (unofficial)
[S4] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
[S5] 医疗影像开发实战:如何用光线投射算法快速生成DRR图像(附Python代码), https://un.csdn.net/98nhkcg5t04h, fetched 2026-10-26 (unofficial)

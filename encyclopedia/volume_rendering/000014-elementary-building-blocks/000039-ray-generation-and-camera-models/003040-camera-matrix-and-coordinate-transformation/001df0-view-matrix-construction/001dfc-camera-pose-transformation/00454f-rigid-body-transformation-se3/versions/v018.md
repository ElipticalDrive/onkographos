# Rigid Body Transformation (SE3)

Also called: SE(3) transformation, Euclidean transformation, rigid motion

## Overview
Rigid Body Transformation (SE3) defines the group of orientation-preserving isometries in 3D Euclidean space, combining rotation and translation into a single invertible operation [G]. It solves the problem of moving objects or coordinate systems without altering their internal geometry (scale or shear), which is fundamental for aligning camera poses, voxel data, and Signed Distance Fields (SDFs) in volume rendering pipelines [G]. Unlike [Rotation Transformation](2279-rotation-transformation.md), which isolates orientation, or [Translation Transformation](2281-translation-transformation.md), which isolates position, SE3 combines both into a $4 \times 4$ homogeneous matrix, allowing points and vectors to be transformed via a single linear operation while respecting their distinct geometric properties (position vs. direction) [G].

## Shared principles
The family is defined by the Special Euclidean group $SE(3)$, consisting of all orientation-preserving isometries of Euclidean 3-space [G].

**Mathematical Structure:**
An element $T \in SE(3)$ is represented by a $4 \times 4$ homogeneous transformation matrix:
$$
T = \begin{bmatrix}
R & t \\
0 & 1
\end{bmatrix}
$$
where:
* $R \in SO(3)$ is a $3 \times 3$ rotation matrix [G]. It must be orthogonal ($R^T R = I$) and have a determinant of $+1$ ($\det(R) = 1$) to preserve orientation [G].
* $t \in \mathbb{R}^3$ is a $3 \times 1$ translation vector [G].
* The bottom row is fixed as $[0, 0, 0, 1]$ to support homogeneous coordinate arithmetic [G].

**Action on Points and Vectors:**
The transformation acts differently on points (positions) and vectors (directions) due to the homogeneous coordinate $w$:
1. **Points:** A point $p = [x, y, z]^T$ is embedded as $p_h = [x, y, z, 1]^T$ [G]. The transformed point is:
$$
p'_h = T p_h = \begin{bmatrix} R p + t \\ 1 \end{bmatrix}
$$
This results in a rotation followed by a translation [G].
2. **Vectors:** A direction vector $v = [x, y, z]^T$ is embedded as $v_h = [x, y, z, 0]^T$ [G]. The transformed vector is:
$$
v'_h = T v_h = \begin{bmatrix} R v \\ 0 \end{bmatrix}
$$
The translation component $t$ is multiplied by $w=0$, so vectors are rotated but not translated [G].

**Composition:**
Transformations in $SE(3)$ are composed via matrix multiplication [G]. If $T_1$ and $T_2$ are two rigid transformations, their composition $T_{combined} = T_1 T_2$ is also in $SE(3)$ [G]. The inverse of a rigid transformation is given by:
$$
T^{-1} = \begin{bmatrix}
R^T & -R^T t \\
0 & 1
\end{bmatrix}
$$
This property is critical for transforming between world and local coordinate systems [G].

**Constraints:**
* **Orthogonality:** $R$ must remain orthogonal. Numerical drift during repeated operations or optimization can violate this, requiring renormalization [G].
* **Determinant:** $\det(R)$ must be $+1$. A determinant of $-1$ indicates a reflection, which is not a rigid body transformation [G].

## Subtopics

### [Rotation Transformation](2279-rotation-transformation.md)
A geometric primitive that rotates a point, vector, or shape around a specified coordinate axis by a given angle. In volume rendering pipelines, it is used to construct camera poses, align voxel data, or deform Signed Distance Fields (SDFs) [G]. Unlike [Rigid Body Transformation (SE3)](11475-rigid-body-transformation-se3.md), which combines rotation with translation, this method isolates the orientation component $R \in SO(3)$ [G]. It differs from [Quaternion Rotation](2302-quaternion-rotation.md) by operating directly on matrix algebra rather than quaternion algebra, and from [Twist](1722-twist.md) by applying a uniform angle to the entire object rather than a spatially varying one [G].

### [Translation Transformation](2281-translation-transformation.md)
A geometric transformation that moves a shape or coordinate system by a given vector. It solves the problem of repositioning objects in 3D space without altering their orientation or scale. Unlike [Rotation Transformation](2279-rotation-transformation.md), which changes orientation, translation only affects position. It differs from [Coordinate Translation](2281-translation-transformation.md) by operating on matrix algebra within the homogeneous coordinate system rather than directly manipulating coordinate data frames [G].

### [Camera Coordinate Homogenization and Rigid Transformation](4005-camera-coordinate-homogenization-and-rigid-transformation.md)
This method applies a rigid body transformation from the Special Euclidean group $SE(3)$ to 3D points and vectors by first converting them into homogeneous coordinates and then multiplying by a $4 \times 4$ transformation matrix. It solves the problem of combining rotation and translation into a single linear operation, ensuring that points are translated while vectors are rotated only. It builds on [Rigid Body Transformation (SE3)](11475-rigid-body-transformation-se3.md) by providing the specific computational steps for coordinate embedding and matrix application.

### [Scene-Related Transforms](11646-scene-related-transforms.md)
Scene-related transforms are a class of imaging transforms that operate primarily on entire 3D scenes, facilitating the conversion of information between scene, object, and view coordinate spaces. Unlike structure-related transforms, which focus on objects extracted from scenes, this family handles global scene manipulations such as smoothing and rigid alignment. They are applicable to both grey-level and binary volumetric data.

### [Camera Pose Optimization via SE(3) Decomposition](17547-camera-pose-optimization-via-se-3-decomposition.md)
This method optimizes camera poses (elements of the Special Euclidean group $SE(3)$) during the training of generative radiance fields by decomposing the transformation matrix into manageable components, thereby avoiding manifold escape issues where the rotation matrix loses orthogonality ($R R^T \neq I$). It differs from direct matrix optimization by parameterizing rotations via sine/cosine pairs of Euler angles, allowing gradients from adversarial losses to update pose variables directly while maintaining valid rigid body constraints.

### RigidXform
[S1, unofficial] A transformation structure that maps a volume's local cell space to world metres by applying a uniform cell scale, a rotation, and a translation. It is constructed from a Pose by dequantising the quaternion, renormalising it, and rejecting if the orientation is zero [S1, unofficial]. The `cell_size_m` parameter acts as a uniform scale factor converting local cells to world metres [S1, unofficial]. The stored rotation is normalised, ensuring the conjugate is the exact inverse of the rotation [S1, unofficial].

### SE(3) Camera Transformation
[S2, unofficial] Applies an SE(3) transformation to a batch of camera-to-world matrices, preserving the scale of the rotation part. Inputs are validated to ensure the matrix is 4x4 and `camtoworlds` is Nx4x4 [S2, unofficial]. The transformation is applied using `np.einsum('nij, ki -> nkj', camtoworlds, matrix)` [S2, unofficial]. Finally, the rotation part is normalized to ensure pure SE(3) (no scaling) by computing `scaling = np.linalg.norm(camtoworlds[:, 0, :3], axis=1)` and dividing `camtoworlds[:, :3, :3]` by `scaling[:, None, None]` [S2, unofficial].

## Background
The mathematical foundation of rigid body transformations lies in the Special Euclidean group $SE(3)$, which combines the Special Orthogonal group $SO(3)$ (rotations) with translations [G]. In computer graphics and volume rendering, this formalism allows for consistent coordinate system conversions between world, view, and object spaces [G]. The use of homogeneous coordinates to represent $SE(3)$ as a $4 \times 4$ matrix was popularized in computer graphics to unify affine transformations under a single linear algebra framework, enabling efficient composition and inversion [G]. Specific implementations like `RigidXform` in voxel-based renderers (e.g., Spall) and SE(3) decomposition in neural radiance fields (e.g., mrGSplat) adapt this general theory to specific constraints like integer grid traversal or differentiable optimization [G].

## Sources
[S1] T03 — Fixture worlds, rays, and integer brushes, https://github.com/deranjer/spall/pull/4, fetched 2026-10-25 (unofficial)
[S2] meshroomHub/mrGSplat, https://github.com/meshroomHub/mrGSplat, fetched 2026-10-27 (unofficial)

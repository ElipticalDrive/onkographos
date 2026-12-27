# Camera Matrix and Coordinate Transformation


## Overview
This family defines the geometric mapping between world coordinates and the camera's local coordinate system, establishing the origin and direction of rays for volume rendering [G]. It solves the problem of aligning scene geometry with the viewer's perspective, enabling correct projection onto the image plane [G]. It differs from sibling methods like [NDC Ray Transformation](905-ndc-ray-transformation.md) by focusing on the rigid-body basis construction and general coordinate mapping rather than the specific projection to a canonical normalized cube or disparity space [G].

## Shared principles
The family relies on the definition of a camera pose as a rigid body transformation consisting of a rotation matrix $R$ and a translation vector $t$ [G]. The camera-to-world matrix $M_{c2w}$ maps points from camera space to world space, while the world-to-view matrix $M_{w2v}$ (or $M_{c2w}^{-1}$) maps world points to camera space [G].

For a point $p$ in world coordinates, the camera-space coordinates $p'$ are computed as:
$$ p' = R^T (p - t) $$
where $t$ is the camera origin in world coordinates (the fourth column of $M_{c2w}$) and $R$ is the $3 \times 3$ rotation submatrix of $M_{c2w}$ [G].

Directions $\mathbf{d}$ are transformed similarly but without translation:
$$ \mathbf{d}' = R^T \mathbf{d} $$

Homogeneous coordinates are used to represent these transformations as $4 \times 4$ matrices [G]. Points have $w=1$, while directions have $w=0$ [G].

## Subtopics

### [NDC Ray Transformation](905-ndc-ray-transformation.md)
Maps camera-space rays into a canonical bounding cube $[-1, 1]^3$ to enable uniform sampling in disparity (inverse depth) for forward-facing, unbounded scenes. Unlike standard ray generation which assumes bounded metric depth, this method shifts ray origins to the near plane and projects them such that linear sampling in the transformed space corresponds to linear sampling in disparity from the near plane to infinity. It is primarily used for real-world captures (e.g., LLFF) where the scene extends to infinity, whereas standard ray generation is reserved for synthetic bounded scenes (e.g., Blender).

### [View Matrix Construction](1644-view-matrix-construction.md)
Computes the $4 \times 4$ transformation matrix that maps coordinates between world space and camera (view) space, given an eye position, a target (center) point, and an up vector. It solves the problem of defining a camera's orientation and position in 3D space to generate rays for volume rendering. It sets itself apart from sibling methods like [NDC Ray Transformation](905-ndc-ray-transformation.md) by focusing on the rigid-body basis construction rather than the subsequent projection or normalization steps, and from [Point to Camera Transformation](1660-point-to-camera-transformation.md) by explicitly deriving the orthonormal basis from user-defined look-at parameters.

### [Point to Camera Transformation](1660-point-to-camera-transformation.md)
Maps 3D points from world coordinates into the local coordinate system of a camera, defined by its position and orientation [G]. It solves the problem of expressing scene geometry relative to the viewer, which is a prerequisite for ray generation and visibility testing [G]. It differs from [NDC Ray Transformation](905-ndc-ray-transformation.md) by operating on points rather than rays and stopping at camera space without projecting to the image plane, and from [3D Point Projection to 2D](3148-3d-point-projection-to-2d.md) by not performing perspective division or pixel coordinate mapping [G].

### [Arbitrary Source-Detector Geometry Projector](2975-arbitrary-source-detector-geometry-projector.md)
The Arbitrary Source-Detector Geometry Projector defines the relationship between 3D voxel coordinates and 2D detector pixel coordinates using homogeneous projection matrices for a flat-panel detector, allowing the user to specify the 3D location and orientation of every individual source-detector pair. It sets itself apart from fixed geometry models (like [ConeBeamGeometry](12312-conebeamgeometry.md) or [TIGRE Geometry Setup](5605-tigre-geometry-setup.md)) by overriding standard geometric assumptions to support arbitrary 3D detector shifts, non-equispaced projection angles, and complex trajectories where each ray is defined by its specific source-detector pair.

### [Gaussian Transformation to World Space](6432-gaussian-transformation-to-world-space.md)
This method transforms 3D Gaussian parameters predicted or stored in camera space into world space, enabling consistent rendering across multiple views or integration with world-space scene geometry. It operates directly on the Gaussian primitives rather than ray sampling coordinates, distinguishing it from [NDC Ray Transformation](905-ndc-ray-transformation.md), and handles full anisotropic covariance and spherical harmonics rotation rather than just point positions, distinguishing it from [Point to Camera Transformation](1660-point-to-camera-transformation.md) [G].

### [Affine Transformation for Glass Facet Mapping](14529-affine-transformation-for-glass-facet-mapping.md)
This method models complex, multi-piece glass objects (such as ancient stained glass windows) by mapping UV coordinates from a mesh face to a specific 3D section of a source panel. Unlike standard texture mapping, it maps the full physical properties of the source panel—including geometric displacement, bubble distribution, and varying index of refraction—onto a 3D facet using a rigid affine transformation. It solves the problem of intersecting rays with composite glass objects where each facet corresponds to a distinct region of a physical glass panel, allowing for accurate caustic estimation and transmission lighting in a unified local space.

### [Content Box Coordinate Transform](20745-content-box-coordinate-transform.md)
The Content Box Coordinate Transform maps a 3D bounding box defined in a source coordinate system into the canonical Z-up tile coordinate system used by 3D Tiles. It solves the problem of spatial consistency in hierarchical tilesets by ensuring that oriented bounding boxes (OBBs) are correctly aligned with the tile's local frame before serialization. It differs from [NDC Ray Transformation](905-ndc-ray-transformation.md) by operating on static geometric bounds rather than ray parameters, and from [View Matrix Construction](1644-view-matrix-construction.md) by targeting the specific 3D Tiles tile-space convention rather than a general camera view [G].

### [Homogeneous Coordinate Transformation](21412-homogeneous-coordinate-transformation.md)
Homogeneous Coordinate Transformation maps points, origins, and directions between coordinate systems (e.g., world to object space) by embedding 3D coordinates into 4D homogeneous vectors and applying $4 \times 4$ matrices. It sets itself apart from sibling methods like [NDC Ray Transformation](905-ndc-ray-transformation.md) by handling general affine mappings of geometry and ray parameters rather than projecting to a canonical normalized cube.

#### Epipolar Geometry Rectification
- **Definition**: A coordinate transformation that maps 3D points to $(\alpha, \beta, \gamma)$ where $\alpha$ specifies the epipolar slice, $\beta$ is the angle of the view ray relative to the light direction, and $\gamma$ is the distance from the light ray through the eye point. This allows view rays and light rays to be indexed independently along orthogonal axes [S1].
- **Step**: To handle the epipole singularity, render results within a small ring (about two degrees) around the epipole using a standard ray marcher, and apply the epipolar algorithm only to the remainder of the image [S1].
- **Pitfall**: At the epipole (where view rays and light rays are parallel), the rectification mapping is singular and the derivative $ds/d\gamma$ goes to infinity. This causes large values that disrupt the Singular Value Decomposition (SVD) [S1].
- **Complexity**: Rectification of the camera depth map and unrectification take $O(sr)$ time, and rectification of the shadow map takes $O(sd)$ time, where $s$ is the number of slices, $r$ is the average number of camera rays per slice, and $d$ is the number of light rays [S1].

#### Camera Rectification
- **Definition**: A strategy to rotate visible camera view directions so they look at the center of a sub-region $S$, and align their distances to the center of $S$ with a specific radius $r$, to ensure points inside $S$ can be warped to meaningful coordinates [S2].
- **Parameter**: $r$: The aligned distance to the region center, empirically set as the mean distance to the region center among the 1/4 nearest visible cameras [S2].
- **Pitfall**: Visible cameras are not suitable for direct perspective warping because some do not fully cover the region or look at it obliquely, leading to meaningless warp coordinates [S2].

#### Camera Parameter Conversion to Open3D
- **Definition**: Converts a stack of viewpoint cameras (with projection matrices and world view transforms) into Open3D `PinholeCameraParameters` objects [S3, unofficial].
- **Step**: For each viewpoint, construct an NDC-to-pixel transformation matrix `ndc2pix` of shape $(3,4)$: `[[W/2, 0, 0, (W-1)/2], [0, H/2, 0, (H-1)/2], [0, 0, 0, 1]]` [S3, unofficial]. Compute the intrinsic matrix by multiplying the projection matrix by `ndc2pix` and transposing the result, then taking the top-left 3x3: `intrins = (viewpoint_cam.projection_matrix @ ndc2pix)[:3,:3].T` [S3, unofficial]. Extract intrinsic parameters: `cx = intrins[0,2]`, `cy = intrins[1,2]`, `fx = intrins[0,0]`, `fy = intrins[1,1]` [S3, unofficial]. Create an Open3D `PinholeCameraIntrinsic` object with width, height, and the extracted fx, fy, cx, cy [S3, unofficial]. Compute the extrinsic matrix as the transpose of the world view transform: `extrinsic = np.asarray((viewpoint_cam.world_view_transform.T).cpu().numpy())` [S3, unofficial]. Create an Open3D `PinholeCameraParameters` object, set its intrinsic and extrinsic attributes, and append to the trajectory list [S3, unofficial].

#### Renderer-to-COLMAP Coordinate Transformation
- **Definition**: A transformation process to align the coordinate system of the renderer (e.g., PccAppRenderer) with the coordinate system used by the 3DGS learning pipeline (e.g., COLMAP), ensuring consistent spatial alignment [S4, unofficial]. A transformation applied to extrinsic camera parameters to convert them from the renderer's coordinate system (PccAppRenderer) to the COLMAP coordinate system for use in 3DGS learning [S4, unofficial].
- **Step**: Transform the viewport coordinates from the renderer's coordinate system to COLMAP's 'camera' coordinate system. COLMAP's system uses 'u' (up) and 'f' (front) vectors for camera orientation [S4, unofficial]. Identify the up (u) and front (f) vectors of the camera in the COLMAP coordinate system [S4, unofficial]. Apply the Python code transformation shown in Fig. 5 to map the PccAppRenderer viewport coordinates to the COLMAP system [S4, unofficial].
- **Parameter**: Intrinsic parameters include focal length (fx, fy) in pixels and optical centre (cx, cy) in pixels [S4, unofficial].
- **Layout**: COLMAP Camera Coordinate System: Defined by up vector 'u' and front vector 'f'. Origin at optical center [cx, cy] [S4, unofficial].

#### Camera Initialization from GUI Parameters
- **Definition**: Constructs a camera object with world-to-camera matrix, focal lengths, and principal point from GUI state [S5, unofficial].
- **Step**: 1. Get view matrix: `w2c = cv_gl @ self.widget3d.scene.camera.get_view_matrix()` [S5, unofficial]. 2. Convert FOV: `hfov_deg = self.vfov_to_hfov(vfov_deg, image_gui.shape[1], image_gui.shape[2])` [S5, unofficial]. 3. Compute focal lengths: `fx = fov2focal(FoVx, image_gui.shape[2])`, `fy = fov2focal(FoVy, image_gui.shape[1])` [S5, unofficial]. 4. Compute principal point: `cx = image_gui.shape[2] // 2`, `cy = image_gui.shape[1] // 2` [S5, unofficial]. 5. Initialize camera: `current_cam = Camera.init_from_gui(...)` [S5, unofficial]. 6. Update rotation/translation: `current_cam.update_RT(T[0:3, 0:3], T[0:3, 3])` [S5, unofficial].
- **Parameter**: `cv_gl`: OpenGL coordinate system transformation matrix. FoVx, FoVy: horizontal and vertical FOV in radians. fx, fy: focal lengths in pixels. cx, cy: principal point coordinates [S5, unofficial].

## Background
The concept of the view matrix originates from early computer graphics APIs like OpenGL and DirectX, which standardized the "look-at" camera model [G]. Arbitrary source-detector geometry is common in medical imaging and computed tomography (CT) reconstruction [G].

## Sources
[S1] A hierarchical volumetric shadow algorithm for single scattering, https://doi.org/10.1145/1866158.1866200, fetched 2026-11-03
[S2] F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories, https://doi.org/10.1109/cvpr52729.2023.00404, fetched 2026-10-26
[S3] Zhaoyibinn/VGVGGT, https://github.com/Zhaoyibinn/VGVGGT, fetched 2026-10-27 (unofficial)
[S4] Transcoding a 3D Gaussian Splatting Model from a Plenoptic Point Cloud or Mesh without the Original Multi-view Images, https://arxiv.org/abs/2605.21051, fetched 2026-10-30 (unofficial)
[S5] muskie82/MonoGS, https://github.com/muskie82/MonoGS, fetched 2026-10-27 (unofficial)

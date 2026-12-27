# Camera Trajectory and Path Generation


## Overview
Camera Trajectory and Path Generation defines the temporal or spatial sequence of camera poses (position and orientation) used to render a volume or scene from multiple viewpoints [G]. It solves the problem of determining where the virtual camera should be located to achieve specific visualization goals, such as smooth exploration, stereoscopic depth, or comprehensive scene coverage [G]. It differs from [Ray Angle Computation](3156-ray-angle-computation.md) by operating at the macro-level of camera state management rather than per-pixel ray direction calculation, and from [First-Person Camera Control](2721-first-person-camera-control.md) by often generating deterministic, non-interactive paths for offline rendering or dataset creation [G].

## Shared principles
Builds on [Ray generation and camera models](770-ray-generation-and-camera-models.md) for ray definition and parallel execution [G]. The family shares the geometric definition of a camera pose as a rigid body transformation in 3D space, typically represented by a position vector $\mathbf{p}$ and an orientation (rotation matrix $R$ or quaternion $q$) [G]. The trajectory is a function $T(t)$ mapping a parameter $t$ (time, index, or spatial coordinate) to a pose $T_t \in SE(3)$ or equivalent 6DoF representation [G]. All methods ensure that the resulting poses are valid for ray generation, meaning they define a valid eye position and viewing direction [G].

## Subtopics

### [Arcball Camera](1639-arcball-camera.md)
A camera control technique that maps 2D screen coordinates to a 3D virtual sphere to compute rotation quaternions for smooth orbiting around a center point. It differs from [First-Person Camera Control](2721-first-person-camera-control.md) by decoupling rotation from the camera's local forward vector, instead rotating the view around a fixed center. It builds on [Camera Matrix and Coordinate Transformation](6231-camera-matrix-and-coordinate-transformation.md) to apply the resulting rotation to the view matrix.

### [First-Person Camera Control](2721-first-person-camera-control.md)
Manages a virtual camera's position, orientation (yaw/pitch), and projection parameters, mapping user input from mouse and keyboard to camera transformations for interactive volume rendering. It maintains camera state on the CPU and packs it into a GPU-friendly structure for rendering passes.

### [Elongated Structure Camera Trajectory Generation](4666-elongated-structure-camera-trajectory-generation.md)
Generates multi-view camera poses for large-scale outdoor elongated structures (e.g., ancient city walls) from a 3D point cloud by fitting a principal axis via Principal Component Analysis (PCA), sampling stations along it, and validating positions against a density grid. It replaces indoor room-centric hardcoded poses with data-driven trajectories aligned to the structure's geometry.

### [Sparse Trajectory Generation](7215-sparse-trajectory-generation.md)
Generates a sparse trajectory by selecting specific frames from a full trajectory based on a mapping file.

### [Synthetic Camera Trajectory Generation](7942-synthetic-camera-trajectory-generation.md)
Creates a structured set of camera poses for volume rendering by sampling positions on a sphere surrounding the scene center. It differs from [Arcball Camera](1639-arcball-camera.md) and [First-Person Camera Control](2721-first-person-camera-control.md) by generating deterministic, globally distributed viewpoints rather than interactive or user-driven paths.

### [Synthetic Dataset Generation](9337-synthetic-dataset-generation.md)
The process of creating labeled training data by rendering 3D scenes with controlled variations in lighting, camera poses, material properties, and geometric deformations. It distinguishes itself from general ray generation methods by explicitly managing the semantic and physical consistency of the scene composition (e.g., nested structures, object classes) and the statistical distribution of rendering parameters to ensure model generalization.

### [B-Spline Camera Path Interpolation](11453-b-spline-camera-path-interpolation.md)
Creates a smooth spline path between input keyframe camera poses using multidimensional B-spline interpolation. It solves the problem of discontinuous motion in volume rendering by ensuring positional and rotational continuity across the entire path. It differs from linear interpolation by providing higher-order continuity and from least-squares approximation by allowing exact interpolation of keyframes when the smoothing factor is zero, avoiding the introduction of artifacts not present in the source data.

### [Parametric Path Generation](11476-parametric-path-generation.md)
Constructs camera trajectories by mapping a scalar parameter to a sequence of camera poses, enabling smooth, continuous evaluation paths for novel view synthesis and visualization. It differs from data-driven or optimization-based methods by relying on closed-form geometric functions to define position and orientation, ensuring deterministic path construction. This family serves as the foundation for specific trajectory shapes like spirals, ellipses, and orbits, which are detailed in the child articles.

### [Camera Motion Trajectory Approximation](12740-camera-motion-trajectory-approximation.md)
Approximates the continuous camera trajectory during a finite shutter exposure time by interpolating between known discrete poses within the Lie algebra of the special Euclidean group SE(3). It solves the problem of modeling motion blur in differentiable rendering by providing a smooth, differentiable parameterization of camera motion that respects the non-commutative nature of 3D rigid body transformations. It distinguishes itself from Euclidean linear interpolation by preserving the SE(3) manifold structure, and supports higher-order differentiable optimization via Bézier curves.

### [User Viewport Predictor](15801-user-viewport-predictor.md)
Estimates future camera poses (6DoF) from recent interaction history to enable proactive resource allocation in volume rendering and 3D scene delivery. It differs from synthetic or spline-based trajectory generators by relying on empirical user data rather than predefined geometric paths. It serves as a lightweight, short-term forecasting module that can be replaced by more complex models like deep learning predictors.

### [Simple Exploration Path Construction](17041-simple-exploration-path-construction.md)
An algorithm for generating an inspection walkthrough path for complex volume models, ensuring all representative views (keypoints) are visited. It constructs a minimal length path on a bounding sphere of the object or region of interest. It sets itself apart from siblings like [B-Spline Camera Path Interpolation](11453-b-spline-camera-path-interpolation.md) by using an exhaustive search for the shortest path through a small set of discrete candidates rather than continuous curve fitting. It differs from other exploration path methods by not deviating from the shortest path to maximize local information.

### [Linear Camera Path Generation](19289-linear-camera-path-generation.md)
Creates a sequence of camera poses along a straight line segment between a start and end position, maintaining a fixed look-at point. It is distinguished from sibling methods like [B-Spline Camera Path Interpolation](11453-b-spline-camera-path-interpolation.md) by its lack of curvature and from [Arcball Camera](1639-arcball-camera.md) by its restriction to translational motion only.

#### Photometric Initialization
**Definition**
An initialization method for the transformation $T \in SE(3)$ between Scene A and Scene B. It generates good camera viewpoints for Scene A using its Viewshed Field (VFA), transforms them by candidate T, and scores them based on their viewshed likelihood in Scene B (VFB) [S1].

**Steps**
1. Generate a set of N good camera viewpoints $C_A$ for Scene A using VFA [S1].
2. For a candidate transformation T, transform each camera $C_i$ in $C_A$ to get $T(C_i)$. Calculate the viewshed score for all oriented points p originating from these transformed cameras in Scene B [S1].
3. Sample multiple random transformations T. Select the T with the highest $Score_{init}$ as the initialization [S1].

**Formula**
Calculate the initialization score for T as the median over all transformed cameras of the sum of viewshed values in Scene B:
$$ Score_{init}(C_A; T) = \text{Median}_{C_A}\left(\sum_{p \in T(C_i)} VF_B(p)\right) $$
[S1]

#### Stereoscopic Camera Path Generation
**Definition**
A method to generate two distinct camera paths for stereoscopic visualization by calculating a second eye position based on a separation angle and the primary view vector [S2].

**Steps**
1. Define the primary camera position $\mathbf{c}$, look-at point $\mathbf{l}$, and sky vector $\mathbf{s}$ [S2].
2. Calculate the viewing vector $\mathbf{v} = \mathbf{l} - \mathbf{c}$ [S2].
3. Calculate the right direction vector $\mathbf{r}$ using the cross product: $\mathbf{r} = \mathbf{S} \times \mathbf{v}$ [S2].

**Formula**
Calculate the orthogonal component $\mathbf{S}$ of the sky vector $\mathbf{s}$ using:
$$ \mathbf{S} = \mathbf{s} - \cos(\alpha) \mathbf{v} \frac{|\mathbf{s}|}{|\mathbf{v}|} $$
[S2]
Calculate $\cos(\alpha)$ using:
$$ \cos(\alpha) = \frac{\mathbf{v} \cdot \mathbf{s}}{|\mathbf{v}| |\mathbf{s}|} $$
[S2]
Calculate the right eye position $\mathbf{C}$ using:
$$ \mathbf{C} = \mathbf{c} + \frac{\mathbf{r}}{|\mathbf{r}|} \left(\frac{\beta 2\pi}{360}\right) |\mathbf{v}| $$
where $\beta$ is the separation angle [S2].

**Pitfall**
The sky vector $\mathbf{s}$ does not need to be orthogonal to the view vector $\mathbf{v}$ for Splotch, but orthogonalization is performed for the stereo calculation [S2].

#### Temporal Camera Selection with Smooth Fading
**Steps**
1. Initialize camera selection scores: selected cameras get $s=1.0$, others get $s=0.0$ [S3].
2. Apply temporal filtering to scores $s_i^t$ to get weights $w_i^t$ using the exponential moving average formula with $\lambda=0.05$ [S3].
3. Select the N views with the highest updated weights $w_i^t$ for rendering [S3].
4. Refine weights across all views using element-wise subtraction of the minimum weight, followed by normalization, to ensure zero weight for views entering/leaving the set and move C0 discontinuity to C1 [S3].

**Formula**
$$ w_i^t = \lambda s_i^t + (1.0 - \lambda) w_i^{t-1} $$
[S3]
$$ w^{CS} = \frac{w - \min_i w_i}{\sum (w - \min_i w_i)} $$
[S3]

**Parameter**
$\lambda$: Temporal filtering adaptation speed. Typical value: 0.05 [S3].
N: Number of highest weighted views to select for rendering. Typical value: 9 [S3].

**Pitfall**
Temporal instability when cameras appear/disappear. Handled by smooth fading and weight refinement to ensure gradients of weights become discontinuous instead of actual values [S3].

## Background
The concept of camera trajectory generation is fundamental to computer graphics, originating from early cinematic animation techniques where keyframes were interpolated to create smooth motion [G]. In the context of volume rendering and neural rendering, the need for precise, differentiable, or statistically robust camera paths has grown with the rise of NeRFs and differentiable rendering [G]. Methods like [Camera Motion Trajectory Approximation](12740-camera-motion-trajectory-approximation.md) address specific challenges in differentiable rendering, such as motion blur, by leveraging Lie algebra [G]. Other methods, like [Synthetic Dataset Generation](9337-synthetic-dataset-generation.md), focus on the statistical distribution of viewpoints to train machine learning models [G]. The field has evolved from simple linear interpolations to complex spline-based and data-driven approaches to handle the geometric complexity of 3D scenes [G].

## Sources
[S1] VF-NeRF: Viewshed Fields for Rigid NeRF Registration, https://doi.org/10.1007/978-3-031-73027-6_10, fetched 2026-10-26
[S2] Splotch: visualizing cosmological simulations, https://doi.org/10.1088/1367-2630/10/12/125006, fetched 2026-10-28
[S3] Point-Based Neural Rendering with Per-View Optimization, https://www.youtube.com/watch?v=TupOewenSAk, fetched 2026-10-31

# Camera Pose and Extrinsic/Intrinsic Optimization

## Overview
This family of methods addresses the problem of reconstructing a 3D scene from images when the camera parameters (extrinsic poses and/or intrinsic properties like focal length) are unknown, noisy, or require refinement [G]. Unlike standard NeRF training which assumes ground-truth camera poses are provided, these methods treat camera parameters as learnable variables, jointly optimizing them with the radiance field weights to minimize photometric and geometric consistency errors [G]. What sets this family apart is the formulation of camera pose as a differentiable optimization target, allowing gradients from the rendering loss to flow back to the pose parameters, thereby correcting misalignments and recovering geometry simultaneously [G].

## Shared principles
All methods in this family rely on the differentiability of the volume rendering pipeline with respect to camera pose parameters [G]. The core mechanism involves minimizing a loss function $\mathcal{L}$ with respect to both the NeRF parameters $\Theta$ and the camera parameters $\Pi$ (poses $P$ and optionally intrinsics $K$):

$$ \min_{\Theta, \Pi} \mathcal{L}(\hat{C}(r; \Theta, \Pi), C(r)) $$

where $\hat{C}(r)$ is the rendered color for ray $r$ and $C(r)$ is the ground-truth pixel color [G].

1.  **Ray Casting:** For each pixel $p$ with coordinates $(u, v)$ in image $I_i$, the ray origin $\hat{o}_i$ and direction $\hat{d}_{i,p}$ are computed using the current camera estimates [G]. For a pinhole camera model with focal length $f$, rotation $R$, and translation $t$:
    $$ \hat{o}_i = t $$
    $$ \hat{d}_{i,p} = R \begin{pmatrix} (u - W/2)/f \\ -(v - H/2)/f \\ -1 \end{pmatrix} $$
    where $W$ and $H$ are image width and height [G].

2.  **Differentiable Rendering:** The volume rendering integral is computed via discrete summation (ray marching) [G]. Because the rendering process is fully differentiable, gradients $\nabla_\Pi \mathcal{L}$ can be computed and used to update camera parameters via an optimizer (e.g., Adam, SGD) in lockstep with the NeRF weights [G].

3.  **Joint Optimization:** Separate optimizers or a combined optimizer are typically used to update NeRF weights and pose parameters [G]. Different learning rates are often employed to stabilize convergence, as pose updates can be sensitive to local minima [G].

## Subtopics

### [NeRF with Unknown Camera Parameters](7405-nerf-with-unknown-camera-parameters.md)
This method mitigates reconstruction artifacts caused by imperfect or entirely absent camera parameters by jointly refining camera parameters and radiance field weights during training. Unlike standard NeRF which assumes known camera poses, this approach simultaneously optimizes the neural network parameters $\theta$ and the camera poses $P$ (and optionally intrinsics) by minimizing the photometric error between rendered and ground-truth images. It sets itself apart from siblings like [NoPe-NeRF](8705-nope-nerf.md) by focusing on the fundamental joint optimization of poses and fields without necessarily relying on auxiliary depth priors for the core pose update, though such priors can be integrated.

### [Hybrid 2D/3D Registration Optimization Pipeline](8120-hybrid-2d-3d-registration-optimization-pipeline.md)
This method is a two-stage optimization pipeline for 2D/3D registration that first minimizes a differentiable network similarity loss ($L_N$) for global convergence, then switches to a traditional Gradient-based Normalized Cross-Correlation (Grad-NCC) loss ($L_{GNNC}$) for local refinement. It addresses the trade-off where network-based losses are less sensitive to local textures than traditional image-based methods like Grad-NCC. By combining these, it leverages the global search capability of the network and the local precision of Grad-NCC.

### [NoPe-NeRF](8705-nope-nerf.md)
NoPe-NeRF is a method for training Neural Radiance Fields (NeRF) without precomputed camera poses, addressing the sensitivity of inverse rendering to initial pose errors. It enhances pose estimation accuracy during joint optimization by introducing undistorted monocular depth priors to constrain relative poses between consecutive frames. Unlike methods that rely on external structure-from-motion pipelines, NoPe-NeRF explicitly corrects scale and translation parameters using depth-based losses, making it suitable for challenging camera trajectories where standard NeRF optimization fails.

### [AltNeRF](8763-altnerf.md)
AltNeRF is a framework for creating resilient Neural Radiance Field (NeRF) representations from monocular videos without relying on known camera poses. It solves the problem of suboptimal NeRF reconstruction caused by imprecise initial camera poses and lack of explicit 3D supervision by using an alternating algorithm to harmonize NeRF outputs with self-supervised monocular depth estimation (SMDE) priors. Unlike methods that strictly align rendered depth with depth priors, AltNeRF uses error-tolerant regularization to handle the inherent imprecision of depth estimates, progressively refining both the scene geometry and camera poses through two coupled modules: a Scene Prior Module (SPM) and a Scene Representation Module (SRM).

### [Vision-Only Pose Filtering in a NeRF](10501-vision-only-pose-filtering-in-a-nerf.md)
This method is an optimization-based filtering technique that estimates the 6 Degrees of Freedom (6DoF) pose and velocities of a robot within a Neural Radiance Field (NeRF) using only onboard RGB camera images. It addresses state estimation by treating the problem as recursive Bayesian estimation rather than single-image pose estimation, incorporating system dynamics and propagating uncertainty between timesteps. Unlike sibling methods that jointly optimize pose and NeRF weights or use hybrid registration, this approach treats the NeRF as a fixed nonlinear measurement model and balances a photometric loss against a dynamics-based process loss to provide robust pose estimation with uncertainty quantification.

### [Online Receding Horizon Replanning](10509-online-receding-horizon-replanning.md)
Online Receding Horizon Replanning is a vision-based robot navigation pipeline that combines a trajectory planner and a pose filter in a receding horizon loop to provide dynamic maneuvering through an environment using only an RGB camera for feedback. It solves the problem of navigating a robot equipped with a monocular camera through a pre-trained Neural Radiance Field (NeRF) by continuously re-optimizing the trajectory based on updated state beliefs derived from rendered image comparisons. Unlike static waypoint planners, this method allows the robot to change homotopy classes around obstacles in response to disturbances.

### [NeRF-based Trajectory Optimization](10632-nerf-based-trajectory-optimization.md)
NeRF-based Trajectory Optimization is a planning method for differentially flat systems that optimizes a dense set of flat output waypoints directly using first-order gradient descent. It solves the problem of finding collision-free paths in complex environments by using Neural Radiance Field (NeRF) density as an implicit obstacle representation, replacing the need for closed-form polytopes or explicit mesh extraction. Unlike traditional pipelines that rely on quadratic programs with static, hand-designed waypoints and convex constraints, this method treats waypoint locations as differentiable decision variables, allowing the optimizer to navigate through narrow spaces by minimizing a combined objective of collision probability and control effort.

### [MELON](11909-melon.md)
MELON is a differentiable inverse rendering method that jointly optimizes a Neural Radiance Field (NeRF) and camera poses from a set of unposed images. It solves the problem of local minima in the low-dimensional $SO(3)$ latent space by introducing a "modulo loss" that maps the encoder's output to a quotient space, effectively replicating the latent variables to match the object's rotational symmetries. Unlike adversarial approaches such as GNeRF, MELON uses an encoder-decoder architecture with amortized inference, allowing it to perform ab-initio reconstruction without pose initialization or pre-trained CNNs. Does not require a discriminator.

### [Time-dependent NeRF with Continuous Camera Motion](12399-time-dependent-nerf-with-continuous-camera-motion.md)
This method jointly optimizes a time-dependent Neural Radiance Field (NeRF) and continuous camera motion from monocular video, representing the scene as local Signed Distance Field (SDF) and appearance fields at each time step. Unlike methods that train a single global NeRF mapped via noisy initial transformations, this approach uses local time-dependent representations constrained by consistency losses to avoid local minima. It builds on [Camera Pose and Extrinsic/Intrinsic Optimization](12051-camera-pose-and-extrinsic-intrinsic-optimization.md) by modeling camera motion as continuous velocities rather than discrete pose parameters.

### [Camera Preconditioning](12545-camera-preconditioning.md)
Camera Preconditioning (CamP) is a technique to normalize and decorrelate camera parameters during Neural Radiance Field (NeRF) optimization by transforming the optimization problem from direct camera parameters $\boldsymbol{\phi}_i$ to latent preconditioned parameters $\tilde{\boldsymbol{\phi}}_i$, using a preconditioner matrix $P_i^{-1}$ derived from the covariance of projection derivatives. It addresses issues where parameters are correlated or have different units (e.g., translation in world units vs. focal length in pixels), which causes ill-conditioning in naive optimization. Unlike per-parameter scaling or adaptive optimizers like Adam, CamP decouples highly correlated coefficients by using the full covariance matrix, ensuring that parameter updates are scaled according to their sensitivity to the rendered image.

### [SPARF](12705-sparf.md)
SPARF is a joint pose-NeRF training strategy designed for novel view synthesis from sparse input views (as few as 3) with noisy camera pose estimates. It solves the problems of overfitting and geometric inconsistency inherent in sparse-view regimes by enforcing multi-view geometry constraints, specifically multi-view correspondence and depth consistency losses, rather than relying solely on photometric loss. Unlike sibling methods that optimize poses and NeRF weights using independent per-image photometric supervision, SPARF explicitly connects training views through pixel correspondences to drive convergence to a globally accurate pose and scene solution.

### [Test-Time Two-Stage Optimization](13119-test-time-two-stage-optimization.md)
Test-time two-stage optimization is a post-training procedure that refines camera poses and appearance embeddings on a held-out test set to handle unconstrained image collections with varying lighting and transient objects. It decouples geometric alignment from photometric appearance fitting to prevent overfitting to test-time transients and avoid local minima from noisy initial poses.

### [Joint Pose and Radiance Field Optimization](17928-joint-pose-and-radiance-field-optimization.md)
Joint Pose and Radiance Field Optimization reconstructs a 3D scene from an unposed image collection by simultaneously optimizing the neural radiance field parameters and the camera extrinsic (and optionally intrinsic) parameters [G]. It treats camera poses as learnable variables in the optimization loop, addressing the dependency between pose estimation and scene modeling [G]. This approach builds on [Camera Pose and Extrinsic/Intrinsic Optimization](12051-camera-pose-and-extrinsic-intrinsic-optimization.md) by extending the optimization domain to include the scene representation itself [G].

### [Sync-NeRF Offset Optimization](17949-sync-nerf-offset-optimization.md)
Sync-NeRF Offset Optimization addresses the problem of reconstructing dynamic scenes from multi-view videos that are not temporally synchronized. Unlike standard dynamic NeRFs that assume all cameras capture the same scene moment at a given frame index, this method introduces learnable per-camera time offsets to align the temporal axes of unsynchronized inputs. It sets itself apart by treating synchronization as a differentiable optimization problem, jointly refining camera-specific time shifts alongside the neural radiance field parameters.

#### NeRF Registration
- **Definition:** A rigid NeRF registration method that minimizes a photometric loss between rendered images from two NeRFs, using VF and Normalizing Flows to guide ray sampling and generate novel views [S1].
- **Steps:** Optimize a 6-DoF rigid transformation parameter (rotation and translation) to align the two NeRFs. Minimize a photometric loss (Equation 7 in the full paper) between rendered images from the aligned NeRFs [S1]. Use VF and Normalizing Flows to sample novel camera viewpoints and guide ray sampling during optimization [S1].
- **Parameters:** Learnable scale factor (added to the 6-DoF parameters to handle unknown scale and illumination changes between scenes) [S1].
- **Pitfalls:** Photometric loss is susceptible to inaccuracies on textureless surfaces. High symmetry can cause convergence to a partially accurate solution that deviates by 180° from the true solution [S1]. Partial overlap or moving objects are not explicitly handled and may cause failure [S1].

#### Progressive Camera Pose Generation
- **Definition:** A training strategy that gradually increases the angular distance of sampled target viewpoints from source views to stabilize optimization [S2, unofficial].
- **Steps:** Sample noise uniformly from interval $[-\beta, +\beta]$ and add it to original Euler rotation angles of input view poses [S2, unofficial].
- **Parameters:** Parameter $\beta$: Grows linearly from 3 to 9 degrees throughout the course of optimization [S2, unofficial].

#### NeRF Pose Optimization
- **Definition:** Formulates pose reconstruction as an inverse problem by optimizing the pose instead of network parameters given a pre-trained NeRF [S3].
- **Steps:** Use the photo-metric loss Eq. 6 to optimize the pose. Use an interest-point detector and perform interest region-based sampling [S3].

#### Camera Pose Optimization and Perturbation
- **Definition:** Two CameraOptModule instances: one for random pose perturbation during training, and one for learnable pose adjustment, both applied per image [S4, unofficial].
- **Steps:** Initialize perturbation module with random noise scaled by `cfg.pose_noise`. Initialize adjustment module with zero parameters to ensure neutral initial pose [S4, unofficial]. During training, apply perturbation to `camtoworlds` if `cfg.pose_noise > 0`: `camtoworlds = self.pose_perturb(camtoworlds, image_ids)` [S4, unofficial]. Apply learnable adjustment to `camtoworlds` if `cfg.pose_opt` is enabled: `camtoworlds = self.pose_adjust(camtoworlds, image_ids)` [S4, unofficial].
- **Parameters:** `cfg.pose_opt_lr`: Base learning rate for pose adjustment; actual LR is `cfg.pose_opt_lr * sqrt(batch_size)`. `cfg.pose_opt_reg`: Weight decay for the pose optimizer. `cfg.pose_noise`: Magnitude of random pose perturbation applied during training [S4, unofficial].

## Background
The problem of optimizing camera poses alongside NeRF parameters originated from the need to remove the dependency on Structure-from-Motion (SfM) pipelines like COLMAP, which can fail on textureless regions or dynamic scenes [G]. Early work such as NeRF– (February 2021) jointly estimated NeRF model parameters and camera parameters, allowing for end-to-end radiance field construction [S3]. Subsequent methods like iNeRF (December 2020) formulated pose reconstruction as an inverse problem, optimizing pose instead of network parameters given a pre-trained NeRF using photometric loss and interest-point sampling [S3]. More recent approaches have introduced depth priors, alternating optimization schemes, and continuous motion models to handle increasingly challenging scenarios such as sparse views, unsynchronized multi-view videos, and dynamic scenes [G].

## Sources
[S1] VF-NeRF: Viewshed Fields for Rigid NeRF Registration, https://doi.org/10.1007/978-3-031-73027-6_10, fetched 2026-10-26
[S2] GeCoNeRF: Few-Shot Neural Radiance Fields via Geometric Consistency, https://core.ac.uk/works/309257742, fetched 2026-11-01 (unofficial)
[S3] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S4] llazzaroni/AugSplat, https://github.com/llazzaroni/AugSplat, fetched 2026-10-27 (unofficial)

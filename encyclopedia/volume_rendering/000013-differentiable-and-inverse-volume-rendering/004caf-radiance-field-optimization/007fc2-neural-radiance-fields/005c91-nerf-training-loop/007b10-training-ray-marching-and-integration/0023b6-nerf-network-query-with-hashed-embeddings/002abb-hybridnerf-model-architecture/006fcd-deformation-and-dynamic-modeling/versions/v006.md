# Deformation and Dynamic Modeling

Also called: Dynamic NeRF, 4D Neural Rendering, Spatiotemporal Radiance Fields [S2, unofficial][S3, unofficial]

## Overview
Deformation and Dynamic Modeling extends static neural radiance fields to render scenes that change over time, solving the problem of reconstructing dynamic 3D environments from video sequences [G]. It sets itself apart from static methods by introducing time as an explicit input or modeling deformation fields, distinguishing it from siblings like [D-MiSo](6877-d-miso.md) which use explicit Gaussian primitives, [Space-time Neural Irradiance Fields](17161-space-time-neural-irradiance-fields.md) which map spatiotemporal locations directly to irradiance, and [Dynamic NeRF](21867-dynamic-nerf.md) which employs deformation or flow fields [S2, unofficial][S3, unofficial].

## Shared principles
All methods in this family share the goal of rendering a scene at a specific time $t$ given a camera pose [G]. The core mechanism involves extending the static radiance field representation $F(x, d) \rightarrow (c, \sigma)$ to a spatiotemporal domain [S2, unofficial].
1. **Time Input:** Time $t$ is introduced as an additional input to the neural network, typically normalized to $[-1, 1]$ or $[0, 1]$ [S2, unofficial].
2. **Canonical vs. Deformed Space:** Methods generally operate in one of two paradigms:
   * **Implicit:** The network directly maps $(x, t, d) \rightarrow (c, \sigma)$, learning the appearance and density at time $t$ directly [S2, unofficial].
   * **Explicit:** A deformation field or scene flow predicts offsets $\delta x$ such that the canonical coordinate is $x_{canon} = x + \delta x(t)$, which is then queried by the static radiance field [S2, unofficial].
3. **Temporal Consistency:** To resolve the motion-appearance ambiguity inherent in single-video reconstruction, auxiliary losses are often required, such as temporal photoconsistency, cycle consistency, or optical flow supervision [S2, unofficial][S3, unofficial].
4. **Disocclusion Handling:** Dynamic scenes introduce disocclusions (regions visible at one time but not another) [S2, unofficial]. Methods handle these by separating static and dynamic components [S2, unofficial], or by predicting disocclusion weights as detailed in [Neural Scene Flow Fields (NSFF)](21905-neural-scene-flow-fields-nsff.md).

## Subtopics

### [D-MiSo](6877-d-miso.md)
D-MiSo is a dynamic 3D Gaussian Splatting method that addresses temporal consistency and deformation modeling by decoupling global and local motion. It distinguishes itself from sibling methods like [Dynamic NeRF](21867-dynamic-nerf.md) by utilizing a hierarchical Gaussian structure controlled by sparse trajectories, rather than implicit neural deformation fields or dense flow fields. It solves the problem of coherent dynamic scene reconstruction from monocular or casual video inputs by separating the scene into CoreGaussians for global transformation and Sub-Gaussians for local detail.

### [Space-time Neural Irradiance Fields](17161-space-time-neural-irradiance-fields.md)
Space-time Neural Irradiance Fields (ST-NIF) is a method for rendering free-viewpoint videos from a single monocular RGB-D video stream by learning a 4D spatiotemporal radiance field. It extends the static NeRF representation by introducing time $t$ as an explicit input to the neural network, allowing the model to predict color and density for dynamic scenes. Unlike sibling methods that rely on explicit deformation fields or scene flow to warp canonical coordinates, ST-NIF directly maps spatiotemporal locations to irradiance, relying on carefully designed auxiliary losses to resolve the severe motion-appearance ambiguity inherent in single-view dynamic reconstruction.

### [Dynamic NeRF](21867-dynamic-nerf.md)
Dynamic NeRF is a variation of NeRF designed to operate on dynamic 3D objects by explicitly considering rigid and non-rigid motion of the target. It constructs a 3D model based on a camera moving around the object. It sets itself apart from static NeRF by introducing time as an explicit input and employing deformation or flow fields to handle motion, distinguishing it from siblings like [D-MiSo](6877-d-miso.md) which focus on mesh coupling or [Neural Scene Flow Fields (NSFF)](21905-neural-scene-flow-fields-nsff.md) which emphasizes scene flow fields.

### [Neural Scene Flow Fields (NSFF)](21905-neural-scene-flow-fields-nsff.md)
Neural Scene Flow Fields (NSFF) is a dynamic radiance field method that reconstructs dynamic scenes from monocular video by explicitly predicting 3D scene flow and disocclusion weights. It distinguishes itself from sibling methods by combining a static scene representation with a dynamic one to leverage multi-view constraints in static regions, while using predicted forward/backward scene flow to handle temporal consistency and disocclusions via unsupervised confidence weights. Unlike methods that only predict deformation offsets, NSFF directly outputs scene flow vectors and disocclusion masks to regularize the optimization. It models dynamic scenes as time-varying continuous functions of appearance, geometry, and 3D scene motion.

### [Gaussian Splatting Deformation](22469-gaussian-splatting-deformation.md)
Gaussian Splatting Deformation extends static 3D Gaussian Splatting to render dynamic scenes by predicting time-dependent transformations for a canonical set of Gaussians. It sets itself apart from sibling NeRF-based methods (e.g., [Dynamic NeRF](21867-dynamic-nerf.md)) by operating on explicit, rasterizable primitives rather than implicit volumetric fields, and from cage-based proxies by often using direct neural deformation fields or sparse control points to drive per-Gaussian parameter updates.

### Unified Static-Dynamic Representation
*   **Definition:** A unified representation for static and dynamic scenes where static scenes are treated as a zero-motion special case of the dynamic representation, allowing shared appearance, compression, density-control, and rendering pipelines [S1, unofficial].
*   **Steps:**
    *   Construct second-order Gaussian motion for dynamic primitives [S1, unofficial].
    *   Use learnable temporal support for dynamic primitives [S1, unofficial].
    *   Create a binary static-dynamic partition to separate primitives into static and dynamic subsets [S1, unofficial].
    *   Enable continuous-time modeling without runtime deformation networks [S1, unofficial].
*   **Parameters:** Each dynamic Gaussian requires only eight additional temporal scalars for motion modeling [S1, unofficial].

### Explicit Deformation Field
*   **Definition:** Uses a separate deformation field that can map from the deformed space to a canonical space where the NeRF is embedded [S2, unofficial]. This can be thought of as space warping or scene flow [S2, unofficial].
*   **Steps:**
    *   Shoot straight rays into deformed space [S2, unofficial].
    *   Bend them into the canonical scene, usually by regressing per-point offsets for points on the straight ray using a coordinate-based MLP that is conditioned on the deformation [S2, unofficial].

### STaR (Scene Decomposition)
*   **Definition:** A method that takes multi-view RGB videos as input and decomposes the scene into a static and a dynamic volume [S3, unofficial].
*   **Pitfalls:** Currently only supports one object in motion [S3, unofficial].

### NeRF with Deformation Fields
*   **Definition:** A method that uses a deformation MLP to model scene flow and integrates it across time to obtain the final deformation [S3, unofficial].

### DNRF
*   **Definition:** A method focusing on 4D avatars that imposes a strong inductive bias by including a deformable face model into the pipeline [S3, unofficial].

### Skeleton-NeRF
*   **Definition:** A method for 3D reconstruction and representation of human bodies developed based on traditional human armature animation deformation, trained based on a blending weight field that produces a deformation field [S4, unofficial].
*   **Steps:**
    *   For each frame $t$, extract a query point $x$ in the observation space [S4, unofficial].
    *   Infer the blend weight $w(x)$ for point $x$ using a neural blend weight field conditioned by a latent code $\Psi_t$ [S4, unofficial].
    *   Process in canonical space: Input appearance code $c_t$ and viewing direction $v$ into the NeRF network [S4, unofficial].
    *   NeRF network outputs rendered volume, density, and color [S4, unofficial].
    *   Use the neural blend weight field $w_{canonical}(x')$ network to learn the animation of NeRF in canonical space to gain dynamic rendering [S4, unofficial].
*   **Formula:** $x' = \sum_{i=1}^n w_i(x) T_i x$, where $x'$ is the transformed point in canonical space, $w_i(x)$ is the blend weight, and $T_i$ represents the viewing direction/transformation [S4, unofficial].

## Background
The concept of dynamic neural rendering emerged as an extension of the original NeRF framework [S3, unofficial]. Early approaches like Space-time Neural Irradiance Fields (ST-NIF) introduced time as an explicit input to the neural network, enabling the prediction of color and density for dynamic scenes from monocular RGB-D video [S2, unofficial][S3, unofficial]. Subsequent methods such as D-NeRF and NeRFlow introduced deformation fields to model scene flow, allowing for the reconstruction of non-rigidly deforming objects [S2, unofficial][S3, unofficial]. The field has since expanded to include explicit representations like Gaussian Splatting variants (e.g., Mobile-4DGS) and specialized applications such as avatar reconstruction (DNRF, Skeleton-NeRF) [S1, unofficial][S3, unofficial][S4, unofficial].

## Sources
[S1] Mobile-4DGS: Unified Static-Dynamic Real-time Mobile Gaussian Splatting, https://arxiv.org/abs/2610.05289, fetched 2026-10-29 (unofficial)
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S4] Dynamic NeRF: A Review, https://doi.org/10.48550/arXiv.2405.08609, fetched 2026-10-27 (unofficial)
[S5] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)

# Optimization Schedule and Densification

Also called: Training Schedule, Densification Strategy, Primitive Growth Control

## Overview
This family defines the temporal scheduling of Gaussian primitive creation (densification) and removal (pruning) during the optimization of 3D Gaussian Splatting (3DGS) [Parent]. It solves the problem of balancing reconstruction fidelity against computational cost by controlling the number of primitives over time, ensuring that high-frequency details are only added after low-frequency structures are established [G]. It sets itself apart from sibling methods by focusing on the *schedule* and *configuration* of these operations (e.g., learning rates, iteration counts, loss weights) rather than the specific geometric criteria for splitting or cloning [16385-training-configuration-and-hyperparameters.md].

## Shared principles
All methods in this family operate on the standard 3DGS primitive representation [Parent]:
*   Position $\mathbf{p}_i \in \mathbb{R}^3$ [G]
*   Scale $\mathbf{s}_i \in \mathbb{R}^3$ [G]
*   Rotation $\mathbf{q}_i \in \mathbb{R}^4$ (quaternion) [G]
*   Opacity $\alpha_i \in [0, 1]$ [G]
*   Color coefficients $\mathbf{c}_i$ (Spherical Harmonics) [G]

The core mechanism involves calculating an importance score or error metric for each Gaussian and removing those below a threshold or ranking [G]. Methods typically employ a "concave-up" growth curve for primitives, where growth accelerates over time, synchronized with increasing rendering resolution to fit high-frequency details only after low-frequency structures are established [G].

## Subtopics

### [Error-Driven 2D Gaussian Training](13985-error-driven-2d-gaussian-training.md)
[13985-error-driven-2d-gaussian-training.md] is a densification strategy that initializes new 3D Gaussian primitives by first optimizing 2D Gaussian kernels in image space using a differentiable rasterizer, then back-projecting them into 3D world space. It addresses the difficulty of reconstructing complex specular radiance and high-frequency details by leveraging pre-rendered images as fixed backgrounds during the initialization phase. Unlike standard densification which adds 3D primitives directly, this method operates in the 2D image domain to align with pixel-level errors before mapping back to 3D.

### [Training Configuration and Hyperparameters](16385-training-configuration-and-hyperparameters.md)
[16385-training-configuration-and-hyperparameters.md] defines the specific hyperparameters, optimization schedules, and training protocols required to stabilize and converge 3D Gaussian Splatting (3DGS) models across various downstream tasks. It addresses the problem of training instability, particularly when optimizing geometry and semantics simultaneously, or when initializing Gaussians from sparse Structure-from-Motion (SfM) point clouds. It sets apart from general densification strategies by focusing on the *configuration* of the optimizer (learning rates, batch sizes, iteration counts) and the *phasing* of loss components, rather than the structural modification of the Gaussian primitives themselves.

### [Optimization Scheduling and Complexity Control](19900-optimization-scheduling-and-complexity-control.md)
[19900-optimization-scheduling-and-complexity-control.md] focuses on accelerating the training process by managing the complexity of the optimization loop. It addresses the high computational cost of standard 3DGS training by introducing strategies such as learned initialization, adaptive densification, and efficient gradient accumulation. It sets apart from other methods by potentially using neural networks to predict densification needs or by decoupling the resolution of the rendering from the densification schedule to reduce early-stage computation.

### QuickSplat Optimization Process
- [S1] An optimization framework for 3D Gaussian Splatting that uses learned networks for initialization, densification, and parameter updates to accelerate surface reconstruction.
- [S1] Iterate for $t = 0$ to $T - 1$. Reset gradient accumulator $\nabla G_t \leftarrow 0$.
- [S1] For all images, compute rendering loss $L$, compute gradient $\delta G_t$, and accumulate: $\nabla G_t \leftarrow \nabla G_t + \delta G_t$.
- [S1] Generate new Gaussians $\hat{G}_t$ using a densifier network $f_D$ on current Gaussians $G_t$, accumulated gradients $\nabla G_t$, and time step $t$: $\hat{G}_t \leftarrow f_D(G_t, \nabla G_t, t)$.

### Normal Gradient Based Densification
- [S2] A densification criterion to improve normal recovery in thin regions by introducing an additional densification criterion on the gradient of normals, beyond the vanilla 3DGS gradient of view space points.
- [S2] An additional densification criterion for 3D Gaussians that improves normal recovery in thin regions by densifying Gaussians whose normal gradient exceeds a threshold $T_n$.
- [S2] Densify Gaussians whose normal gradient exceeds a threshold $T_n$.
- [S2] $T_n$: The threshold for normal gradient magnitude used to trigger densification. Typical value: $2 \times 10^{-9}$.

### Global-to-local densification
- [S3, unofficial] A densification strategy that decouples split and clone operations across densification phases to accelerate optimization. It uses split for global spread at low resolution and suppresses clone, then reintroduces clone for local refinement at full resolution.
- [S3, unofficial] Calculate the norm of the average position gradient of each Gaussian primitive every 100 iterations.
- [S3, unofficial] If the gradient norm exceeds a predefined threshold, check the maximum scale of the Gaussian primitive.
- [S3, unofficial] If the maximum scale exceeds a given scale threshold, split the Gaussian into smaller components.
- [S3, unofficial] Otherwise, clone the Gaussian with the same parameters.
- [S3, unofficial] During low-resolution training, promote Gaussian primitives' global spread with the split operation and suppress clone operations to prevent premature local clustering.
- [S3, unofficial] When transitioning to full-resolution training, reintroduce clone operations to refine high-frequency details.
- [S3, unofficial] Gradient calculation frequency: 100 iterations.
- [S3, unofficial] Unlike standard 3DGS which applies split and clone simultaneously, this method decouples them across phases (global vs local) to address inefficient spatial spread and redundant primitives.

### Resolution Guided Primitive Scheduler
- [S4] $P_{fin}^{(i)} = \max(P_{fin}^{(i-1)}, \gamma \cdot P_{fin}^{(i-1)} + \eta \cdot P_{add})$, where $P_{add}$ is the number of primitives densified in step $i$. $P_{fin}^{(0)}$ is initialized as $5 \cdot P_{init}$.
- [S4] Power factor in primitive growth: Starts at 2 and gradually decreases to 1 along the optimization process to suppress early growth and encourage mid-stage growth.
- [S4] Hyperparameter $\gamma$: Momentum decay factor for primitive budget. Default value: 0.98.
- [S4] Hyperparameter $\eta$: Force scaling factor for primitive budget. Default value: 1.
- [S4] Resolution modulation: The continuous scalar $r(i)$ is modulated to $\lfloor r(i) \rfloor$ in practice to encourage faster primitive growth.
- [S4] Too much primitive growth at the end of optimization results in poor convergence. Mitigated by the concave-up scheduling function and momentum-based budgeting.

### Loss Function Ablation
- [S5] Conduct ablation study on additional losses added in the first stage of the optimization pipeline.
- [S5] Removing planarity loss ($L_{planarity}$) causes Gaussians to form radial spikes pointing toward the scene's center, resulting in noisier reconstruction and degraded perceptual quality.
- [S5] Turning off shell loss ($L_{shell}$) relaxes geometric constraints on background Gaussians, resulting in slightly increased SSIM compared to planarity ablation, but introduces blurry backgrounds and decreased visual fidelity.

### Custom Pruning for Background
- [S5] Disable the original size-based pruning heuristic (which deletes large Gaussians in screen/world space) to preserve large distant background Gaussians.
- [S5] Count the times each Gaussian is rendered using indices returned from the rendering step.
- [S5] Remove any Gaussian with a visibility count equal to zero.

### Handling Dynamic Unbalanced Workloads
- [S6] A phenomenon in distributed 3DGS where render intensity varies due to natural scene sparsity, varying Gaussian densities (e.g., sky vs. tree), and dynamic changes during training.
- [S6] Account for workload changes caused by 3D position and co-variance parameter updates affecting Gaussian coverage of pixels.
- [S6] Account for workload changes caused by opacity parameter updates affecting the number of Gaussians contributing to each pixel.
- [S6] Recognize that densification targets areas under construction, causing Gaussians from different regions to densify at varying rates, making workloads more unbalanced at the beginning of training.

### Keyframe Selection and Offloading for Online Optimization
- [S7] During online optimization, sample keyframes using a probability proportional to the number of leaf Gaussians currently in the active set that were generated by that keyframe.
- [S7] Remove keyframes that contribute less than 5% of the maximum contribution by offloading them to the CPU, which automatically optimizes intermediate hierarchy nodes without explicit post-optimization.
- [S7] Minimum keyframe count = 50: ensures sufficient context and allows optimization of intermediate hierarchy nodes.
- [S7] Frames that mostly see offloaded primitives or keyframes that only see leaf/small Gaussians are avoided by the probability-based selection and offloading scheme.

## Background
The standard 3D Gaussian Splatting method [Parent] introduced a fixed schedule for densification (splitting and cloning) and pruning based on position gradients and opacity thresholds [G]. Subsequent research has identified issues with this rigid schedule, such as redundant primitives, slow convergence, and instability in semantic or sparse-view tasks. Methods like QuickSplat [S1] and DashGaussian [S4] propose learned or momentum-based scheduling to accelerate training. Other works, such as those addressing normal recovery [S2] or global-to-local refinement [S3, unofficial], modify the densification criteria to improve geometric fidelity. Background reconstruction methods [S5] require custom pruning to preserve large-scale structures. Distributed training approaches [S6] must handle dynamic workload imbalances caused by the non-uniform distribution of Gaussian primitives. Online reconstruction methods [S7] require keyframe selection strategies to maintain consistency.

## Sources
[S1] QuickSplat: Fast 3D Surface Reconstruction via Learned Gaussian Initialization, https://doi.org/10.1109/ICCV51701.2025.02585, fetched 2026-10-29
[S2] Relightable 3D Gaussians: Realistic Point Cloud Relighting with BRDF Decomposition and Ray Tracing, https://doi.org/10.1007/978-3-031-72995-9_5, fetched 2026-10-26
[S3] Decomposing Densification in Gaussian Splatting for Faster 3D Scene Reconstruction, https://doi.org/10.48550/arXiv.2507.20239, fetched 2026-10-30 (unofficial)
[S4] DashGaussian: Optimizing 3D Gaussian Splatting in 200 Seconds, https://doi.org/10.1109/cvpr52734.2025.01041, fetched 2026-10-31
[S5] EnvMap-GS: two-stage outdoor Gaussian reconstruction with background-to-environment map baking, https://doi.org/10.1007/s00371-026-04593-w, fetched 2026-10-29
[S6] On Scaling Up 3D Gaussian Splatting Training, https://doi.org/10.1007/978-3-031-91989-3_2, fetched 2026-10-26
[S7] Immediate 3D Gaussian Splat Reconstruction of Unordered Input with Global Consistency, https://doi.org/10.1145/3799902.3811167, fetched 2026-10-26

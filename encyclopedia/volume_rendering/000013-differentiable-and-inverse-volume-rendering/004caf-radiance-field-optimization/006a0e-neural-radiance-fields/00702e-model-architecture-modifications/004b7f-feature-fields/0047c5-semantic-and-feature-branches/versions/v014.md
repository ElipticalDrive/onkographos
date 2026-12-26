# Semantic and Feature Branches

Also called: Feature Fields, Distilled Feature Fields, Semantic NeRF, Opacity Fields, Feature Volume Fusion

## Overview
Semantic and Feature Branches extend the standard NeRF formulation by predicting arbitrary per-point feature signals $\mathbf{f}$ in addition to density $\sigma$ and color $\mathbf{c}$ [S1]. This allows the network to encode semantic labels, geometric properties, or high-dimensional descriptors that can be supervised by 2D feature maps or teacher networks [S1]. Unlike standard NeRF which only renders color, these methods enable applications such as zero-shot segmentation, pose estimation, gaze redirection, and multi-view 3D detection by integrating these features into the volume rendering equation [S1, S2, S4, S7].

## Shared principles
The baseline NeRF architecture [Parent](11313-model-architecture-modifications.md) defines a continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$, where $\mathbf{x} \in \mathbb{R}^3$ is the spatial position, $\mathbf{d} \in \mathbb{R}^3$ is the viewing direction, $\sigma$ is the volume density, and $\mathbf{c}$ is the view-dependent color [G]. Feature Fields extend this by modifying the output space to predict arbitrary per-point feature signals $\mathbf{f}$ alongside density and color [S1].

The volume rendering equation for a ray $\mathbf{r}$ is generalized to integrate these features alongside density and color [G]. Supervision is achieved by reprojecting the predicted 3D features onto the 2D image plane and comparing them to corresponding 2D feature maps, mirroring the color reconstruction process [S1].

## Subtopics

### [PI-NeRF](12124-pi-nerf.md)
PI-NeRF is a framework that integrates NeRF with invertible neural networks (INN) to directly output the 6-DoF pose of a given image without pose initialization or iterative optimization, solving the inverse problem of view synthesis. It differs from existing NeRF-based pose estimation methods (like iNeRF and pNeRF) by directly outputting the pose without iterative optimization or initial pose, whereas existing methods rely on synthesizing images from a number of poses or iterative optimization, which is time-consuming and sensitive to initial poses.

### [NeRF2Points](12125-nerf2points.md)
NeRF2Points generates large-scale, geometrically consistent RGBD point clouds from street-view radiance fields by separating road and street scene modeling and merging them via rigid transformation. It addresses pavement collapse and floating artifacts common in standard NeRF methods when applied to sparse, large-scale street data where weak textures (roads) are overshadowed by high-frequency details (buildings). Unlike siblings like [PI-NeRF](12124-pi-nerf.md) which focus on instance-aware rendering, NeRF2Points specifically targets structural integrity through Layered Perception and Integrated Modeling (LPiM) and Geometric-Aware Consistency Regularization (GAC).

### [GazeNeRF](12127-gazenerf.md)
GazeNeRF is a 3D-aware gaze redirection method that reformulates the task as a neural volume rendering problem [GazeNeRF](12127-gazenerf.md). It uses a two-stream MLP architecture to separately predict volumetric features for the face and eye regions, allowing for rigid 3D rotation of the eye features to achieve gaze redirection while preserving identity [GazeNeRF](12127-gazenerf.md). Unlike 2D methods that apply weak rotation priors to mixed features, GazeNeRF explicitly models the 3D nature of eyeball rotation and face deformation via separate volumetric streams [GazeNeRF](12127-gazenerf.md). It differs from EyeNeRF by focusing on gaze redirection accuracy and using disentangled feature streams with explicit 3D rotation, whereas EyeNeRF focuses on high-fidelity rendering and relighting quality [GazeNeRF](12127-gazenerf.md).

### [NeRF-SeCom](24568-nerf-secom.md)
NeRF-SeCom is a semantic communication framework for transmitting 3D human face content over rate-constrained links by leveraging Neural Radiance Fields (NeRF). It improves visualization quality while minimizing overhead by pre-training a shared NeRFBlendShape-based facial knowledge base and transmitting only essential semantic expression features rather than raw 3D data. Unlike sibling methods that optimize rendering or point clouds, NeRF-SeCom focuses on the transmission protocol, using feature selection and LSTM-based prediction to adapt to bandwidth constraints.

### Distilled Feature Field (DFF)
A method that extends NeRF by adding a feature branch outputting a 3D feature vector $\mathbf{f}(\mathbf{x})$ to describe semantics, supervised by distilling a 2D teacher network (e.g., LSeg, DINO) via volume rendering [S1]. For a 3D coordinate $\mathbf{x}$, the network outputs density $\sigma(\mathbf{x})$, color $\mathbf{c}(\mathbf{x}, \mathbf{d})$, and feature vector $\mathbf{f}(\mathbf{x})$ [S1]. Volume rendering of the feature field is performed via:
$$
\hat{F}(\mathbf{r}) = \sum_{k=1}^{K} \hat{T}_k \alpha(\sigma(\mathbf{x}_k)\delta_k) \mathbf{f}(\mathbf{x}_k)
$$
where $\hat{T}_k$ is the accumulated transmittance [S1]. The model minimizes the difference between rendered features $\hat{F}(\mathbf{r})$ and the teacher's features $\mathbf{f}_{img}(I, \mathbf{r})$ using a feature loss $L_f$ with weight $\lambda = 0.04$ [S1]. Stop-gradient is applied to density $\sigma$ in the rendering of features to prevent inconsistent supervision from harming geometry reconstruction [S1]. The teacher network is a pretrained pixel-level image encoder, specifically clip-ViT-B-32-multilingual-v1 [S1]. Unlike SemanticNeRF which outputs closed-set label probabilities, DFF outputs a continuous feature vector $\mathbf{f}(\mathbf{x})$ to enable zero-shot segmentation with open-set text labels [S1].

### Neural Perceptual Fields (NePeRF)
A variant of feature field distillation where the weight for the feature loss term $\lambda_f$ is set to 0.04 to balance it against the color loss [S1].

### Object Segmentation Component
A component that generates view-consistent object masks for all views from a single user-annotated mask, using depth information and a region encoding concept [S2]. The network introduces 'area encoding' for each sampling point in the NeRF model, representing the probability that the sampling point belongs to the occluded area [S2]. It constrains the generation of correct area encoding by correctly modeling the geometry of the scene using the depth prior from the NeRF component [S2]. It obtains semantic information of whether sampling points belong to occluded areas under the guidance of the given mask [S2]. It generates view-consistent segmentation results (masks $M$) for all views [S2].

### Feature Volume Fusion
A technique to combine feature volumes from different scenes or objects into a single composition without artifacts [S3]. For each voxel coordinate shared across original scenes, it selects the feature vector with the maximum L2 norm [S3]. It uses the selected feature vector to render the fused scene, achieving tight contact between objects from different scenes [S3]. The L2 norm of the feature vector correlates with the color and density information carried by each voxel [S3]. It is used to fuse feature volumes for objects from different datasets, such as combining LLFF vase/stand volumes with AXYZ human subject volumes [S3].

### Opacity Field Estimation for Detection
Opacity field models scene geometry as probability of object presence (1.0 if opaque) [S4]. It shares the G-MLP learned in the NeRF branch with the detection branch [S4]. Input augmented volume features of 3D detection into the shared G-MLP [S4]. Transform density to opacity: since ray direction and point distance are undefined in the undirected volume, exploit uniform voxel distribution to cancel constant $\delta_t$. Compute opacity: $\alpha(\mathbf{p}) = 1 - \exp(-\sigma(\mathbf{p}))$ [S4]. Multiply opacity field with feature grid for 3D detection: $\alpha(\mathbf{p}) \times V_{avg}(\mathbf{p})$ [S4]. Density output from G-MLP: $\sigma(\mathbf{p}) = \text{G-MLP}(\bar{V}(\mathbf{p}), \gamma(\mathbf{p}))$, where $\mathbf{p}$ is the center position of each voxel in the detection volume, $\sigma(\mathbf{p}) \in [0, \infty]$ [S4].

### DAP-NeRF
Particle removal and resampling are performed every 2,000 training steps [S5]. Static feature grid $G_S$ and dynamic feature grid $G_D$ resolution: $160^3$ [S5]. Number of particles: 200,000 for synthetic datasets, 500,000 for real-scene datasets [S5]. Feature dimension $C$ for both particle and voxel features: 12 [S5]. Network width: 256 [S5]. Positional encoding frequency $\nu$: 10 for $(x, y, z)$, 4 for view direction $\mathbf{d}$, 8 for time $t$ [S5]. Particle removal thresholds: alpha value $\epsilon_\alpha = 0.0001$, trajectory length $\epsilon_{traj} = 0.1$ [S5]. Random resampling radius: 0.1 times the voxel length of the feature grids [S5]. Optimizer: Adam with $\beta = (0.9, 0.99)$ [S5]. Minibatch size: 4,096 rays [S5]. Learning rate for particle features: 0.005 [S5]. Learning rate for motion predictor network $\phi_m$: 0.001 [S5]. Total training iterations: 60,000 [S5]. Learning rate decay: exponential schedule, final decay factor 0.1 [S5]. Loss weights from equation (15): $w_1 = 0.01$, $w_2 = 0.001$, $w_3 = 0.01$, $w_4 = 0.01$ [S5].

### Self-Conditioned NeRF (SCNeRF)
A method leveraging features from a pretrained VGG network to guide radiance field training in sparse-view settings, using two modifications: local feature descriptor constraints and explicit feature-conditioned color prediction [S6]. Modification 1: Extract feature maps $F_{gt}$ from sparse input images using a pretrained VGG model (trained on ImageNet) [S6]. For a 3D point $p_i = (x, y, z)$, predict a bottleneck feature $b_i$ using network $M_b$: $b_i = M_b(p_i)$ [S6]. Predict a prior feature $f_i$ for the 3D point based on the shared bottleneck feature using network $M_f$: $f_i = M_f(b_i)$ [S6]. Obtain rendered feature $F(\mathbf{r})$ by volume rendering and minimize L2 loss between rendered features and extracted features $F_{gt}(\mathbf{r})$: $L_f = || F(\mathbf{r}) - F_{gt}(\mathbf{r}) ||_2$ [S6]. Modification 2: Explicitly constrain the relation between feature descriptors and color predictions by conditioning the color prediction network on the learned prior feature $f_i$ [S6]. Pretrained network: VGG trained on ImageNet [S6]. Unlike DietNerf which constrains learning in unobserved views with image-level loss, this method supervises the learning process in training views with pixel-level loss [S6].

### Invertible Neural Module (INM)
A bidirectional converter between ray features/representations and pixel features, consisting of two INNs (INN1 and INN2) [S7]. Ray Representation Construction: Convert ray $\mathbf{r}_u$ to Plücker coordinates $\mathbf{r}_{plu} = [\mathbf{d}_u, \mathbf{m}_u] \in \mathbb{R}^6$ where $\mathbf{m}_u = \mathbf{o}_u \times \mathbf{d}_u$ [S7]. Calculate endpoint $\mathbf{e}_u = \mathbf{r}_u(\sigma_r)$ [S7]. Define representation $\mathbf{r}_u = [\mathbf{r}_{plu}, \mathbf{e}_u, \mathbf{e}_u]$ [S7]. Forward Path: Input ray feature $\mathbf{f}_{r_u}$ and ray representation $\mathbf{r}_u$ [S7]. Encode ray via INN1: $\mathbf{r} = \text{INN1}(\mathbf{r}_u)$ [S7]. Output pixel feature $\mathbf{f}_u$ (implied mapping from $\mathbf{f}_{r_u}$ and $\mathbf{r}$) [S7]. Reverse Path: Input pixel feature $\mathbf{f}_u$ [S7]. Decode via INN2 inverse: $[\mathbf{r}', \mathbf{f}_{r'}] = \text{INN2}^{-1}(\mathbf{f}_u)$ [S7]. Decode ray via INN1 inverse: $\mathbf{r}' = \text{INN1}^{-1}(\mathbf{r}')$ [S7]. Output ray representation $\mathbf{r}'_u$ and ray feature $\mathbf{f}_{r'_u}$ [S7]. INN1: Used to encode the ray. Sub-networks are MLPs [S7]. INN2: Consists of 3 invertible blocks, each sub-network is an MLP [S7].

### NeRF-SOS
Generate feature tensors from color patches rendered by the model using a self-supervised pretrained framework [S8]. Use the generated features to create volumes for appearance-segmentation [S8]. Apply contrastive losses to correlate appearance-segmentation and geometry-segmentation [S8].

### Feature-Realistic Fusion
Fuse general features learned from EfficientNet into the NeRF representation [S8]. Operate incrementally in real-time using a SLAM backend to manage exploration of new, unobserved scene regions [S8].

## Background
The concept of feature fields in NeRF originated from the need to go beyond color rendering for tasks like segmentation and editing. Distilled Feature Fields (DFF) introduced the idea of distilling 2D teacher network features into a 3D feature field for zero-shot segmentation [S1]. Subsequent works expanded this to include semantic labels [S1], object segmentation via area encoding [S2], and feature volume fusion for scene manipulation [S3]. The integration of feature branches has also been applied to pose estimation via invertible neural modules [S7], gaze redirection [GazeNeRF](12127-gazenerf.md), and 3D detection via opacity fields [S4].

## Sources
[S1] Decomposing NeRF for Editing Via Feature Field Distillation, https://doi.org/10.52202/068431-1694, fetched 2026-10-26
[S2] 3D Scene De-occlusion in Neural Radiance Fields: A Framework for Obstacle Removal and Realistic Inpainting, https://doi.org/10.1145/3664647.3681429, fetched 2026-11-01
[S3] Control-NeRF: Editable Feature Volumes for Scene Rendering and Manipulation, https://arxiv.org/abs/2204.10850, fetched 2026-10-26
[S4] NeRF-Det: Learning Geometry-Aware Volumetric Representation for Multi-View 3D Object Detection, https://doi.org/10.1109/iccv51070.2023.02131, fetched 2026-10-30
[S5] Dynamic Appearance Particle Neural Radiance Field, https://doi.org/10.1109/tcsvt.2025.3540792, fetched 2026-11-05
[S6] AIM 2024 Sparse Neural Rendering Challenge: Methods and Results, https://doi.org/10.1007/978-3-031-91856-8_2, fetched 2026-10-27
[S7] PI-NeRF: A Partial-Invertible Neural Radiance Fields for Pose Estimation, https://doi.org/10.1145/3581783.3612590, fetched 2026-11-08
[S8] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27

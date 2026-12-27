# Gaussian Geometry Parameters Prediction

Also called: 3D Gaussian Splatting (3DGS), EVolSplat, Efficient Volume-based Gaussian Splatting, GRM, Gaussian MLP Heads, Gaussian Representation Model

## Overview
Gaussian Geometry Parameters Prediction refers to methods that predict the geometric attributes of 3D Gaussian primitives (position, covariance, opacity) from input data, often in a feed-forward manner, to enable efficient rendering or generation [S1, S3]. It solves the problem of initializing and refining Gaussian positions and shapes to accurately represent scene geometry, addressing issues like redundancy, ghosting artifacts, and noise in monocular depth predictions [S3]. It sets itself apart by using learned networks (e.g., MLPs, CNNs) to predict parameters from features rather than relying on static heuristics or random sampling [S3].

## How it works
**Inputs:**
- A set of input images $\{I_n\}_{n=1}^N$ with known camera intrinsics $\{K_n\}$ and extrinsics $\{T_n\}$ [S3].
- Optional: Monocular depth estimates $\{D_n\}_{n=1}^N$ [S3].
- Optional: A global scene point cloud $P$ or feature volume $F$ [S3].

**Outputs:**
- A set of $N_p$ 3D Gaussians, each defined by mean $\mu_i$, opacity $\alpha_i$, covariance $\Sigma_i$, and color $c_i$ [S3].

**Data Structures:**
- **Global Point Cloud ($P$):** A set of 3D points in world coordinates, derived from unprojected depth maps. Dimensions: $N_p \times 3$ [S3].
- **Feature Volume ($F$):** A sparse 3D tensor extracted by a 3D CNN. Dimensions: $H \times W \times D \times C$, where $H,W,D$ are spatial resolutions and $C$ is the feature dimension [S3].
- **MLP Heads:** Three independent Multi-Layer Perceptrons: $\mathcal{D}_{pos}$ for position offset, $\mathcal{D}_{opa}$ for opacity, and $\mathcal{D}_{cov}$ for covariance [S3].

**Steps:**

1.  **Global Point Cloud Construction:**
    - Estimate metric depth maps $\{D_n\}$ for input images $\{I_n\}$ using an off-the-shelf estimator [S3].
    - Unproject RGB images and depth maps into 3D space using intrinsic $\{K_n\}$ and extrinsic $\{T_n\}$ matrices to form a raw point cloud:
      $$ P = \bigcup_{n=1}^N \pi^{-1}(I_n, D_n, T_n, K_n) $$
      where $\pi^{-1}$ denotes pixel unprojection [S3].
    - Apply a uniform filter to remove duplicate primitives and a statistical filter to remove floating artifacts (noise) [S3].

2.  **Feature Volume Extraction:**
    - Feed the filtered point cloud $P$ into a sparse 3D Convolutional Neural Network (e.g., sparse U-Net) to extract a feature volume $F$ [S3].

3.  **Geometry Parameters Prediction (Iterative Refinement):**
    - Initialize Gaussian centers $\mu^{init}_i$ using the points in $P$ (i.e., $\mu^{init}_i = p_i \in P$) [S3].
    - For each Gaussian $i$, maintain a previous position offset $\Delta \mu^{prev}_i$ (initialized to 0 at inference start) [S3].
    - Query the feature volume $F$ at the current estimated position $\mu^{init}_i + \Delta \mu^{prev}_i$ using trilinear interpolation to get feature vector $f_i$:
      $$ f_i = F(\mu^{init}_i + \Delta \mu^{prev}_i) $$
    - Predict opacity $\alpha_i$ and covariance $\Sigma_i$ using MLP heads:
      $$ \alpha_i = \mathcal{D}_{opa}(f_i), \quad \Sigma_i = \mathcal{D}_{cov}(f_i) $$
    - Predict position offset $\Delta \mu_i$ using $\mathcal{D}_{pos}$, passed through a Tanh activation and scaled by voxel size $v_{size}$:
      $$ \Delta \mu_i = \text{Tanh}(\mathcal{D}_{pos}(f_i)) \cdot v_{size} $$
    - Update the Gaussian center:
      $$ \mu_i = \mu^{init}_i + \Delta \mu_i $$
    - During inference, recursively execute the update rules (querying $F$ and updating $\Delta \mu_i$) twice to obtain a converged $\Delta \mu_i$, then use the converged point to query $\alpha_i$ and $\Sigma_i$ [S3].

4.  **Color Prediction (Optional/Contextual):**
    - Project 3D Gaussians to nearest reference views to retrieve 2D context (color windows $\{c_k\}$ and visibility maps) [S3].
    - Decode Gaussian color $c_i$ using the retrieved 2D context [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def predict_gaussian_geometry(P, F, D_pos, D_opa, D_cov, v_size, num_iterations=2):
    # P: global point cloud (Np, 3)
    # F: feature volume (sparse 3D tensor)
    # D_pos, D_opa, D_cov: MLP heads
    # v_size: voxel size scalar
    # num_iterations: inference iterations
    
    mu_init = P.clone()
    delta_mu_prev = torch.zeros_like(P)
    
    for _ in range(num_iterations):
        # Query feature volume at current estimated position
        current_pos = mu_init + delta_mu_prev
        f_i = F.trilinear_interpolate(current_pos) # Shape: (Np, C)
        
        # Predict opacity and covariance
        alpha_i = D_opa(f_i)
        Sigma_i = D_cov(f_i)
        
        # Predict position offset
        delta_mu_i = torch.tanh(D_pos(f_i)) * v_size
        
        # Update position
        mu_i = mu_init + delta_mu_i
        delta_mu_prev = delta_mu_i # Track for next iteration
        
    # Final query for alpha and Sigma at converged position
    final_pos = mu_init + delta_mu_prev
    f_final = F.trilinear_interpolate(final_pos)
    alpha_final = D_opa(f_final)
    Sigma_final = D_cov(f_final)
    
    return mu_init + delta_mu_prev, alpha_final, Sigma_final
```

**Formulas:**
- **3D Gaussian Function:**
  $$ G(x) = \exp\left(-\frac{1}{2}(x-\mu)^T \Sigma^{-1} (x-\mu)\right) $$
  where $x \in \mathbb{R}^3$ is the spatial coordinate [S2, unofficial].
- **2D Covariance Transformation:**
  $$ \Sigma' = J W \Sigma W^T J^T $$
  where $W$ is the view transformation matrix and $J$ is the projection Jacobian [S2, unofficial].
- **Opacity at Pixel $u$:**
  $$ \alpha_i = \sigma_i \exp\left(-\frac{1}{2}(u-\mu_i)^T \Sigma'^{-1} (u-\mu_i)\right) $$
  where $\sigma_i$ is the base opacity [S2, unofficial].
- **Rendering Equation:**
  $$ C(u) = \sum_{i \in G} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
  where $G$ is the set of sorted Gaussians, $c_i$ is the color, and $\alpha_i$ is the opacity [S3].

**Parameters:**
- $N$: Number of input images [S3].
- $N_p$: Number of points in the global scene point cloud $P$ [S3].
- $K$: Number of nearest reference views for 2D context retrieval [S3].
- $v_{size}$: Voxel size used to scale the position offset [S3].
- $\mathcal{D}_{pos}, \mathcal{D}_{opa}, \mathcal{D}_{cov}$: MLP heads for position, opacity, and covariance prediction [S3].

**Edge Cases and Pitfalls:**
- **Redundancy/Ghosting:** Pixel-aligned methods generate redundant primitives in overlapping regions, causing ghosting artifacts. Using a global volume and filtering duplicates mitigates this [S3].
- **Depth Noise:** Monocular depth predictions contain noise and floating artifacts. Statistical filtering is required to remove floaters [S3].
- **Convergence:** The recursive position update relies on convergence. Inference typically requires only two iterations to stabilize [S3].

## Subtopics

### GSGEN
GSGEN is a text-to-3D generation method that represents 3D content as a set of 3D Gaussians [S1]. It utilizes existing multi-view generation models to train a pixel-aligned Gaussian representation for faithful 3D generation via a single feed-forward pass [S1].

### [Deformable 3D Gaussian Splatting](10060-deformable-3d-gaussian-splatting.md)
Deformable 3D Gaussian Splatting is a method for dynamic scene reconstruction that represents a scene as a set of 3D Gaussians in a static **canonical space**, with temporal and spatial deformations modeled by an implicit deformation field implemented as a Multi-Layer Perceptron (MLP). It solves the problem of reconstructing time-varying volumetric scenes by decoupling the static geometry from the motion, allowing for real-time rendering of dynamic content. It sets itself apart from siblings like [GSGEN](8985-gsgen.md) or [Fourier Splatting Primitive](11094-fourier-splatting-primitive.md) by explicitly learning a continuous deformation field to map canonical attributes to observation-space attributes at any timestep, rather than storing explicit trajectories or using frequency-based parameterizations.

### [Fourier Splatting Primitive](11094-fourier-splatting-primitive.md)
The Fourier Splatting primitive is a planar surfel for radiance field rendering that replaces the fixed Gaussian or elliptical falloff with a boundary defined by a Fourier series, allowing the representation of arbitrary closed shapes. Unlike 3D Gaussian Splatting (3DGS) or 2D Gaussian Splatting (2DGS), which are limited to fixed elliptical or disc shapes, this primitive enables higher fidelity representation of complex geometry and fine-grained details. Its key differentiator is inherent scalability: the level of detail (LoD) is controlled by truncating Fourier coefficients at runtime, allowing a single trained model to be rendered at varying complexities without retraining or post-hoc compression.

### [Conditional Slicing Mechanism](11455-conditional-slicing-mechanism.md)
The Conditional Slicing Mechanism conditions a 7-dimensional Gaussian on observed time $t$ and view direction $d$ to yield a conditional 3D Gaussian governing the spatial component. This operation "slices" the full 7D distribution to integrate temporal dynamics and view-dependent effects into the traditional 3D rendering pipeline without introducing additional temporal dependencies in the spherical harmonics. It sets itself apart from static Gaussian Splatting variants by explicitly modeling the joint distribution of space, time, and view, allowing the spatial mean and covariance to shift based on the current rendering context.

### [Structure-Aware 3D Gaussian Splatting (SAGS)](11908-structure-aware-3d-gaussian-splatting-sags.md)
Structure-Aware 3D Gaussian Splatting (SAGS) is a novel-view synthesis method that implicitly encodes scene geometry using a local-global graph representation to facilitate learning complex scenes and enforce meaningful point displacements that preserve structure, thereby reducing floating-point artifacts and storage requirements. Unlike standard 3D Gaussian Splatting which optimizes each Gaussian independently, SAGS leverages inter- and intra-connectivity between 3D point positions via Graph Neural Networks (GNNs) to predict Gaussian attributes, outperforming 3D-GS and Scaffold-GS in capturing high-frequency details while significantly reducing memory footprint.

### [Mesh-embedded representation](12559-mesh-embedded-representation.md)
Mesh-embedded representation methods parameterize 3D Gaussian Splatting primitives relative to an explicit canonical triangle mesh $\mathcal{M}$ to disentangle motion from appearance and enable coherent, large-scale deformation. Unlike sibling methods that rely on implicit deformation fields or separate optimization pipelines, this family explicitly controls Gaussian pose through mesh warping, ensuring geometric coherence during animation and editing. It solves the problem of rigid or artifact-prone deformation in standard Gaussian Splatting by tying Gaussian position, rotation, and scale to mesh geometry via barycentric embeddings.

### [Inverse Gaussian Splattling](13193-inverse-gaussian-splattling.md)
Inverse Gaussian Splattling is a method for initializing 3D Gaussian primitives by back-projecting optimized 2D Gaussian kernels from image space into world space. It solves the problem of generating high-quality initial geometric parameters (position, rotation, scale) for new 3D Gaussians from 2D renderings, specifically handling foreground-background ambiguity in boundary regions. It differs from standard initialization by using Weighted Principal Component Analysis (WPCA) on clustered 3D points derived from depth maps, followed by a scaling calibration step to align the projected 3D covariance with the original 2D target.

### [Occupancy-Opacity Factorization](13440-occupancy-opacity-factorization.md)
Occupancy-Opacity Factorization decouples a Gaussian primitive's geometric presence from its optical properties by splitting the single standard opacity parameter into two learnable attributes: geometric occupancy ($\sigma$) and optical opacity ($\alpha$). This solves the problem where a single opacity parameter cannot simultaneously model a surface that is geometrically solid (for sharp reflections) yet optically clear (for light transmission). It sets itself apart from siblings like [Textured-GS](9436-textured-gs.md) and [Oriented Gaussian Splatting](9621-oriented-gaussian-splatting.md) by explicitly modeling the probabilistic interaction of rays with the Gaussian substance, enabling deferred shading for high-frequency reflection modeling.

### [CAG-GS Semantic Mapping and Gaussian Generation](15260-cag-gs-semantic-mapping-and-gaussian-generation.md)
CAG-GS generates implicit 3D Gaussians from semantic anchors by encoding spatial positions into high-dimensional semantic vectors via a multi-resolution hash grid, which are then fused with anchor features to predict Gaussian attributes. It distinguishes itself from standard 3D Gaussian Splatting by incorporating semantic guidance and geometric consistency constraints (normal and flattening losses) to improve global consistency in large-scale scenes, utilizing a coarse-to-fine training strategy.

### [Geometry and orientation extension](15381-geometry-and-orientation-extension.md)
This family extends the standard 3D Gaussian primitive to better model explicit geometry, surface orientation, and directional asymmetry, which standard isotropic Gaussians lack [G]. It sets itself apart from standard 3D Gaussian Splatting by introducing learnable normals [9621-oriented-gaussian-splatting.md], skewness [10045-3d-skew-normal-splatting.md], or mesh-constrained parameterizations [15283-barycentric-splat-parameterization.md] to enable surface wrapping, mesh extraction, and view-dependent effects [G].

### [Voxel and Grid-Based Prediction](15382-voxel-and-grid-based-prediction.md)
Voxel and Grid-Based Prediction is a neural rendering model that combines voxel-based density representation with Multi-Plane Image (MPI) depth layers for efficient volume rendering. It solves the problem of memory efficiency and sparse scene representation by supporting sparse grids and occupancy caching, unlike DVGO which uses dense voxel grids. It sets itself apart from sibling methods like [GSGEN](8985-gsgen.md) by explicitly predicting Gaussian parameters from voxel features rather than generating them via separate generative networks, and from [Feed-forward and Generalizable Prediction](15832-feed-forward-and-generalizable-prediction.md) by relying on iterative optimization of grid features rather than a single feed-forward pass [G].

### [Functional Gaussian Splatting Representation](15572-functional-gaussian-splatting-representation.md)
Functional Gaussian Splatting (DiffGS Representation) solves the problem of representing discrete, unstructured 3D Gaussian Splatting (3DGS) primitives as continuous, differentiable functions to enable generative modeling. It disentangles the 3DGS representation into three specific functions: Gaussian Probability Function (GauPF) for geometry, Gaussian Color Function (GauCF) for appearance, and Gaussian Transform Function (GauTF) for structural attributes. Unlike sibling methods that modify the primitive shape or storage structure, this representation maps the discrete set of Gaussians to continuous fields, allowing the use of standard generative frameworks like Variational Autoencoders (VAEs) and Latent Diffusion Models (LDMs).

### [InnerGS Volumetric Rendering](15748-innergs-volumetric-rendering.md)
InnerGS is a volumetric rendering method that models continuous 3D density using 3D Gaussians to synthesize novel 2D slices at arbitrary depths, avoiding the discrete projection artifacts of standard 3D Gaussian Splatting (3DGS). Unlike standard 3DGS which renders pixels via perspective projection of splats onto a camera plane, InnerGS calculates the contribution of each Gaussian directly to a pixel on a 2D slice at a specific depth $t$ along a given axis. This approach enables seamless volumetric interpolation and explicit internal structure reconstruction, making it suitable for applications like medical imaging where internal slices are required.

### [Hybrid and Multi-Representation](15831-hybrid-and-multi-representation.md)

### [Plenoptic Sampling Guided 3DGS Construction](16971-plenoptic-sampling-guided-3dgs-construction.md)
Plenoptic Sampling Guided 3DGS Construction is a method for initializing 3D Gaussian Splatting (3DGS) representations directly from mesh geometry, using plenoptic sampling theory to theoretically derive the minimum sampling rate for views and the optimal distribution of 3D Gaussians. Unlike heuristic initialization methods that rely on trial-and-error, this approach precisely constrains Gaussian density and camera sampling to achieve Nyquist-level performance for global illumination caching. It sets itself apart by grounding the initialization in signal processing principles, ensuring that the number of Gaussians and sampled views is minimized while maintaining high-fidelity rendering.

### [Geometry Guided Gaussian Points Generation](16972-geometry-guided-gaussian-points-generation.md)
Geometry Guided Gaussian Points Generation (MGadapter) generates structured 3D Gaussian point attributes from an intermediate triangular mesh to provide explicit geometric guidance to 3D Gaussian Splatting (3DGS). It solves the problem that vanilla 3DGS lacks deterministic geometry boundaries and explicit normal directions, which complicates light transport computation and hinders physically-based inverse rendering. Unlike sibling methods that rely on learned approximated normals or real-time optimization to maintain shape consistency, MGadapter uses a predefined heuristic function to map mesh triangles directly to Gaussian points, leveraging well-defined mesh normals for improved accuracy and stable training.

### [Optical and Attribute Enhancement](17107-optical-and-attribute-enhancement.md)
Optical and Attribute Enhancement refers to a family of techniques that refine the visual appearance of 3D Gaussian primitives beyond the standard base parameters (position, scale, rotation, opacity, and low-order Spherical Harmonics) [G]. These methods address limitations in standard 3D Gaussian Splatting (3DGS) regarding high-frequency details, spatial texture variation, and optical phenomena like defocus. They set themselves apart from sibling methods by modifying how attributes are predicted, stored, or evaluated—ranging from baking neural offsets into static parameters to evaluating SH coefficients on surface intersection vectors rather than viewing directions.

### [Sampling and Initialization Strategy](17201-sampling-and-initialization-strategy.md)
Sampling and Initialization Strategy defines the methods for generating the initial set of 3D Gaussian primitives from input data (such as SfM points, NeRF models, or anchor points) before the optimization or rendering loop begins [G]. It solves the problem of establishing a valid geometric representation that covers the scene while avoiding the computational bottlenecks and failure modes of standard Structure-from-Motion (SfM) pipelines in large-scale or textureless environments [G]. It differs from sibling methods like [GSGEN](8985-gsgen.md) or [Feed-forward and Generalizable Prediction](15832-feed-forward-and-generalizable-prediction.md) by focusing on the specific geometric sampling techniques (e.g., pyramidal sampling, anchor deviation, or voxel-based decoding) rather than end-to-end generative models or feed-forward networks [G].

### [Wavelet-to-Gaussian Transition Bank](17351-wavelet-to-gaussian-transition-bank.md)
The Wavelet-to-Gaussian Transition Bank constructs Gaussian surrogates for wavelet kernels by fitting a single canonical Gaussian per subband and propagating it via spatial translation, avoiding redundant per-coefficient fitting. It differs from sibling methods like [GSGEN](8985-gsgen.md) by relying on precomputed analytical mappings derived from discrete wavelet transform translation properties rather than learned networks or random sampling.

### [EA-3DGS](20636-ea-3dgs.md)
EA-3DGS is a method for large-scale 3D scene representation that addresses the instability and memory inefficiency of standard 3D Gaussian Splatting (3DGS) by using an adaptive tetrahedral mesh for initialization, structure-aware pruning and densification for stability, and vector quantization for compression. It sets itself apart from partitioning-based large-scale methods (e.g., CityGaussian, DoGaussian) by enabling single-GPU training without complex synchronization or merging of multiple nodes, thereby preserving global information like lighting.

### [Hard Prediction Pipeline](21482-hard-prediction-pipeline.md)
The Hard Prediction Pipeline generates 3D Gaussian primitives from a monocular depth predictor and refines their geometry to strictly match a target depth map, applying covariance adjustments if specified. It enforces a hard constraint on camera-space Z-coordinates for specific pixels, ensuring generated Gaussians adhere to authoritative depth data while preserving lateral ray positions. The method integrates external depth priors with a target depth map, using a transition zone to avoid depth cliffs without altering unmodified background regions.

### [SHARP Gaussian Generation with Hard Depth Anchor](21493-sharp-gaussian-generation-with-hard-depth-anchor.md)
This method generates SHARP Gaussians for hole filling in 3D Gaussian Splatting by bypassing the learned Alignment UNet of the original SHARP pipeline and using completed camera-Z depth as the primary anchor. It maintains the five-channel decoder contract by feeding SHARP's monocular relative gap as the second channel.

### [Helmholtz-constrained 3DGS](24589-helmholtz-constrained-3dgs.md)
Helmholtz-constrained 3DGS is a method for reconstructing 3D sound-pressure volumes from optically measured projection data by redefining Gaussian kernels to support arbitrary real numbers and enforcing the Helmholtz physics constraint. It differs from standard 3D Gaussian Splatting by operating in the frequency domain to handle complex-valued fields and by explicitly minimizing the residual of the Helmholtz equation, ensuring physical consistency of the acoustic field.

### GaMeS Parametrization
GaMeS Parametrization parameterizes Gaussian components into flat triangle-face meshes, allowing GS to be visualized and manipulated as a triangle soup [S4, unofficial]. For mesh-bound Gaussians, means are assigned to mesh faces via learnable barycentric coordinates of vertices, ensuring they remain bound under deformation [S4, unofficial]. The orientation is defined by the face normal and two in-plane directions derived from the vertices [S4, unofficial]. The forward mapping $T(\cdot)$ defines triangle vertices $v_1 = m$, $v_2 = m + s_2 r_2$, and $v_3 = m + s_3 r_3$ from Gaussian $N(m, R, S)$ [S4, unofficial]. The inverse mapping $T^{-1}(\cdot)$ recovers the Gaussian from triangle $V=[v_1, v_2, v_3]$ using formulas for mean, rotation, and scaling, with covariance $\hat{\Sigma} = \hat{R}\hat{S}\hat{S}^T\hat{R}^T$ [S4, unofficial].

### Gamba
Gamba predicts Gaussian attributes using the recent Mamba network to better capture the relationship between Gaussians [S5, unofficial].

### Flatness Constraint
Flatness Constraint is a post-optimization constraint that pushes the smallest scale axis of each Gaussian to be thinner relative to the median scale, enforcing flatness [S6, unofficial]. It checks if `flatness_lambda > 0`, finds the index of the minimum scale, computes the median scale, and updates the minimum scale in log space towards a target thin value, clamping to a minimum of $1e-7$ and only pushing thinner, not inflating [S6, unofficial]. The parameter `flatness_lambda` controls the strength [S6, unofficial].

### Background Generator
Background Generator is a module for background Gaussians that uses simple linear layers with demodulation and modulation instead of attention and MLP layers to reduce computational cost [S7]. It normalizes position parameters so generated Gaussians are located on a sphere with radius 3 [S7]. Hyperparameters include initial Gaussians $N=2000$, hierarchy levels $L=2$, upsampling factor $r=4$, and channel size 128, totaling 10,000 background Gaussians [S7].

### Gaussian Normal Vector
Gaussian Normal Vector represents the normal of the Gaussian as the direction of the minimized scaling factor [S8]. The normal $n$ in the world coordinate system is defined as $n = R[k, :] \in \mathbb{R}^3$, where $k = \text{argmin}([s_1, s_2, s_3])$, $R$ is the rotation matrix, and $s$ is the scaling factor vector [S8]. The normal and position are transformed into the camera coordination system with the camera extrinsic matrix [S8].

## Operating characteristics
- **Time Complexity:** Feed-forward methods (e.g., EVolSplat) offer real-time rendering by avoiding per-scene optimization, relying on a single pass through a 3D CNN and MLP heads [S3].
- **Memory Complexity:** Uses a sparse 3D feature volume $F$ and a global point cloud $P$, which is more memory-efficient than dense voxel grids but requires storage for the point cloud and network weights [S3].
- **Performance:** EVolSplat achieves real-time rendering and improves global consistency and reduces ghosting artifacts compared to pixel-aligned methods [S3].
- **Strengths:** Handles large-scale urban scenes, reduces redundancy, and incorporates 3D context [S3].
- **Limitations:** Relies on the quality of monocular depth estimators; noisy depth can lead to artifacts if not filtered [S3].

## Background
- **Origin:** The concept of predicting Gaussian geometry parameters is central to feed-forward 3D Gaussian Splatting methods like EVolSplat, which was introduced in 2025 [S3].
- **History:** Early 3DGS relied on per-scene optimization [S3]. Feed-forward methods emerged to enable real-time rendering, using depth priors and 3D CNNs to predict Gaussian attributes directly [S3].
- **Usage:** Used in urban view synthesis, autonomous driving applications, and 3D generation tasks [S1, S3].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] Reconstructing and Simulating Dynamic 3D Objects with Mesh-adsorbed Gaussian Splatting, https://doi.org/10.48550/arXiv.2406.01593, fetched 2026-10-30 (unofficial)
[S3] EVolSplat: Efficient Volume-based Gaussian Splatting for Urban View Synthesis, https://doi.org/10.1109/CVPR52734.2025.01054, fetched 2026-11-03
[S4] GASP: Gaussian Splatting for Physic-Based Simulations, https://doi.org/10.48550/arXiv.2409.05819, fetched 2026-10-30 (unofficial)
[S5] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S6] SpaceCollectors/dust3r-3dgs, https://github.com/SpaceCollectors/dust3r-3dgs, fetched 2026-10-27 (unofficial)
[S7] GSGAN: Adversarial Learning for Hierarchical Generation of 3D Gaussian Splats, https://doi.org/10.52202/079017-2171, fetched 2026-10-29
[S8] VCR-GauS: View Consistent Depth-Normal Regularizer for Gaussian Surface Reconstruction, https://doi.org/10.52202/079017-4434, fetched 2026-10-29

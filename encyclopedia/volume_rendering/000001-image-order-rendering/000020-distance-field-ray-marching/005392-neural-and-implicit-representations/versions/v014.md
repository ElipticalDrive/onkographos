# Neural and Implicit Representations


## Overview
Neural and Implicit Representations use continuous functions parameterized by neural networks to represent scene geometry and appearance [G]. This family solves the resolution dependency and memory overhead of discrete representations by allowing arbitrary resolution querying of geometry and appearance [G]. Unlike [Distance-field ray marching](21-distance-field-ray-marching.md) which relies on hand-crafted Signed Distance Functions (SDFs), these methods learn the field directly from data, enabling the reconstruction of complex, organic shapes from limited observations [G].

## Shared principles
The core mechanism involves training a neural network $f_\theta: \mathbb{R}^d \to \mathbb{R}^c$ to map spatial coordinates $\mathbf{x} \in \mathbb{R}^3$ (and optionally time $t$, viewing direction $\mathbf{v}$, or other attributes) to scene properties such as density $\sigma$, color $\mathbf{c}$, or SDF value $d$ [G].

**Coordinate Encoding:** Raw coordinates are often transformed to high-frequency spaces to help the network learn fine details [G]. Common schemes include:
*   **Positional Encoding (PE):** $\gamma(\mathbf{x}) = [\sin(2^0 \pi \mathbf{x}), \cos(2^0 \pi \mathbf{x}), \dots, \sin(2^{L-1} \pi \mathbf{x}), \cos(2^{L-1} \pi \mathbf{x})]$ [G].
*   **Gaussian Random Fourier Features (GRFF):** $\gamma(\mathbf{v}) = [\cos(2\pi \kappa B \mathbf{v}), \sin(2\pi \kappa B \mathbf{v})]$ where $B \sim \mathcal{N}(0, I)$ and $\kappa$ controls sharpness [G].
*   **Hashgrid Encoding:** A learnable sparse hash table mapping coordinates to feature vectors, accelerating training and rendering [G].

**Network Architecture:** The base architecture is an MLP with fully connected layers:
$$ f(\mathbf{p}) = W_n \circ f_{n-1} \circ \dots \circ f_0(\mathbf{p}) + b_n $$
where $f_i(\mathbf{p}_i) = \phi(W_i \mathbf{p}_i + b_i)$ [G]. Common configurations use 4–8 hidden layers with 256–512 dimensions [G]. Activations vary by task: ReLU for general reconstruction, Sine ($\phi = \sin$) for SDFs to capture high-frequency surface details (SIREN) [G].

**Rendering Integration:** The implicit field is queried along camera rays $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ during training and inference [G].
*   **SDF-based:** Sphere tracing or volume rendering uses the SDF value $d$ to compute density $\sigma \approx \max(0, -d/\epsilon)$ or via softplus [G].
*   **Density-based:** Direct density $\sigma$ and color $\mathbf{c}$ are output [G]. Volume rendering integrates these using the standard discretized integral:
    $$ C = \sum_{k} T_k \cdot (1 - e^{-\sigma(t_k) \Delta t_k}) \cdot c(t_k) $$
    $$ T_{k+1} = T_k \cdot e^{-\sigma(t_k) \Delta t_k} $$
    where $\Delta t_k$ is the step size and $T_0 = 1$ [G].

**Optimization:** The network is trained by minimizing a loss function $\mathcal{L}$ between rendered outputs and ground truth images or geometric constraints (e.g., depth, normals) using gradient descent [G].

## Subtopics

### [Ray-marching on 3D Gaussians](1036-ray-marching-on-3d-gaussians.md)
Evaluates a continuous Gaussian mixture field along rays to compute exact volumetric integrals, handling primitive overlap and self-attenuation. It serves as a ground-truth baseline for 3D Gaussian Splatting, using adaptive sampling to resolve overlap rather than rasterization sorting.

### [NeuMesh Rendering Pipeline](13268-neumesh-rendering-pipeline.md)
Decouples geometry and texture using a deformable mesh scaffold with learnable codes per vertex, enabling efficient ray marching with high-frequency detail synthesis. It replaces generic SDF evaluation with mesh-based interpolation of learned codes, solving the editing limitations of standard neural implicit fields.

### [Implicit Function Rendering Pipeline](15197-implicit-function-rendering-pipeline.md)
A rendering architecture combining an implicit scene representation (MLP), sampling scheme, and differentiable renderer to produce images from ray bundles. It avoids mesh extraction and uses a neural network to define geometry and appearance continuously.

### [MetaNLR++](15259-metanlr.md)
Combines a neural implicit SDF with 2D CNN-based feature extraction and re-projection for novel view synthesis. It uses meta-learning for fast convergence and deep feature blending to inpaint geometry errors, rendering explicit surfaces via sphere tracing rather than volumetric integration.

### [Kernel-Modulated Neural Representation for Light Fields](19435-kernel-modulated-neural-representation-for-light-fields.md)
A compact implicit representation for light fields that decomposes network kernels into shared descriptors and view-specific modulators to avoid parameter explosion. It maps uniform noise to Single Aperture Images (SAIs) conditioned on angular coordinates, modeling angular dependencies via switchable convolutional kernels.

### [Implicit Neural Representation (INR) with Parametric Motion Field for 4D-CT](19597-implicit-neural-representation-inr-with-parametric-motion-fi.md)
Reconstructs 4D dynamic scenes from limited-view sinogram data by jointly estimating a static 3D INR template and a parametric motion field. It works with limited-view sampling without phase information, using self-supervised analysis-by-synthesis and the 3D Radon transform.

### [MonoSDF](19617-monosdf.md)
Integrates data-driven monocular geometric priors (depth and normals) into SDF optimization to solve poor reconstruction in textureless regions. It uses general-purpose monocular estimators, removing the need for semantic labels and enabling scalability to unstructured scenes.

### [Hypernetwork-based Object Embedding](21296-hypernetwork-based-object-embedding.md)
Generalizes neural scene representations across object classes by mapping a compact embedding vector to the full weight vector of a scene representation network via a Hypernetwork. It enables new object inference via optimization of the embedding in a low-dimensional subspace.

### [Single MLP Implicit Function](21357-single-mlp-implicit-function.md)
Represents 3D geometry or volumetric properties as a continuous scalar field parameterized by a single MLP [G]. It solves the problem of representing complex structures without discrete grids, enabling resolution-independent querying [G].

### [Inverse Rendering of Translucent Objects](22842-inverse-rendering-of-translucent-objects.md)
Jointly estimates 3D shape, surface reflectance, subsurface scattering (SSS) parameters, and illumination from a pair of flash/no-flash images. It decomposes the scene into surface and homogeneous SSS components, using a hybrid renderer for efficient global illumination estimation.

### [Fast Inverse Rendering (FIRe)](23948-fast-inverse-rendering-fire.md)
Reconstructs 3D shapes from depth maps by replacing sphere tracing with a single neural evaluation per ray using a Directional Distance Function (DDF). It learns the DDF alongside an SDF to enable real-time rendering and faster optimization.

#### Implicit Face Model
An implicit face model that equivalently represents a 3DMM model using a neural network [S1]. It extracts and decouples facial expression and identity features from a face embedding vector, using the implicit neural representation to drive facial expressions [S1].

## Background
Implicit Neural Representations emerged as a way to represent continuous signals without discretization [G]. Early work used MLPs for image compression [G]. The application to 3D geometry and volume rendering gained prominence with NeRF (Neural Radiance Fields) [G]. For face modeling, the key task is to express rich and various expressions and emotions [S1]. ImFace is an implicit face model that describes the 3DMM model in a neural network equivalently [S1]. The inspiration for ImFace is similar to the implicit modeling of the human body [S1]. The facial expression and identity features are extracted from the face embedding vector and decoupled [S1]. The implicit neural representation can also be used to drive facial expression [S1]. Yang et al. disperse the human face into a large number of elastic units, construct an implicit control signal field, and apply stress to each elastic unit [S1]. The change of shape is calculated by physical simulation, which provides a novel idea for the application of INR on softbody control [S1]. Implicit modeling based on a parametric model is limited by the original model and cannot represent the whole head in detail [S1]. Recently, achievements have been made in the fine modeling of the head [S1]. H3D explores generating the entire head model from multiple views, including the hair [S1].

## Sources
[S1] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26

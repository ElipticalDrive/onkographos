# Neural and primitive-based representations


## Overview
Neural and primitive-based representations define volumetric scene functions $F_\Theta: \mathbb{R}^d \rightarrow \mathbb{R}^k$ using neural networks or parameterized primitives instead of explicit voxel grids [S1, unofficial][S3, unofficial]. This approach solves the memory scaling and discretization artifacts inherent in grid-based methods by providing an infinite-resolution, compact implicit representation [G]. Unlike siblings like [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) which store values at fixed lattice points, these methods rely on the non-linear interpolation capacity of network weights or the analytic integration of primitives to store scene information [G].

## Shared principles
All methods in this family define a scene function $F_\Theta$ that maps continuous spatial coordinates (and optionally viewing direction $\mathbf{d}$ or time $t$) to signal vectors such as density $\sigma$, color $\mathbf{c}$, or signed distance [S1, unofficial][S3, unofficial]. The core mechanism involves:
1.  **Coordinate Query:** Input coordinates $\mathbf{x}$ are normalized to a canonical domain (e.g., $[-1, 1]^3$) [G].
2.  **Feature Encoding:** Coordinates may be encoded via positional encoding $\gamma(\mathbf{x})$ or mapped to spatial partitions (hash grids, tri-planes) [S2].
3.  **Network Evaluation:** A neural network (typically an MLP) or a set of primitives evaluates the encoded coordinates to predict the output signal [S1, unofficial][S2].
4.  **Rendering:** The predicted signals are integrated along camera rays using volume rendering or surface extraction [S3, unofficial].

Memory usage is constant with respect to spatial resolution, allowing infinite resolution reconstruction [S3, unofficial]. However, sampling is expensive because an entire feedforward pass through the network must be computed for each sample [S1, unofficial].

## Subtopics

### [Gaussian Head Avatar (GHA)](1478-gaussian-head-avatar-gha.md)
A neural rendering method for dynamic head avatars that predicts 3D Gaussian positions based on facial expression and head pose, alongside a color MLP. It distinguishes itself from sibling methods like Gaussian Avatars by using MLPs and a deformation module to predict Gaussian positions rather than optimizing per-triangle Gaussians constrained to a parametric mesh.

### [MAtCha](1487-matcha.md)
A sparse-view avatar generation method that uses an atlas-of-charts and depth estimation as inputs to an MLP, deforming the atlas to produce high-quality meshes represented with 2D Gaussians. It differs from sibling feed-forward network (FFN) approaches and heuristic-based methods like [CoR-GS](821-voisdf-volume-rendering-and-adaptive-sampling.md) by explicitly leveraging atlas deformation for structured geometry reconstruction.

### [Explicit Neural Feature Volume](1838-explicit-neural-feature-volume.md)
Stores neural feature data as a large, explicitly allocated tensor, as opposed to a hybrid explicit-implicit model where features are compressed into a secondary neural network. It solves the problem of reconstruction quality degradation in limited-angle tomography, where hybrid methods encourage blur in the missing wedge direction. It sets itself apart from sibling methods by prioritizing reconstruction fidelity over final model compactness, yielding higher PSNR and lower intermediate training memory at the cost of larger final storage size.

### [Joint Learning with Shared MLPs](2086-joint-learning-with-shared-mlps.md)
A strategy that trains multiple basic scenes simultaneously using shared lightweight Multi-Layer Perceptrons (MLPs) to decode neural editable Gaussians from compact anchor points. It reduces redundancy while preserving fast training and rendering performance. It sets itself apart from separate per-scene optimization by exploiting inter-scene correlations through a shared context model, and from methods that encode unique properties per primitive by conditioning a single network on aggregated hash features.

### [Per-Primitive Color Representations](2582-per-primitive-color-representations.md)
Defines view-dependent color functions $f(\mathbf{d})$ that map a viewing direction $\mathbf{d}$ to an RGB color vector $\mathbf{c}$ for each individual primitive in a scene. They differ from sibling methods by storing directional coefficients directly on the primitive rather than computing them via a global neural network lookup [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def evaluate_sv(d, sites, colors, temps):
    # d: (3,) viewing direction, assumed unit length [G]
    # sites: (K, 3) array of unit vectors s_k 
    # colors: (K, 3) array of RGB vectors c_k 
    # temps: (K,) array of temperatures tau_k > 0 
    K = len(sites)
    total_weight = 0.0
    exp_vals = [0.0] * K
    for k in range(K):
        dot = sum(sites[k][i] * d[i] for i in range(3))
        exp_val = math.exp(temps[k] * dot)
        exp_vals[k] = exp_val
        total_weight += exp_val
    # Numerical stability: subtract max(exp_vals) before division when temps are large [G]
    color = [0.0, 0.0, 0.0]
    for k in range(K):
        w_k = exp_vals[k] / total_weight
        for i in range(3):
            color[i] += w_k * colors[k][i]
    return color
```

### [2D Feature Fusion](2907-2d-feature-fusion.md)
Integrates 2D semantic segmentation and high-dimensional foundation features into a 3D sparse voxel representation using Voxel Pooling and Volume Fusion. Unlike coordinate-only implicit mappings, this method leverages multi-view ensembles to smooth inconsistent 2D predictions while using detailed 3D geometry to enable higher-resolution rendering of these features.

### [Structure-aware primitive learning](3157-structure-aware-primitive-learning.md)
Represents volumetric data using a sparse set of parameterized ellipsoids, optimizing for structural fidelity through subvolume-based reconstruction. It sets itself apart from sibling methods by explicitly optimizing ellipsoid parameters (mean, covariance, intensity) via iterative densification and pruning based on combined L1 and structural similarity loss.

### [Neural Geometric Level of Detail](3484-neural-geometric-level-of-detail.md)
A neural representation for implicit 3D shapes that uses a Sparse Voxel Octree (SVO) to store learned feature vectors, enabling adaptive multi-level detail (LOD) and real-time rendering via sparse sphere tracing. It sets itself apart from its siblings, such as [MLP Neural Fields](3854-mlp-neural-fields.md) and [Hash Grid Neural Fields](3855-hash-grid-neural-fields.md), by decoupling geometric complexity from network size: instead of using a single large MLP to encode the entire shape, NGLD uses small, shallow MLPs (decoders) for each LOD, with the spatial detail encoded in the SVO feature volume. This allows geometric accuracy to scale with memory usage while maintaining constant inference cost per query, solving the problem of prohibitively expensive rendering in standard neural SDFs.

### [MLP Neural Fields](3854-mlp-neural-fields.md)
Define a continuous scene function $F_\Theta: \mathbb{R}^d \rightarrow \mathbb{R}^k$ using a Multi-Layer Perceptron (MLP) to map spatial coordinates (and optionally viewing direction) to signal values such as density, color, or occupancy. They solve the problem of discretization artifacts and memory scaling inherent in voxel-based representations by providing an infinite-resolution, compact implicit representation [G]. Unlike siblings such as [Gaussian Head Avatar (GHA)](1478-gaussian-head-avatar-gha.md) which use explicit primitives, or [Hash Grid Neural Fields](3855-hash-grid-neural-fields.md) which use sparse lookups, MLP Neural Fields rely entirely on the non-linear interpolation capacity of the network weights to store scene information [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def relu(x):
    return max(0.0, x)

def mlp_forward(x, weights, biases, hidden_dim, num_layers):
    """
    Forward pass for a standard MLP neural field.
    x: list of floats representing input coordinates [x, y, z]
    weights: list of 2D lists, where weights[i] is the weight matrix for layer i
    biases: list of 1D lists, where biases[i] is the bias vector for layer i
    hidden_dim: integer, width of hidden layers
    num_layers: integer, total number of linear layers (including output)
    Returns: list of floats representing the output signal vector
    """
    h = list(x)
    for i in range(num_layers):
        # Linear transformation: h = W * h + b
        out_dim = len(biases[i])
        new_h = [0.0] * out_dim
        for j in range(out_dim):
            val = biases[i][j]
            for k in range(len(h)):
                val += weights[i][j][k] * h[k]
            new_h[j] = val
        h = new_h
        # Apply activation if not the final layer
        if i < num_layers - 1:
            h = [relu(v) for v in h]
    return h
```

### [Hash Grid Neural Fields](3855-hash-grid-neural-fields.md)
Define a continuous scene function $F_\Theta: \mathbb{R}^d \rightarrow \mathbb{R}^k$ by storing learnable feature vectors in a sparse, multi-resolution hierarchy of hash tables, which are interpolated and concatenated before being decoded by a neural network [G]. This method solves the bottleneck of slow convergence and high memory usage in implicit neural representations by replacing computationally expensive deep MLP inference with efficient, hardware-optimized hash table lookups and trilinear interpolation [G]. It distinguishes itself from dense voxel methods by its spatial hashing mechanism and from standard NeRF by using a sparse, multi-resolution hash grid for feature storage [G].

Builds on [Neural and primitive-based representations](10-neural-and-primitive-based-representations.md) [G]. The family shares a core encoding mechanism: input coordinates are mapped to a multi-resolution grid hierarchy where each level $l$ has a resolution $N_l$. A spatial hash function maps grid coordinates to table indices, handling collisions via chaining or open addressing. Features at the $2^D$ corners of the queried voxel are fetched and combined using trilinear interpolation. The interpolated features from all levels are concatenated and passed to a shared MLP decoder to predict the output signal [G].

**Formulas:**
- Grid coordinate mapping: $\text{pos}[d] = \mathbf{x}[d] \cdot \text{scale} + 0.5$
- Integer and fractional parts: $\text{pos\_grid}[d] = \lfloor \text{pos}[d] \rfloor$, $\text{pos}[d] = \text{pos}[d] - \text{pos\_grid}[d]$
- Hash index: $h = \left( \bigoplus_{i=0}^{D-1} (\text{pos\_grid\_local}[i] \times \pi_i) \right) \pmod{\text{hashmap\_size}}$
- Trilinear interpolation: $\mathbf{f}(\mathbf{x}) = \sum_{v \in \text{corners}} w_v \cdot \mathbf{F}_l[v]$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

PRIMES = [1, 2654435761, 805459861, 3674653429, 2097192037, 1434869437, 2165219737]

def hash_grid_forward(x, grids, offsets, L, C, D, H, S):
    """
    x: input coordinate vector of size D, normalized to [0, 1]
    grids: list of L flattened feature arrays
    offsets: list of L+1 integers, cumulative hash table sizes
    L: number of resolution levels
    C: feature channels per level
    D: input dimensionality
    H: base resolution
    S: scale factor exponent
    """
    concatenated_features = []
    
    for l in range(L):
        scale = (2.0 ** (l * S)) * H - 1.0
        hashmap_size = offsets[l+1] - offsets[l]
        
        # Map to grid space
        pos = [x[d] * scale for d in range(D)]
        
        # Get integer and fractional parts
        pos_grid = [int(math.floor(p)) for p in pos]
        frac = [p - math.floor(p) for p in pos]
        
        # Local grid coordinates (0 or 1)
        pos_grid_local = [p % 2 for p in pos_grid]
        
        # Compute hash indices for the 2^D corners
        corner_indices = []
        for corner_mask in range(1 << D):
            idx = 0
            for d in range(D):
                if (corner_mask >> d) & 1:
                    idx += (pos_grid_local[d] + 1) * PRIMES[d]
                else:
                    idx += pos_grid_local[d] * PRIMES[d]
            idx = idx % hashmap_size
            corner_indices.append(idx)
            
        # Fetch features and interpolate
        corner_features = []
        for idx in corner_indices:
            start = idx * C
            end = start + C
            corner_features.append(grids[l][start:end])
            
        # Trilinear interpolation
        f = [0.0] * C
        for corner_mask in range(1 << D):
            weight = 1.0
            for d in range(D):
                if (corner_mask >> d) & 1:
                    weight *= frac[d]
                else:
                    weight *= (1.0 - frac[d])
            for c in range(C):
                f[c] += weight * corner_features[corner_mask][c]
                
        concatenated_features.extend(f)
        
    return concatenated_features
```

### [VEG](4089-veg.md)
Not given in the sources.

### [Neural Network Volume Classification](5271-neural-network-volume-classification.md)
An interactive method for partitioning volumetric data into material classes by training a neural network on user-provided samples. Unlike traditional transfer function editing, which requires defining mappings in derived parameter spaces, this method replaces the transfer function space with a direct volume-space painting interface. It sets itself apart from implicit scene reconstruction methods by focusing on explicit material classification for visualization rather than novel view synthesis. The system provides real-time visual feedback, allowing users to iteratively refine the classification by painting on slicing planes.

### [Atlas-Net](6961-atlas-net.md)
Represents 3D surfaces as a collection of overlapping charts (surface patches), where each chart is parameterized by a continuous mapping from a 2D domain to 3D space learned via neural networks. It distinguishes itself from single-chart methods by using multiple independent or shared MLPs to cover complex topologies, trading increased memory cost for better geometric fidelity and the ability to handle arbitrary surface structures.

### [Dynamic MLP Maps](7360-dynamic-mlp-maps.md)
A neural representation for volumetric videos that models the radiance field of each frame as a set of shallow Multi-Layer Perceptrons (MLPs). The parameters of these MLPs are stored in 2D grids, called MLP maps, and are dynamically predicted by a shared 2D CNN decoder using a per-frame latent code. Unlike methods that store explicit MLP parameters for every static scene or use deep networks for dynamic scenes, this approach leverages 2D CNNs to predict parameters on the fly, compressing storage along the temporal domain and enabling real-time rendering speeds. It differs from tri-plane methods by predicting MLP maps instead of feature maps and from previous spatial decomposition methods by using a shared decoder rather than explicit storage.

### [Neural Voxel Fields](7824-neural-voxel-fields.md)
Replace the single global implicit function of standard NeRF with voxel-bounded implicit fields, assigning a trainable embedding to each vertex of a 3D grid to model RGB colors and volume density. This approach enables faster training than fully implicit methods, though it faces challenges when scaling to higher resolutions.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_neural_field_query(x, d, grid, decoder_weights):
    # x: 3D query position, d: viewing direction
    # grid: 3D array of embedding vectors v_{i,j,k} \in R^k
    # decoder_weights: parameters for the small decoder network
    # 1. Find the 6 nearest voxels (nearest-neighbor in 3D grid)
    # Compute grid indices by scaling x to grid dimensions
    ix = int(round(x[0] * (grid.shape[0] - 1)))
    iy = int(round(x[1] * (grid.shape[1] - 1)))
    iz = int(round(x[2] * (grid.shape[2] - 1)))
    # Clamp to valid bounds
    ix = max(0, min(ix, grid.shape[0] - 1))
    iy = max(0, min(iy, grid.shape[1] - 1))
    iz = max(0, min(iz, grid.shape[2] - 1))
    
    # 2. Aggregate information from the nearest voxels
    # Standard approach for voxel fields is to use the single nearest embedding [G]
    embedding = grid[ix, iy, iz]
    
    # 3. Decode to density and color
    # F_VoxelN(x, d; Theta, V) maps aggregated info to (c, sigma)
    # Assuming a simple linear decoder for demonstration [G]
    sigma = sum(decoder_weights['sigma'][c] * embedding[c] for c in range(len(embedding)))
    color = [sum(decoder_weights['color'][c][v] * embedding[c] for c in range(len(embedding))) for v in range(3)]
    
    return sigma, color
```

### [Viewshed Fields (VF) Learning](7849-viewshed-fields-vf-learning.md)
A method that learns an implicit probability distribution over oriented points (3D location $\mathbf{x}$ and viewing direction $\mathbf{d}$) to identify which viewpoints are likely to contain valid surface information for a given scene. Unlike standard NeRF rendering which traverses rays to compute color and density, VF Learning uses Normalizing Flows (NF) to map the distribution of observed oriented points to a simple latent Gaussian space. This allows for the generation of novel, geometrically consistent camera poses by sampling from the latent space and inverting the flow, which is particularly useful for NeRF registration and novel view initialization. It differs from sibling methods like [VoISDF](821-voisdf-volume-rendering-and-adaptive-sampling.md) or [Gaussian Head Avatar (GHA)](1478-gaussian-head-avatar-gha.md) by explicitly modeling the *likelihood of a view* rather than just the radiance or geometry at a point, enabling generative sampling of camera parameters.

### [SVGS-NeuralNetwork](8858-svgs-neuralnetwork.md)
A neural representation that combines 2D Gaussian surfels with a neural network to predict spatially varying color and opacity for each primitive. It addresses the limitation of standard Gaussian Splatting where primitives have constant attributes, enabling the reconstruction of complex textures on simple geometry. The representation shows strong expressive ability but requires significantly more parameters than bilinear and movable kernel designs.

### [Primitive-bound feature embedding](9161-primitive-bound-feature-embedding.md)
Anchors latent feature vectors to a local virtual scaffold that encapsulates each geometric primitive, rather than relying on a global static grid. This approach solves the scalability and editing limitations of globally anchored representations by allowing features to move with primitives during motion, deformation, or deletion.

### [Masked Wavelet Representation](9620-masked-wavelet-representation.md)
A compact representation for grid-based neural fields that utilizes a multi-level discrete wavelet transform (DWT) combined with a novel masking strategy to remove more than 95% of grid parameters without significant visual quality loss. It builds on [Neural and primitive-based representations](10-neural-and-primitive-based-representations.md) by transforming the spatial domain grid coefficients into a wavelet domain where sparsity is higher, allowing for aggressive pruning via learned alpha masks. Unlike standard grid methods or Discrete Cosine Transform (DCT) approaches, MWR is specifically designed to handle the non-repeating, non-smooth information typical in neural field grids, achieving superior compression and representation performance.

### [Marching Neurons](9793-marching-neurons.md)
An analytical isosurface extraction method that constructs the exact zero-level set of a ReLU-based neural implicit function by traversing its decision boundaries directly, rather than sampling a spatial grid. Unlike grid-based methods such as Marching Cubes or Dual Contouring, which introduce discretization errors and aliasing artifacts unless resolution is excessively high, Marching Neurons eliminates these artifacts by exploiting the piecewise-linear structure of the network to extract a high-fidelity mesh that faithfully captures the geometry encoded by the weights.

### [Neural Graph Mapping](11959-neural-graph-mapping.md)
A dynamic scene representation method that decomposes a volumetric scene into a collection of small, lightweight neural fields anchored to keyframes within a pose graph. It solves the problem of maintaining consistent, high-fidelity volumetric mapping in dynamic environments without requiring costly global reintegration or fixed scene boundaries. Unlike monolithic neural fields, it merges sparse visual tracking with dense neural mapping by allowing fields to deform locally when pose updates occur during loop closure.

### [NeuRBF](12030-neurbf.md)
A hybrid neural field model that enhances representation accuracy and compactness by combining adaptive radial basis functions (RBFs) with grid-based RBF interpolation. It generalizes earlier feature grid-based neural field methods by introducing multi-frequency sinusoidal composition to extend the frequencies encoded by each basis function, which are then decoded by an MLP for volume rendering with SDF reconstruction capabilities. Unlike standard grid-based methods where feature positions are fixed, NeuRBF uses general radial bases with flexible kernel positions and shapes for higher spatial adaptivity, while retaining grid-based RBFs for interpolation smoothness.

### [Monte Carlo Volumetric Estimation](12926-monte-carlo-volumetric-estimation.md)
Provides an unbiased estimator for dense volumetric reconstruction losses by using a sparse subset of samples, correcting for non-uniform sampling distributions via importance weights. It sets itself apart from naive subsampling by ensuring that the expected value of the estimated loss and its gradients match those of the full dense objective, allowing stochastic optimization to converge to the same optimum while significantly reducing computational cost. Unlike methods that rely on uniform sampling, which can be inefficient due to redundant low-information voxels, this method allows for importance-driven sampling of informative regions (e.g., high error or gradients) without introducing bias.

### [Patch-Grid](14449-patch-grid.md)
A compositional neural implicit representation that converts a Boundary Representation (B-Rep) into a neural implicit form by representing each surface patch as a zero-level set of a neural signed distance field (SDF). It solves the problem of representing sharp geometric features, open surface boundaries, and thin geometric features (slender tubes/narrow gaps) while maintaining high training efficiency (seconds), addressing the smoothing and long training times of standard MLP-based neural implicit representations. Unlike global CSG approaches like NH-Rep, Patch-Grid uses localized patch-grids to avoid interference between unrelated patches, and unlike NGLOD, it avoids sampling density issues by learning individual SDFs for separate patches.

### [3D Representation Formulation](16272-3d-representation-formulation.md)
Defines a scene function $F_\Theta: \mathbb{R}^d \rightarrow \mathbb{R}^k$ that maps continuous spatial coordinates (and potentially viewing direction or time) to signal vectors such as density, color, or geometric attributes. It provides a unified mathematical framework that categorizes and compares explicit/discrete structures (e.g., meshes, voxels) and implicit/neural fields (e.g., MLPs, signed distance fields). Unlike sibling methods that focus on specific parameterization strategies (such as [Gaussian Head Avatar](1478-gaussian-head-avatar-gha.md) or [Hash Grid Neural Fields](3855-hash-grid-neural-fields.md)), this formulation establishes the foundational taxonomy for how 3D data is structured, queried, and differentiated.

### [Training Optimization](17212-training-optimization.md)
Refers to the joint minimization of a total loss function with respect to neural network weights, feature grid parameters, and latent codes to reconstruct scenes from observations. It distinguishes itself from methods that optimize only weights or only latent codes by treating the feature grids and latent codes as learnable parameters alongside the network, enabling flexible reconstruction from single-view or sparse inputs without fixed encoders.

### [Gaussian and Primitive Splatting](17381-gaussian-and-primitive-splatting.md)
Gaussian and Primitive Splatting methods represent 3D scenes as a collection of parameterized volumetric primitives (typically Gaussians or neural-defined kernels) that are rasterized or splatted onto the image plane [G]. This approach solves the trade-off between the high expressivity of neural implicit fields and the high rendering speed of explicit primitives [G]. Unlike sibling methods like [MLP Neural Fields](3854-mlp-neural-fields.md) which rely on ray marching through a global network, this family achieves efficient rendering by approximating the volume rendering integral via analytic or semi-analytic integration of individual primitive contributions [G].

### [Planar Factorization](17382-planar-factorization.md)
Planar Factorization methods represent a continuous scene function by decomposing high-dimensional feature grids into lower-rank components, typically 2D planes or vectors, to reduce memory consumption and accelerate training compared to dense 3D voxel grids or black-box MLPs. It solves the high memory consumption of traditional voxel-based methods and the slow training times of MLP-based NeRFs by factoring the feature tensor into lower-rank components.

### [Feature Grid 3D Representation](17764-feature-grid-3d-representation.md)
The Feature Grid 3D Representation is a neural scene representation that extends the original NeRF framework by replacing the direct RGB color output with a multi-channel feature vector $F(\mathbf{x}) \in \mathbb{R}^C$ at every queried 3D position $\mathbf{x}$. It solves the problem of enabling high-level semantic or stylistic processing of 3D scenes by decoupling geometric appearance (density) from high-dimensional feature encoding. Unlike standard NeRF which outputs RGB directly, this method renders full-resolution feature maps via volume integration, which are subsequently mapped to RGB space using a 2D CNN decoder. This approach discards intermediate up-sampling operations, thereby eliminating multi-view inconsistency and aliasing artifacts common in stylized video rendering.

### [NeX (Neural Basis Expansion)](19608-nex-neural-basis-expansion.md)
A novel view synthesis method that extends the Multiplane Image (MPI) representation with neural basis expansion to capture complex view-dependent effects efficiently. Unlike standard MPIs which assume view-independent colors, NeX models the angular variation of radiance using learned basis functions, allowing it to reproduce sharp highlights and specular reflections that fixed-basis methods (like Spherical Harmonics) or sparse-input methods (like DeepView) struggle with. It builds on [Neural and primitive-based representations](10-neural-and-primitive-based-representations.md) by combining the structural efficiency of MPIs with the expressive power of implicit neural fields for specific parameter groups [G].

### [Lossless-INR](21176-lossless-inr.md)
A framework for 3D scientific volumetric data that achieves zero bit-error rate and bit-exact reconstruction by decomposing voxel values into binary bit-planes and reformulating reconstruction as a per-bit binary classification task. Unlike existing INR-based methods which are inherently lossy and leave a persistent gap from original data even with increased capacity, Lossless-INR guarantees exact reconstruction. It sets itself apart from siblings like [Hash Grid Neural Fields](3855-hash-grid-neural-fields.md) by combining bit-plane decomposition with octree block partitioning and ternary feature grids to make the optimization of zero-error classification tractable while keeping the representation compact.

### [Plenoptic Portable Neural Graphics (PPNG)](21190-plenoptic-portable-neural-graphics-ppng.md)
A volumetric neural feature representation that maps 3D spatial coordinates to color and opacity using a sinusoidal function-encoded feature volume. It solves the problem of compact, real-time neural rendering by leveraging feature sharing in the Fourier domain, which reduces parameter count compared to spatial coordinate-indexed volumes. Unlike spatial hashing or dense voxel grids, PPNG uses low-resolution 3D textures indexed by positional encoding slices, allowing it to fit on low-cost GPUs with limited memory while maintaining competitive rendering quality.

### Neural Anchors
Self-contained "baked" primitives used during inference where the dependency between the feature vector $f_i$ and the global hash grid position is severed [S5]. During rendering, operations such as rigid transformation or non-rigid deformation are performed by simply updating the explicit parameters, with no requirement for retraining or complex volumetric warping [S5]. Each anchor stores explicit geometry parameters ($\mu_i, \Sigma_i$) and an implicit appearance code $f_i$ [S5]. Unlike implicit NeRF frameworks that clip objects exiting the training volume, Neural Anchors maintain full rendering integrity by decoupling the sampling domain from static bounds [S5]. They can be bound to external physics engines (e.g., via tetrahedral cages or mesh skinning) to drive dynamic simulations including gravity, collisions, and soft-body deformations [S5].

### Anisotropic Neural Representation via Spherical Harmonics
A method that replaces the direct prediction of volume density and latent features with the prediction of Spherical Harmonic (SH) coefficients, allowing the scene geometry to be view-dependent (anisotropic) while keeping the MLP input isotropic (position only) [S6]. The rendered pixel color $\hat{C}(\mathbf{r})$ is computed using the volume rendering integral approximation with the estimated view-dependent density $\sigma(\mathbf{d}, \mathbf{k})$ and color $\mathbf{c}(\mathbf{d}, \mathbf{W})$ [S6]. The anisotropy regularization loss $\mathcal{L}_{\text{aniso}}$ is the mean squared norm of the anisotropic density and latent features over $N$ samples: $\mathcal{L}_{\text{aniso}} = \frac{1}{N} \sum_{i=1}^{N} (\|\sigma^{\text{aniso}}(\mathbf{d}_i, \mathbf{k}_i)\|_2^2 + \|\mathbf{e}^{\text{aniso}}(\mathbf{d}_i, \mathbf{W}_i)\|_2^2)$ [S6]. The maximal degree of the spherical harmonic basis $L$ is typically 3 [S6]. The output dimension of the first MLP $F_\theta$ is modified to $(L + 1)^2$ times the original output dimension to accommodate the SH coefficients for density and latent features [S6].

### Streamable Hybrid Representation
A technique to handle 4D inputs $(\mathbf{p}, t)$ in hybrid representations by streaming feature channels along the time dimension using a sliding window, reducing model size and enabling streaming [S7]. For a $T$ frame sequence, array entry $v$ in $V$ has dimension $F + k(T-1)$, where $k$ is newly needed channels per frame [S7]. For frame $t$, use channels $[kt, kt+F]$ in $V$ to compute $v_{\mathbf{p},t}$ [S7]. Feature channels are rearranged to ensure shared channels are aligned to the same index in the vector for smooth translation between frames [S7]. Temporal interpolation between observed frames $t_s$ and $t_{s+1}$ is enabled by: $v_{\mathbf{p},t} = \frac{t_{s+1}-t}{t_{s+1}-t_s} v_{\mathbf{p},t_{s+1}} + \frac{t-t_s}{t_{s+1}-t_s} v_{\mathbf{p},t_s}$ [S7]. The backbone (e.g., InstantNGP, TensoRF) can be any hybrid representation $V$ containing feature vector entries [S7].

### Component-wise representation strategy
Assigns different representation methods to different Gaussian attributes based on their signal characteristics: I-NGP for view-dependent color and R-VQ (multi-stage codebooks) for geometry [S8]. Neural fields efficiently represent continuous signals, while VQ works well for repetitive components. Near Gaussians share similar color but not guaranteed similar shape; similar shapes are found across the entire scene. I-NGP fails to successfully train for attributes other than color [S8]. This strategy is applied in compact 3D Gaussian representation methods to optimize storage and training efficiency by matching representation types to attribute properties [S8].

### Hybrid Volumetric Representation
A representation combining explicit voxel grids for density/features and implicit MLP for color to reduce computational burden [S9, unofficial]. Embedded feature $\mathbf{e}$ and density $\sigma$ are stored in voxel grids $V_f$ and $V_\sigma$ respectively [S9, unofficial]. These are retrieved by interpolating from voxel grids at position $\mathbf{p}$: $\sigma = \text{act}(\text{interp}(\mathbf{p}, V_\sigma))$ and $\mathbf{e} = \text{interp}(\mathbf{p}, V_f)$ [S9, unofficial].

## Background
The concept of representing 3D data using neural networks emerged as an alternative to explicit voxel grids, which suffer from memory scaling issues [S1, unofficial][S3, unofficial]. Early work by Liu et al. [41] and Mildenhall et al. [42] introduced differentiable rendering with neural implicit functions, allowing for the optimization of scene representations from 2D images [S3, unofficial]. Mildenhall et al. [42] specifically supported RGB images and view-dependent phenomena like specular reflection using Texture Fields [S3, unofficial]. The term "implicit" in this context refers to geometry defined "implicitly" by the weights of a neural network, differing from SDF literature and deep learning definitions (fixed points of dynamic systems) [S1, unofficial].

Key developments include the introduction of hash grid encodings (Instant-NGP) to accelerate training and inference [S2], and the factorization of feature grids into lower-rank components (Tri-planes, TensoRF) to reduce memory consumption [S2]. Recent advancements focus on dynamic scenes (Dynamic MLP Maps, Streamable Hybrid Representation) and hybrid explicit-implicit models (Neural Anchors, NeuRBF) to balance rendering speed, memory efficiency, and geometric fidelity [S5][S6][S7][S8][S9, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Benchmarking Implicit Neural Representation and Geometric Rendering in Real-Time RGB-D SLAM, https://doi.org/10.1109/cvpr52733.2024.02017, fetched 2026-10-26
[S3] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
[S4] What is Volumetric Rendering?, https://gamedev.stackexchange.com/questions/54949, fetched 2026-10-30 (unofficial)
[S5] IRIS: Intersection-aware Ray-based Implicit Editable Scenes, https://doi.org/10.48550/arXiv.2603.15368, fetched 2026-10-29
[S6] Improving Neural Volume Rendering via Learning View-Dependent Integral Approximation, https://doi.org/10.1109/tvcg.2025.3554692, fetched 2026-10-26
[S7] NeRFPlayer: A Streamable Dynamic Scene Representation with Decomposed Neural Radiance Fields, https://doi.org/10.1109/tvcg.2023.3247082, fetched 2026-10-26
[S8] Compact 3D Gaussian Representation for Radiance Field, https://doi.org/10.1109/cvpr52733.2024.02052, fetched 2026-10-26
[S9] SpikingNeRF: Making Bio-inspired Neural Networks See through the Real World, https://doi.org/10.48550/arxiv.2309.10987, fetched 2026-10-26 (unofficial)

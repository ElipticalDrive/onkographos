# Hash-grid anti-aliasing and regularization

Also called: Hash-grid regularization, Anti-aliased hash encoding, Scale-space NeRF, Simple-ZipNeRF

## Overview
This family of methods addresses high-frequency aliasing artifacts (floaters, noise) and overfitting inherent in multi-resolution hash-encoded NeRFs when trained on sparse or unstructured input data [S1, S3]. It sets itself apart from standard hash-grid approaches by explicitly modifying the training objective or network inputs to suppress high-frequency discontinuities, either through dual-model depth consistency [Simple-ZipNeRF](7424-simple-zipnerf.md), scale-space variance injection [Instant-NGP with Scale-Space Augmentation](20284-instant-ngp-with-scale-space-augmentation.md), or statistical down-weighting of hash queries [S3].

## Shared principles
The core mechanism relies on the multi-resolution hash encoding introduced in [Instant-NGP](20344-instant-ngp.md), where a 3D point $\mathbf{x}$ is encoded by querying $L$ hash tables [S1, S3]. For each level $\ell$, the 8 vertices of the enclosing voxel are hashed to indices in a table of size $T$, and their feature vectors are trilinearly interpolated to produce $\mathbf{f}_\ell$ [S1, S3]. These are concatenated and passed to an MLP [S1, S3]. Regularization is achieved by modifying this pipeline to prevent the MLP from learning sharp, high-frequency transitions that do not correspond to true geometry [S1, S3]. Common strategies include:
1. **Capacity Reduction:** Using smaller hash tables ($T_s \ll T$) to force feature sharing across 3D points, smoothing the latent space [S1].
2. **Scale-Space Augmentation:** Injecting a blur variance parameter $\Sigma$ into the MLP input to encourage interpolation across scales [20284-instant-ngp-with-scale-space-augmentation.md].
3. **Down-Weighting:** Scaling hash-grid features by a factor $\Delta_\ell$ derived from the pixel footprint to approximate integrated texture [S3].
4. **Depth Consistency:** Supervising the main model's depth against a smoother, regularized auxiliary model [7424-simple-zipnerf.md].

## Subtopics

### [Simple-ZipNeRF](7424-simple-zipnerf.md)
Simple-ZipNeRF is a regularized variant of ZipNeRF designed to mitigate floater artifacts in sparse input scenarios by training an auxiliary "augmented" model with reduced capacity [7424-simple-zipnerf.md]. It differs from standard ZipNeRF by introducing a secondary network with a smaller hash table that provides depth priors to regularize the main model, whereas Instant-NGP variants rely on scale-space augmentation or specific hash grid configurations without this explicit dual-model depth supervision [7424-simple-zipnerf.md].

### [Instant-NGP with Scale-Space Augmentation](20284-instant-ngp-with-scale-space-augmentation.md)
This method adapts the Instant-NGP architecture for robust, high-fidelity reconstruction from short, unstructured mobile videos, specifically targeting sim2real transfer pipelines where accurate contact geometry is required [20284-instant-ngp-with-scale-space-augmentation.md]. It distinguishes itself from standard Instant-NGP by integrating a scale-space augmentation technique that injects Gaussian blur variance as an explicit MLP input, thereby enabling the network to interpolate samples in scale-space and significantly improving reconstruction quality at lower resolutions [20284-instant-ngp-with-scale-space-augmentation.md]. Unlike [Simple-ZipNeRF](7424-simple-zipnerf.md), which focuses on memory compression via zippering, this method prioritizes geometric compactness and anti-aliasing through distortion loss and scale-space interpolation [20284-instant-ngp-with-scale-space-augmentation.md].

### [Instant-NGP](20344-instant-ngp.md)
Instant-NGP is a method for accelerating the training and rendering of Neural Radiance Fields (NeRFs) by replacing conventional positional encodings with a multi-resolution hash encoding and optimizing the rendering pipeline for real-time performance [20344-instant-ngp.md]. It solves the prohibitive computational cost of traditional NeRFs, which require hours to days to train, by offloading representational burden from a deep MLP to efficient hash-table lookups and interpolation [20344-instant-ngp.md]. It sets itself apart from its siblings by combining this specific hash encoding with a fully-fused, shallow neural network and occupancy-grid-based ray marching, achieving speedups of up to 1000x compared to vanilla NeRF [20344-instant-ngp.md].

### ZipNeRF Augmentation
**Definition:** An augmented version of ZipNeRF designed to prevent overfitting and distortions (floaters, incorrect object placement) when trained with sparse input views by reducing hash table size and constraining the sampling domain [S1].
**Steps:**
1. Reduce the size of the hash table from $T$ to $T^s < T$ to encourage feature sharing across more 3D points, preventing the MLP $N_1$ from learning discontinuities in volume density [S1].
2. Sample 3D points $p_i$ along the ray in the s-domain in the range $s \in [s_{near}, 1]$ instead of $s \in [0, 1]$ to ensure objects are placed at least at a certain distance away from the camera [S1].
3. Use the depth estimates from the augmented model to supervise the main model [S1].
**Pitfalls:**
* Reducing the hash table size allows ZipNeRF to avoid collisions and map nearby points to independent entries, enabling the MLP to learn sharp depth edges and floaters [S1].
* Employing the s-domain modification in the main model is detrimental to learning or rendering objects that are truly close to the camera [S1].

### PSH Encoding for Cloud Rendering
**Definition:** An implementation strategy using Per-Scene Hash (PSH) encoding to balance memory efficiency and rendering speed by caching the diffuse component and querying the specular network online [S2, unofficial].
**Steps:**
1. Build an initial hash table to store features only for voxels surrounding the hit points, allowing finer grid resolution with acceptable parameter scale [S2, unofficial].
2. Decouple the neural network into a diffuse encoder and a specular encoder ($E_s$) [S2, unofficial].
3. Cache the diffuse component in the hash grid to avoid online querying [S2, unofficial].
4. Apply PSH encoding exclusively to the specular encoder ($E_s$) and query it online for each ray [S2, unofficial].
**Parameters:**
* Query Frequency: The specular network is queried online, while the diffuse is cached [S2, unofficial].

### Hash-Grid Anti-Aliasing via Down-Weighting
**Definition:** A down-weighting strategy applied to hash-grid queries to suppress high-frequency aliasing artifacts during rendering, derived from a statistical approximation of the pixel footprint [S3].
**Steps:**
1. During rendering, query the hash-grid at level $\ell$ by hashing $s_\ell \mathbf{x}^*$ and applying trilinear interpolation [S3].
2. Multiply the interpolated result by the precomputed down-weighting factor $\Delta_\ell$ before feeding it to the MLP [S3].
**Formulas:**
* The down-weighting factor for hash-grid level $\ell$ is: $\Delta_\ell = 1 - \exp(-f^2 / (2\pi s_\ell t^*)^2)$ [S3].
* Here, $f$ is the focal length, $s_\ell$ is the scale factor for level $\ell$, and $t^*$ is the depth along the ray [S3].
* The pixel footprint in world space is modeled as a 2D isotropic normal distribution $\mathcal{N}$ with mean $\mathbf{x}^* = \mathbf{o} + t^*\mathbf{d}$ (where $\mathbf{o}$ is origin, $\mathbf{d}$ is direction) and standard deviation $t^*/f$, parallel to the image plane [S3].
* The integrated texture is approximated by evaluating the hash-grid at the ray intersection point $\mathbf{x}^*$ and scaling by $\Delta_\ell$: $\mathbb{E}[H_\ell(s_\ell \mathbf{x})] \approx \Delta_\ell \cdot H_\ell(s_\ell \mathbf{x}^*)$ [S3].
**Comparison:**
* Differs slightly from the original ZipNeRF down-weighting factor proposed by Barron et al., but achieves the same artifact suppression with a simpler derivation [S3].

## Background
Originating from the need to stabilize Neural Radiance Fields trained on sparse views, this family builds on the multi-resolution hash encoding introduced by Müller et al. in Instant-NGP [S1, S3]. Simple-ZipNeRF was proposed by Liu et al. to address floaters in sparse settings [S1]. Scale-space augmentation was introduced for mobile video reconstruction [20284-instant-ngp-with-scale-space-augmentation.md]. Anti-aliasing via down-weighting was detailed in Nexels [S3]. These methods are widely used in real-time rendering, sparse view synthesis, and mobile AR/VR applications where computational efficiency and geometric accuracy are critical [S1][S2, unofficial][S3].

## Sources
[S1] Simple-RF: Regularizing Sparse Input Radiance Fields with Simpler Solutions, https://arxiv.org/abs/2404.19015v5, fetched 2026-10-27
[S2] NEPHELE: A Neural Platform for Highly Realistic Cloud Radiance Rendering, https://arxiv.org/abs/2303.04086v1, fetched 2026-10-27 (unofficial)
[S3] Nexels: Neurally-Textured Surfels for Real-Time Novel View Synthesis with Sparse Primitives, https://doi.org/10.1007/978-3-032-37531-5_9, fetched 2026-10-28

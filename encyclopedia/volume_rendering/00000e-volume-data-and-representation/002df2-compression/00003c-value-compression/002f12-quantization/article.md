# Quantization

Also called: Quantization with Matrix

## Overview
Quantization is the process of mapping continuous or high-precision values to a discrete set of representable levels [G]. It serves as the primary lossy compression mechanism in transform-based volume data compression [S1]. It reduces the bit-depth of coefficients to minimize storage and bandwidth requirements [S1]. For neural network parameters, it reduces memory footprint and bandwidth requirements [G]. Unlike sibling methods that focus on spatial redundancy (e.g., [Vector Quantization](907-vector-quantization.md)) or predictive coding (e.g., [Predictive and Differential Coding](4393-predictive-and-differential-coding.md)), this family focuses on the direct discretization of values, often integrated with entropy coding to form the core of the compression pipeline [S1].

## Shared principles
All methods in this family share the mechanism of mapping a continuous value $x$ to a discrete value $\hat{x}$ using a quantization function $Q(\cdot)$ [G]. In transform-based contexts, this is applied to coefficients $R(u,v,w)$ using a scaling factor $S_q$ and a quantization matrix $Q(u,v,w)$:
$$ \hat{R}(u,v,w) = \text{round}\left( \frac{R(u,v,w)}{S_q \times Q(u,v,w)} \right) $$
[S1]. The scaling factor $S_q$ allows for dynamic bitrate adjustment, enabling adaptive streaming [S1]. The quantization matrix entries are typically constructed based on psycho-visual experiments to prioritize significant frequency components [S1]. The inverse operation, unquantization, converts the integer indices or quantized values back to floating-point ranges, often using a scale factor and rounding offsets to preserve precision [G].

## Subtopics

### [Vector Quantization](907-vector-quantization.md)
Groups neighboring voxels into blocks and maps their attribute vectors to the closest representative entry in a learned codebook. It solves the problem of high storage requirements for volumetric data by exploiting spatial redundancy, replacing individual voxel storage with compact indices. Unlike [Scalar Quantization](5726-scalar-quantization.md) which treats values independently, VQ clusters correlated attributes, achieving higher compression ratios for data with significant similarity between blocks.

### [Attribute Quantization](1912-attribute-quantization.md)
Attribute Quantization is a lossy compression technique that reduces the precision of voxel attributes, specifically colors and normals, to lower memory footprint while maintaining perceptual quality. It solves the problem of excessive memory usage in attribute arrays by leveraging human perception limits to merge similar values, thereby improving the efficiency of subsequent palette-based or entropy coding stages. Unlike [Scalar Quantization](5726-scalar-quantization.md) which treats values independently, or [Vector Quantization](907-vector-quantization.md) which maps blocks to codebooks, Attribute Quantization specializes in perceptual spaces (CIELAB) and geometric representations (Octahedron Normal Vectors) to maximize visual fidelity per bit.

### [Scalar Quantization](5726-scalar-quantization.md)
Scalar quantization (per-block) is a random-access decompression method used in compressed volume rendering to reconstruct voxel values on-the-fly without full decompression into system memory. It solves the problem of storing large volumetric datasets in limited GPU memory by mapping a block of data to a local range defined by its minimum and maximum values, allowing parallel reconstruction of individual voxels.

### [Chroma Subsampling](6512-chroma-subsampling.md)
Chroma subsampling reduces the bitrate of volumetric color data by lowering the resolution of chrominance components (U, V) while maintaining full resolution for luminance (Y). Unlike direct subsampling which causes significant information loss in sparse volumes, this method defines one color value for every eight adjacent corners, preserving color quality at low bitrates.

### [Post-finetune Refinement](12641-post-finetune-refinement.md)
Post-finetune Refinement is a compression method that uses a small number of bits to enhance the reconstruction quality of important voxels, compensating for losses introduced by coarse quantization. It operates as a residual correction step on decoded features or voxel grids, jointly training for rate and distortion to enhance spatial correlation and reduce model size. Unlike sibling methods that focus on the quantization mapping itself (e.g., [Scalar Quantization](5726-scalar-quantization.md)) or vector-level optimization (e.g., [Vector Quantization](907-vector-quantization.md)), this method refines features after initial encoding to maintain rate-distortion performance.

### [Unquantization Functions](13872-unquantization-functions.md)
Unquantization functions convert integer quantized values back to half-precision float range. They serve as the inverse operation to the quantization step in transform-based volume data compression.

### [Neural Network Parameter Quantization](16222-neural-network-parameter-quantization.md)
Neural Network Parameter Quantization compresses the weights, biases, and latent codes of neural networks used for volumetric data representation by mapping continuous floating-point values to discrete representations. It reduces the memory footprint and bandwidth requirements of high-precision neural volume models [G]. Unlike sibling methods that focus on vector quantization or attribute-specific subsampling, this family applies direct quantization to network parameters, often integrating the process into the training loop or using post-training clustering to maintain queryability.

### [Gaussian Parameter Quantization](19694-gaussian-parameter-quantization.md)
Gaussian Parameter Quantization is a set of methods applied to the predicted parameters of 2D Gaussian Splatting representations to reduce bit-per-pixel (bpp) and inference time while maintaining reconstruction quality. It addresses the challenge of compressing feed-forward predicted Gaussian primitives without reintroducing per-image iterative post-optimization, which is common in optimization-based pipelines. Unlike sibling methods that may rely on fixed bit-widths or vector quantization, this approach focuses on adaptive range parameterization for uniform quantization, specifically comparing Per-image Range, Learned Global Range, and Adaptive Range variants.

### [Bit Plane Quantization](23744-bit-plane-quantization.md)
Bit plane quantization is a lossy compression technique that represents each wavelet coefficient as a sum of a small number of one-byte integers (bit planes) with common offsets and steps, enabling efficient entropy coding. It differs from scalar quantization by iteratively decomposing the dynamic range of residuals into multiple discrete levels, allowing for finer control over the approximation error relative to the original data magnitude.

### Lossy Quantization for Coarsened Patches
Lossy compression for coarsened patches in the bintree hierarchy where quantization error $q$ is proportional to coarsening error $c$: $q = qc$, where $q$ is a fixed constant usually $< 1$ [S2]. A single unified error is recomputed and nested for each patch [S2]. Quantization levels are restricted to power-of-two multiples of vertical resolution $\Delta z$ for efficient bit-shift implementation [S2]. The shift $k$ is calculated as: $k = \lceil \log_2(\varepsilon_q / \Delta z) \rceil + 1$ if $\varepsilon_q \ge \Delta z$, else $0$ [S2]. All finest level vertices have zero shift [S2]. Vertices are classified as boundary (corners $C$, legs $L$, hypotenuse $H$) and interior $I$ [S2]. Corners are stored at full precision [S2]. Quantization of original height values (not residuals) ensures adjacent patches agree on shared boundaries [S2].

### HSV Colour Sorting
A technique to preserve colour quality during DXT1 compression by reordering colours based on HSV values [S3, unofficial]. The effectiveness of HSV sorting depends on which component (H, S, or V) is the most frequent in the voxel data’s set of colours [S3, unofficial].

### Interpolation Symmetry Quantization
A method to improve the accuracy of quantized weights by exploiting the symmetry of linear interpolation between segments [S4]. It quantizes both $w$ and $1 - w$ using the codebook generated by the scalar quantizer and keeps the representation resulting in the lower error [S4]. It stores either $(i, j, w)$ or $(j, i, 1 - w)$ in the output stream [S4]. The linear interpolation is defined as $(1 - w)s_i + w s_j$, where $(i, j, w)$ is equivalent to $(j, i, 1 - w)$ [S4].

### Position Lattice Quantization
An attempted method to compress Gaussian positions by quantizing them to a lattice structure and embedding positional constraints into the training process [S5]. It fails to compress positions without introducing significant rendering error [S5]. It is identified as a future research direction for end-to-end positional compression [S5].

### Vector Quantization Rendering
Applies vector quantization in the spatial domain to compress the volume [S6, book]. It directly renders the quantized blocks using regular spatial domain volume rendering algorithms [S6, book].

### Progressive Quantization
A strategy to refine anchor attribute values progressively [S7]. Initial decoding uses Round quantization with Gaussian entropy modeling; subsequent refinements use trit-plane quantization with trinomial entropy modeling [S7]. For initial decoding ($\Delta m^a_s = 1$), the value $f$ is quantized using Round with step $q_s$: $\hat{f}_s = \text{Round}(f, q_s)$ [S7]. The entropy is modeled with a Gaussian distribution $\phi(x | \mu_s, \sigma_s)$ [S7]. For refinement ($\Delta m^a_s = 0$), trit-plane quantization is used [S7]. The range is defined as $[\hat{f}_{s-1} - q_{s-1}/2, \hat{f}_{s-1} + q_{s-1}/2]$ [S7]. This range is subdivided into three equal sub-intervals with midpoints: $\{\hat{f}_{s-1} - q_{s-1}/3, \hat{f}_{s-1}, \hat{f}_{s-1} + q_{s-1}/3\}$ [S7]. Entropy modeling for refinement predicts trinomial probabilities $p_s = \{p_{s,c}\}_{c=1,2,3}$ using $\text{MLP}(\hat{f}_{s-1}, f_h, \lambda_s)$ [S7]. The probability of quantized value $\hat{f}_s$ is $p_T(\hat{f}_s) = p_{s,u}$ [S7]. The step size is $q_s = q_1 / 3^{s-1}$ for the initial decoding step at level $s$, where $q_1$ is the step size at level 1 [S7]. This unifies quantization paths during training [S7].

### Huffman Coding for Quantized Weights
Entropy coding of quantized weights using a single combined Huffman code table to avoid flag bits required when encoding parameters inside and outside $[-1, 1]$ separately [S8, unofficial]. The code table size is the sum of centroid count $N$ and number of unique parameters outside $[-1, 1]$ [S8, unofficial]. Separate coding requires a flag bit: Entropy $\approx \mathcal{H}(S_1) + \mathcal{H}(S_2) + 1$ [S8, unofficial]. Combined coding eliminates the flag bit: Entropy $\mathcal{H}(\{S_1, S_2\}) < \mathcal{H}(S_1) + \mathcal{H}(S_2) + 1$, resulting in lower bitrate despite higher theoretical entropy [S8, unofficial].

## Background
Quantization in volume rendering has evolved from simple scalar methods to complex, learning-based approaches. Early work applied vector quantization in the spatial domain to compress volumes, allowing direct rendering of quantized blocks [S6, book]. Transform-based methods, such as those using 3D DCT, introduced quantization matrices constructed from psycho-visual experiments to manage bitrate and quality [S1]. More recently, with the rise of neural representations like NeRF and 3D Gaussian Splatting, quantization has become critical for compressing network parameters and Gaussian attributes [S5]. Techniques like Gaussian Parameter Quantization use adaptive range parameterization to maintain feed-forward efficiency [S1]. Progressive quantization strategies have also been developed to refine anchor values iteratively, balancing compression and fidelity [S7].

## Sources
[S1] Neural Residual Radiance Fields for Streamably Free-Viewpoint Videos, https://doi.org/10.1109/cvpr52729.2023.00016, fetched 2026-10-26
[S2] On-the-fly decompression and rendering of multiresolution terrain, https://doi.org/10.1145/1730804.1730815, fetched 2026-11-01
[S3] Compression of Sequential Voxel Data for Sequence-based Animation, https://core.ac.uk/download/620674356.pdf, fetched 2026-10-26 (unofficial)
[S4] The Mixture Graph-A Data Structure for Compressing, Rendering, and Querying Segmentation Histograms, https://doi.org/10.1109/tvcg.2020.3030451, fetched 2026-10-26
[S5] Compressed 3D Gaussian Splatting for Accelerated Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.00985, fetched 2026-10-26
[S6] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S7] PCGS: Progressive Compression of 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2503.08511, fetched 2026-10-26
[S8] Distilled Low Rank Neural Radiance Field with Quantization for Light Field Compression, https://core.ac.uk/works/391353499, fetched 2026-10-30 (unofficial)

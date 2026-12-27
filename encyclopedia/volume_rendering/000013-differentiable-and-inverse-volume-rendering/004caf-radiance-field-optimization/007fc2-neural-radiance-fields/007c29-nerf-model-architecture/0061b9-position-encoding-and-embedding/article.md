# Position Encoding and Embedding
## Overview
Position Encoding and Embedding maps low-dimensional input coordinates to a high-dimensional feature space to help neural networks approximate high-frequency functions and recover scene details [S1, unofficial]. It addresses the spectral bias of deep learning models, which naturally prefer low-frequency functions [S1, unofficial].

## Shared principles

## Subtopics

### [Frequency-Modulated Position Encoding](15897-frequency-modulated-position-encoding.md)
**What it is:** A positional encoding scheme that maps 3D spatial coordinates and view directions into a high-frequency feature space for neural radiance field optimization.
**What sets it apart:** It narrows the encoding interval compared to standard NeRF positional encoding by using exponents $0, 0.5, \dots, L-1$ instead of integer powers of 2, providing finer basis function support for frequency modulation.
**When to choose it:** Use it when finer frequency modulation is required, as it serves as the core encoding mechanism in the AFNet architecture.

### [Neural Light Fields with Ray-Space Embedding](17616-neural-light-fields-with-ray-space-embedding.md)
**What it is:** A view synthesis method that maps 4D ray-space parameters directly to integrated radiance, enabling rendering with a single network evaluation per pixel.
**What sets it apart:** It distinguishes itself from NeRF by learning a function on 4D ray space via a dedicated embedding network that remaps inputs into an interpolable latent space, solving the poor interpolation quality that results when using standard NeRF architectures for light field parameterization.
**When to choose it:** Choose it for small-baseline light fields where single-evaluation rendering is desired and convex hull assumptions hold.

### [Ray-Space Embedding Network with Local Affine Transformation](18128-ray-space-embedding-network-with-local-affine-transformation.md)
**What it is:** A neural light field representation that uses a ray-space embedding network to predict local affine transformations for color computation, enabling view-dependent effects and multi-view consistency without explicit geometry.
**What sets it apart:** It sets itself apart from its siblings by explicitly learning a local linear approximation of the view-dependent radiance field via affine parameters, rather than relying solely on high-frequency positional encoding or feature-based interpolation.
**When to choose it:** Use it when explicit local linear approximations of view-dependent radiance are needed, particularly for subdivided light field representations.

### [Skeleton-Relative Encoding](18148-skeleton-relative-encoding.md)
**What it is:** A method that transforms query locations and view directions into local bone-relative coordinate systems before processing them through a NeRF network, explicitly incorporating domain knowledge of human body part linkage.
**What sets it apart:** It sets itself apart from standard position encoding by decomposing the scene into articulated parts, allowing the model to learn pose-dependent deformations and rigid body motion rather than treating the human as a static or globally deforming volume.
**When to choose it:** Choose it for dynamic human scene modeling where articulated bone transformations must be explicitly modeled.

### [Position Encoding](18204-position-encoding.md)
**What it is:** A technique that transforms low-frequency coordinate representations into high-frequency information using sine and cosine functions, increasing dimensionality to help deep networks approximate high-frequency functions.
**What sets it apart:** It addresses the spectral bias of deep neural networks, which tend to focus on learning low-frequency functions while ignoring high-frequency details.
**When to choose it:** Use it as the standard baseline for encoding 3D positions and view directions in neural radiance fields to prevent high-frequency spatial information loss.

### [Random Offset Annealed Fourier Encoding](18686-random-offset-annealed-fourier-encoding.md)
**What it is:** A positional encoding scheme that maps 3D coordinates to a higher-dimensional vector by combining Fourier basis functions with random Gaussian offsets and an annealing schedule.
**What sets it apart:** It solves the optimization landscape issues of standard NeRF encoding, specifically axis-alignment artifacts and striping, by breaking the alignment of frequency bands.
**When to choose it:** Choose it when standard NeRF encoding suffers from axis-alignment artifacts or striping, as the random offsets rotate the frequency basis to avoid singularities.

### Low-Frequency Only Neural Radiance Field
**What it is:** A neural field that uses only low-frequency positional encoding to model rough geometry [S1, unofficial].
**What sets it apart:** Unlike standard NeRF which uses high-frequency PE for both geometry and appearance, this method separates rough geometry (low-freq, ray-based) from fine details (high-freq, point-based) [S1, unofficial].
**When to choose it:** Use it to interpolate smoothly and avoid overfitting in few-shot settings, serving as a regularizer for a subsequent high-frequency field [S1, unofficial].

### NeRF with mipNeRF-style sampling and hashtable encoding
**What it is:** A NeRF training configuration that integrates mipNeRF-style sampling with a hashtable-based positional encoding [S2].
**What sets it apart:** It improves rendering quality at lower resolutions and reduces stair-stepping artifacts by appending the diagonalised variance to the sample position, feeding blurred training samples into the network, using swish activations instead of relu, and adding a final layernorm before the last MLP layer [S2].
**When to choose it:** Choose it when sim2real transfer of vision-guided bipedal motion skills is required, as used in the NeRF2Real pipeline [S2].

### High-Frequency Added Neural Radiance Field
**What it is:** A neural field equipped with high-frequency positional encoding that models fine details and extrapolates periodic patterns in unobserved regions [S1, unofficial].
**What sets it apart:** It complements the low-frequency field by adapting to periodic patterns, whereas the low-frequency field alone fails to extrapolate high-frequency periodic signals [S1, unofficial].
**When to choose it:** Use it after training a low-frequency field to fit fine details, supervised by the low-frequency field's geometry/depth output [S1, unofficial].

## Background
The concept of positional encoding in neural radiance fields originates from the seminal NeRF paper by Mildenhall et al. (2020) [S1, unofficial]. The original work introduced hierarchical sine/cosine encoding to overcome the spectral bias of MLPs, which naturally prefer low-frequency functions [S1, unofficial]. This allowed the network to represent high-frequency details like sharp edges and fine textures [S1, unofficial]. Subsequent works have expanded on this foundation, introducing variations such as frequency modulation [15897], random offsets [18686], and ray-space embeddings [17616] to address specific challenges like optimization stability, axis-alignment artifacts, and efficient light field parameterization [S1, unofficial].

## Sources
[S1] Harnessing Low-Frequency Neural Fields for Few-Shot View Synthesis, https://doi.org/10.48550/arxiv.2303.08370, fetched 2026-10-29 (unofficial)
[S2] NeRF2Real: Sim2real Transfer of Vision-guided Bipedal Motion Skills using Neural Radiance Fields, https://doi.org/10.1109/icra48891.2023.10161544, fetched 2026-10-29

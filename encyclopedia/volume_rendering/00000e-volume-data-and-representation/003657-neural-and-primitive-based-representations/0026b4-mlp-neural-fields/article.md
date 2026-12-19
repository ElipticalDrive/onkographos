# MLP Neural Fields


## Overview
MLP Neural Fields define a continuous scene function $F_\Theta: \mathbb{R}^d \rightarrow \mathbb{R}^k$ using a Multi-Layer Perceptron (MLP) to map spatial coordinates (and optionally viewing direction) to signal values such as density, color, or occupancy [S1, unofficial]. They solve the problem of discretization artifacts and memory scaling inherent in voxel-based representations by providing an infinite-resolution, compact implicit representation [G]. Unlike siblings such as [Gaussian Head Avatar (GHA)](1478-gaussian-head-avatar-gha.md) which use explicit primitives, or [Hash Grid Neural Fields](3855-hash-grid-neural-fields.md) which use sparse lookups, MLP Neural Fields rely entirely on the non-linear interpolation capacity of the network weights to store scene information [G].

## Shared principles
All methods in this family define a scene function $F_\Theta: \mathbb{R}^d \rightarrow \mathbb{R}^k$ using a neural network or a set of parameterized primitives [G]. The input is a continuous coordinate vector (typically 3D spatial position $\mathbf{x}$, potentially augmented with viewing direction $\mathbf{d}$ or time $t$), and the output is a signal vector (e.g., density $\sigma$ and color $\mathbf{c}$) [G]. The network or primitives are trained by minimizing a loss between rendered observations and ground truth images [G].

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

## Subtopics

### [VoISDF Volume Rendering and Adaptive Sampling](821-voisdf-volume-rendering-and-adaptive-sampling.md)
VoISDF models volume density as a transformed Signed Distance Function (SDF) to improve geometry reconstruction. It sets itself apart by extracting the surface as the zero level-set of the learned SDF and employing an adaptive sampling algorithm based on a theoretical error bound for the opacity approximation, avoiding random sampling artifacts. Choose it when precise geometry reconstruction with adaptive sampling is required.

### [NeRF MLP Architecture](910-nerf-mlp-architecture.md)
The NeRF MLP Architecture is a multi-layer perceptron that maps 3D spatial coordinates and viewing directions to volume density and view-dependent color. It sets itself apart from siblings like [Scene Representation Networks (SRN)](1150-scene-representation-networks-srn.md) and [SIREN Neural Field](1250-siren-neural-field.md) by employing a two-branch fully-connected structure with ReLU activations and positional encoding to enforce multiview consistency. Choose it as the standard baseline for view-dependent radiance field synthesis.

### [Scene Representation Networks (SRN)](1150-scene-representation-networks-srn.md)
Scene Representation Networks represent a continuous 3D scene as an opaque surface implicitly defined by an MLP that maps 3D world coordinates to a feature vector. It sets itself apart by using a differentiable ray marcher that regresses surface intersection points via learned step sizes, rather than volumetric alpha compositing. Choose it for end-to-end training from 2D images and camera poses without depth or shape supervision.

### [SIREN Neural Field](1250-siren-neural-field.md)
The SIREN Neural Field parameterizes a continuous scene function using an MLP with sinusoidal activation functions. It sets itself apart from standard MLP Neural Fields by mitigating spectral bias, enabling the representation of high-frequency details and computing well-behaved higher-order derivatives. Choose it when capturing sharp edges or requiring differentiable rendering and surface reconstruction.

### [MLP Neural Field](1256-mlp-neural-field.md)
The MLP Neural Field is a baseline method for representing continuous scenes by mapping spatial coordinates directly to signal values using a standard Multi-Layer Perceptron. It sets itself apart by using smooth activations like ReLU or Tanh, making it susceptible to spectral bias and slower convergence for high-frequency details. Choose it as a control or baseline for comparison against specialized architectures.

### [Neural Network 3D Object Representation](11278-neural-network-3d-object-representation.md)
Neural Network 3D Object Representation (Occupancy Networks) represents 3D geometry as a continuous implicit function mapping coordinates to an occupancy probability. It sets itself apart by defining the output signal specifically as a binary occupancy probability rather than density/color, allowing representation of objects with arbitrary or changing topology. Choose it for explicit mesh-free geometry reconstruction.

### [Neural Confidence Field](11343-neural-confidence-field.md)
The Neural Confidence Field augments a standard NeRF with an auxiliary output predicting a confidence score for each 3D location and viewing direction. It sets itself apart by explicitly modeling uncertainty to weight gradients for scene representation and pose parameters. Choose it when camera poses are unknown or inaccurate to stabilize joint optimization.

### [Dictionary Fields](11944-dictionary-fields.md)
Dictionary Fields factorize a continuous signal into the element-wise product of a spatially varying coefficient field and a shared global basis field. It sets itself apart from single-factor models by jointly optimizing both components, allowing the basis to capture reusable structures while coefficients handle local details. Choose it when balancing reconstruction quality with memory efficiency and training speed.

### Neural Dependence Fields (NDFs)
NDFs learn the statistical dependencies between spatial locations across ensemble members by mapping pairs of 3D coordinates to Pearson correlation or mutual information values [S2, unofficial]. The method operates on a single time step and tends to smooth fine-scale correlation structures due to hash table capacity constraints [S2, unofficial]. On a 1000-member weather ensemble (250 × 352 × 20), NDFs achieved 87.63 dB PSNR for self-correlation fields with 9 ms inference, 26× faster than GPU-computed Pearson correlation and five orders of magnitude faster than CPU mutual information estimation, at over 6,000× compression relative to storing all pairwise correlations [S2, unofficial].

### Perturbation Field Modeling
This variant introduces a parametrized perturbation field $D$ to reparameterize the MLP input coordinates, allowing uncertainty estimation by measuring maximum tolerated perturbation without retraining the base model [S3]. The parameters of the perturbation field $\omega$ have shape $R^{M \times D}$, where $M$ is the grid size storing displacement vectors and $D$ is the vector dimension [S3]. Medium density and color are assumed constant and are not affected by perturbations [S3].

### DreamEditor
DreamEditor is a mesh-based representation method for local editing [S4]. It converts the original neural field into a mesh-based representation, back-projects the 2D mask onto the mesh to identify editing regions, and utilizes SDS loss to optimize color and geometry features and vertex positions within the selected regions [S4].

## Background
Neural fields were introduced as a field parameterized fully or in part by a neural network, mapping spatio-temporal coordinates to a physical quantity [S1, unofficial]. The concept has been adapted for 3D scene representation, radiance fields, and scientific volume modeling [G]. Prior methods like SRN demonstrated MLPs could represent continuous scenes from unposed images, while later architectures like SIREN addressed spectral bias in ReLU networks [G]. Occupancy Networks adapted the approach for binary geometry representation [G].

## Sources
[S1] Introduction to Neural Fields - inovex GmbH, https://www.inovex.de/de/blog/introduction-to-neural-fields/, fetched 2026-10-29 (unofficial)
[S2] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S3] Bayesian uncertainty analysis for underwater 3D reconstruction with neural radiance fields, https://doi.org/10.1016/j.apm.2024.115806, fetched 2026-10-29
[S4] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28

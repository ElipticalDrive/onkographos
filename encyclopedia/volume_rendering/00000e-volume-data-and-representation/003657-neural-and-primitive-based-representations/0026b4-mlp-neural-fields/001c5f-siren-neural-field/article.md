# SIREN Neural Field

Also called: H-Siren Implicit Neural Representation, SIREN, SIREN activations, Sine Neural Field, Sinusoidal Representation Networks, Sitzmann et al. (2020b) periodic activation

## Overview
The SIREN Neural Field is an Implicit Neural Representation (INR) that parameterizes a continuous scene function $F_\Theta: \mathbb{R}^d \rightarrow \mathbb{R}^k$ using a Multi-Layer Perceptron (MLP) with sinusoidal activation functions [S1][S2, S4, S7, unofficial]. It solves the problem of spectral bias in standard ReLU-based MLPs, which inherently prioritize low-frequency signals and fail to capture high-frequency geometric details or sharp gradients required for high-fidelity volume rendering and surface reconstruction [S2, S6, S7, unofficial]. Unlike [MLP Neural Fields](3854-mlp-neural-fields.md) which use smooth, piecewise-linear activations, SIREN uses periodic sine activations to enable the network to represent high-frequency signals and compute well-behaved analytical derivatives [S2, S4, unofficial].

## How it works
**Inputs and Outputs:**
The network takes a continuous coordinate vector $\mathbf{x}$ as input [S4, S7, unofficial]. For volumetric data, $\mathbf{x} \in \mathbb{R}^3$ represents spatial coordinates (typically normalized to $[-1, 1]^3$) [S2, S4, S7, unofficial]. The output is typically a scalar intensity $\phi$ [S4, S7, unofficial] or a vector containing density $\sigma$ and color $\mathbf{c}$ [S2, unofficial].

**Data Structures:**
The model is a fully connected MLP. The architecture is defined by the following parameters:
*   `in_features`: Dimensionality of input coordinates (e.g., 3) [S2, unofficial].
*   `hidden_features`: Width of hidden layers [S2, unofficial].
*   `hidden_layers`: Number of hidden sine layers [S2, unofficial].
*   `out_features`: Dimensionality of output values (e.g., 1 for intensity, 4 for density+color) [S2, unofficial].
*   `bias`: Boolean, whether linear layers carry a bias (default True) [S2, unofficial].
*   `last_layer_linear`: Boolean, if True, the final layer is linear instead of sine (default False) [S2, unofficial].
*   `first_omega_0`: Frequency parameter for the first layer (default 20.0) [S2, unofficial].
*   `hidden_omega_0`: Frequency parameter for hidden layers (default 20.0) [S2, unofficial].

**Initialization:**
Proper initialization is critical for stability and convergence [S3]. Let $n$ be the fan-in (number of input features) for a given layer [S4, unofficial].
1.  **Input Layer:** Weights $w_i$ are initialized uniformly from $U(-1/n, 1/n)$ [S2, S4, unofficial].
2.  **Hidden Layers:** Weights $w_h$ are initialized uniformly from $U(-\sqrt{6/n/\omega_0}, \sqrt{6/n/\omega_0})$ [S2, S4, unofficial].
3.  **Output Layer:** If `last_layer_linear` is True, weights are initialized uniformly from $U(-\sqrt{6/n/\omega_0}, \sqrt{6/n/\omega_0})$ where $n$ is `hidden_features` [S2, unofficial]. If False, it uses the sine activation with `hidden_omega_0` [S2, unofficial].

**Activation Function:**
The core activation is the sine function [S7, unofficial]. For a layer with frequency parameter $\omega$, the activation is $\sigma(x) = \sin(\omega x)$ [S4, unofficial].
*   Note: Some implementations (e.g., H-Siren) modify the input layer activation to $\sigma_i(x) = \sin(\omega_0 \sinh(2x))$ to handle the input range differently, but the standard SIREN definition uses $\sin(\omega_0 x)$ for the first layer as well [S4, unofficial]. The sources primarily cite the standard sine initialization [S2, S4, unofficial].

**Training Steps:**
1.  **Coordinate Sampling:** Sample 3D spatial coordinates $\mathbf{x}$ from the volume domain [S1]. Coordinates are typically normalized to $[-1, 1]$ [S2, S4, unofficial].
2.  **Forward Pass:** Pass coordinates through the MLP [S1]. The input is cloned with gradients enabled to allow differentiation with respect to coordinates [S2, unofficial].
3.  **Loss Computation:** Compare the network output (intensity, density, or signed distance) against ground truth values (e.g., voxel intensities or signed distances from a point cloud) using a loss function such as L1 or smoothL1 [S1][S4, unofficial].
4.  **Backpropagation:** Compute gradients with respect to network weights $\Theta$ [S1][S7, unofficial]. Gradients with respect to coordinates are computed when needed for derivative-based losses [G].
5.  **Optimization:** Update weights using an optimizer (e.g., Adam) [S1, S8].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch

class SIRENLinear(torch.nn.Module):
    def __init__(self, in_features, out_features, is_first=False, omega=20.0):
        super().__init__()
        self.omega = omega
        self.is_first = is_first
        self.linear = torch.nn.Linear(in_features, out_features, bias=True)
        
        # Initialize weights according to SIREN paper [S2, S4, unofficial]
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / in_features
                self.linear.weight.uniform_(-bound, bound)
            else:
                bound = math.sqrt(6.0 / in_features / omega)
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        out = self.linear(x)
        return torch.sin(self.omega * out)

class SIREN(torch.nn.Module):
    def __init__(self, in_features, hidden_features, hidden_layers, out_features, 
                 first_omega_0=20.0, hidden_omega_0=20.0, last_layer_linear=False):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        
        # Input layer
        self.layers.append(SIRENLinear(in_features, hidden_features, is_first=True, omega=first_omega_0))
        
        # Hidden layers
        for _ in range(hidden_layers):
            self.layers.append(SIRENLinear(hidden_features, hidden_features, is_first=False, omega=hidden_omega_0))
            
        # Output layer
        if last_layer_linear:
            self.layers.append(torch.nn.Linear(hidden_features, out_features, bias=True))
        else:
            self.layers.append(SIRENLinear(hidden_features, out_features, is_first=False, omega=hidden_omega_0))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```

**Edge Cases and Pitfalls:**
*   **Spectral Bias:** Standard ReLU MLPs suffer from spectral bias, learning low frequencies faster than high frequencies [S4, S6, unofficial]. SIREN mitigates this but requires careful initialization [S3].
*   **Lightweight Architectures:** In intentionally underparameterized (lightweight) architectures, SIREN periodic activations may lack fine detail compared to ReLU; ReLU is sometimes chosen to minimize parameters at the cost of high-frequency fidelity [S6, unofficial].
*   **Derivatives:** SIREN allows analytical calculation of derivatives (gradient, Laplacian) which is useful for volume rendering and surface extraction, unlike discrete grids which require interpolation [S4, unofficial].
*   **Memory vs. Inference:** While memory cost decouples from spatial resolution (fixed network size), inference cost requires a full forward pass per query, which can be slow for high-resolution rendering [S5, unofficial].

## Subtopics

### [Fourier Positional Encoding](1267-fourier-positional-encoding.md)
Fourier Positional Encoding (FPE) maps low-dimensional input coordinates (such as 3D spatial positions or 2D viewing directions) into a higher-dimensional feature space using a deterministic sequence of sinusoidal functions at exponentially increasing frequencies. It solves the problem of spectral bias in Multi-Layer Perceptrons (MLPs), where ReLU-based networks inherently prioritize smooth, low-frequency signals and fail to capture high-frequency scene details from raw coordinates. Unlike [Uncertainty-Aware SIREN](10449-uncertainty-aware-siren.md), which incorporates uncertainty estimates into the field representation, FPE is a fixed (or optionally learned) input transformation that lifts the query space to enable the MLP to represent fine geometric and appearance details.

### [Uncertainty-Aware SIREN](10449-uncertainty-aware-siren.md)
Uncertainty-Aware SIREN is a method for estimating prediction confidence in implicit neural representations (INRs) of steady-state vector fields. It addresses the gap where standard neural fields do not quantify prediction confidence, which is critical for downstream scientific decisions. It sets itself apart from its parent [SIREN Neural Field](1250-siren-neural-field.md) by augmenting the architecture with residual blocks and dropout layers to output uncertainty metrics alongside predicted vector values.

### Single Field Fitting
A variant for rendering single-object fits via PDDF, requiring a single network evaluation per pixel [S8]. Normals and curvatures are obtained using one or more backward passes for the same oriented point used in the single forward pass [S8]. It uses SIREN MLPs (sine nonlinearity) to allow for higher-order derivatives [S8]. In ablation experiments on the Stanford Bunny, 100K samples of each data type were used, with held-out errors measured on 25K samples [S8]. Ablating S-type data damages performance across all sample types, and ablation of T-type data is most damaging for $L_\xi$-A error [S8].

### MDF Extraction and UDF Estimation
A method to train a small SIREN network $g_v$ (5 hidden layers, size 128) mapping position to $K_c$ candidate directions: $g_v: \mathbb{R}^3 \rightarrow S^2 \times K_c$ [S8]. Given $p$, candidates are $\{v^*_i\} = g_v(p)$ [S8]. The loss for training $g_v$ is:
$$ L_{v^*} = \frac{1}{K_c} \sum_i [d(p, v^*_i(p)) - \xi(p, v^*_i(p))] + \frac{2\tau_{in}}{K_c^2 - K_c} \sum_i \sum_{j \neq i} v^*_i(p)^T v^*_j(p) + \frac{\tau_d}{K_c} \sum_i [v^*_i(p)^T n(p, v^*_i(p)) + 1]^2 $$
Parameters: $K_c = 5$, $\tau_n = 5e-3$, $\tau_d = 0.1$ [S8]. Optimization uses 10^4 iterations, Adam (LR: $10^{-4}$, $\beta_1=0.9$, $\beta_2=0.999$), with 4096 points per update [S8].

### FFEINR
Implicit neural representations applied to flow field Super-Resolution (SR) using spatially and temporally decoupled SIREN networks enhanced by ConvLSTM-based feature extraction to enable arbitrary-scale upscaling [S5, unofficial]. This approach has only been demonstrated on 2D flow fields [S5, unofficial].

### SIREN Lipschitz Bound
A method to compute the theoretical Lipschitz bound $\lambda$ for a Signed Distance Field represented by a SIREN model [S9]. The gradient is $\nabla f = \nabla \bigcirc_{j=i}^n f_j$ [S9]. The theoretical Lipschitz bound is $\lambda \leq \bigcap_{i=1}^n w_i$ (note: source text uses intersection symbol $\bigcap$, likely implying product or bound calculation based on weights) [S9]. $w_i$ are the weights of the SIREN layers [S9].

## Operating characteristics
*   **Time Complexity:** Inference cost is proportional to the number of network layers and hidden units, requiring a full forward pass per query [S5, unofficial]. Training time can range from minutes to hours depending on network capacity and target fidelity [S5, unofficial]. SIREN reaches sharp reconstruction in ~100 steps, whereas ReLU-MLP may not converge in 2000 steps [S2, unofficial].
*   **Memory Complexity:** Memory cost decouples from spatial resolution; the network size is fixed regardless of the volume resolution it represents [S1][S5, unofficial]. A typical SIREN model can be ~5.7 MB, an order of magnitude smaller than CNN-based alternatives [S5, unofficial].
*   **Strengths:** Captures high-frequency details that ReLU networks smooth away [S2, S5, S7, unofficial]; allows analytical calculation of derivatives (gradient, Laplacian) [S4, unofficial]; memory-efficient for large volumes [S1][S4, unofficial]; resolution-independent inference [S5, unofficial].
*   **Limitations:** Per-query inference cost is high compared to grid lookups [S5, unofficial]; fitting time is significant [S5, unofficial]; in lightweight configurations, may lack fine detail compared to ReLU [S6, unofficial]; limited demonstration on 2D flow fields for FFEINR variant [S5, unofficial].
*   **When to Use:** High-fidelity reconstruction of complex structures, medical volume data compression, scenarios requiring analytical derivatives (e.g., sphere tracing, gradient-based optimization), and when memory is constrained relative to resolution [S1][S4, S5, S7, unofficial].
*   **When Not to Use:** Real-time applications requiring extremely fast per-pixel queries without precomputation; lightweight models where parameter count is strictly minimized and high-frequency fidelity is not critical [S6, unofficial].

## Background
The SIREN (Sinusoidal Representation Networks) method was introduced by Sitzmann et al. in 2020 [S1][S2, S6, S7, unofficial]. It was developed to address the limitations of standard MLPs in representing high-frequency signals, a problem known as spectral bias [S2, S4, S6, unofficial]. The method parameterizes Implicit Neural Representations (INRs) using sinusoidal activation functions and a specific weight initialization scheme to ensure stability and good convergence [S3]. It has been widely adopted in various fields including medical image compression [S1][S7, unofficial], electron tomography [S4, unofficial], and surface reconstruction [S3][S6, unofficial]. The architecture has influenced many other works in surface representation [S3].

## Sources
[S1] An end-to-end implicit neural representation architecture for medical volume data., https://doi.org/10.1371/journal.pone.0314944, fetched 2026-10-26
[S2] Yonghao-Lee/differentiable-rendering, https://github.com/Yonghao-Lee/differentiable-rendering, fetched 2026-10-26 (unofficial)
[S3] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
[S4] Missing Wedge Inpainting and Joint Alignment in Electron Tomography through Implicit Neural Representations, https://arxiv.org/abs/2512.08113, fetched 2026-10-27 (unofficial)
[S5] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S6] On the Effectiveness of Weight-Encoded Neural Implicit 3D Shapes, https://doi.org/10.48550/arxiv.2009.09808, fetched 2026-10-27 (unofficial)
[S7] Bournemouth University Research Online [BURO] - A Novel Implicit Neural Representation for Volume Data., https://eprints.bournemouth.ac.uk/38355/, fetched 2026-10-29 (unofficial)
[S8] Probabilistic Directed Distance Fields for Ray-Based Shape Representations, https://doi.org/10.1109/tpami.2025.3594225, fetched 2026-10-29
[S9] The PhaseTree: Multiphase Signed Distance Fields, https://doi.org/10.1145/3811379, fetched 2026-10-26

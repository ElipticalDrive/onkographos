# SIREN Neural Field

Also called: H-Siren Implicit Neural Representation, SIREN, SIREN activations, Sine Neural Field, Sinusoidal Representation Networks, Sitzmann et al. (2020b) periodic activation

## Overview
The SIREN Neural Field is an Implicit Neural Representation (INR) that parameterizes a continuous volumetric function mapping 3D spatial coordinates to scalar intensity values using a Multi-Layer Perceptron (MLP) with sinusoidal activation functions [S1][S2, unofficial][S4, unofficial]. It solves the problem of spectral bias in standard ReLU-based MLPs, which inherently prioritize low-frequency signals and fail to capture high-frequency geometric details or sharp edges in volumetric data [S6, unofficial][S7, unofficial]. Unlike [MLP Neural Fields](3854-mlp-neural-fields.md) which use smooth activations like ReLU or tanh, SIREN’s periodic activations enable the network to represent high-frequency details and compute well-behaved analytical derivatives, making it suitable for tasks requiring precise gradient information such as surface reconstruction and volume rendering [S2, unofficial][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D spatial coordinate vector $\mathbf{x} = (x, y, z)$, typically normalized to the domain $[-1, 1]^3$ [S4, unofficial][S2, unofficial].
*   **Output:** A scalar value $\phi$ representing voxel intensity, density, or signed distance [S4, unofficial][S5, unofficial].

**Data Structures:**
The network is a fully connected MLP consisting of an input layer, $L$ hidden layers, and an output layer [S4, unofficial][S2, unofficial].
*   **Weights:** $W_l$ for layer $l$.
*   **Biases:** $b_l$ for layer $l$.
*   **Activation:** The sine function $\sin(\cdot)$ for hidden layers (and optionally the input layer, depending on the variant) [S7, unofficial][S4, unofficial].

**Initialization:**
Proper initialization is critical for convergence [S3][S4, unofficial]. The weights are drawn from uniform distributions scaled by the fan-in $n$ (number of input features to the layer) and frequency hyperparameters $\omega_0$ [S4, unofficial][S2, unofficial].

1.  **Input Layer Weights ($W_0$):**
    $$ W_0 \sim U\left(-\frac{1}{n}, \frac{1}{n}\right) $$
    where $n$ is the number of input features (e.g., 3 for 3D coordinates) [S4, unofficial][S2, unofficial].

2.  **Hidden Layer Weights ($W_h$):**
    $$ W_h \sim U\left(-\frac{\sqrt{6/n}}{\omega_0}, \frac{\sqrt{6/n}}{\omega_0}\right) $$
    where $n$ is the number of input features to the hidden layer, and $\omega_0$ is a hyperparameter controlling the frequency [S4, unofficial][S2, unofficial].

3.  **Output Layer Weights:**
    If the final layer is linear (common for intensity/density outputs), weights are initialized similarly to hidden layers but may use a different frequency parameter $\omega_{out}$ or standard initialization [S2, unofficial]. If the final layer uses sine activation, the same hidden layer initialization applies [S2, unofficial].

**Parameters:**
*   $\omega_0$: Frequency hyperparameter. Typical value: 30 [S4, unofficial]. Other implementations use 20.0 for both first and hidden layers [S2, unofficial].
*   `first_omega_0`: Frequency for the first layer. Default: 20.0 [S2, unofficial].
*   `hidden_omega_0`: Frequency for hidden layers. Default: 20.0 [S2, unofficial].
*   `hidden_features`: Width of hidden layers.
*   `hidden_layers`: Number of hidden sine layers.
*   `last_layer_linear`: Boolean. If True, the final layer is linear; otherwise, it uses sine activation [S2, unofficial].
*   `bias`: Boolean. Whether linear layers carry a bias. Default: True [S2, unofficial].

**Algorithm:**
The forward pass computes the continuous function $f_\theta(\mathbf{x})$ [S5, unofficial]. The input coordinates are cloned with gradients enabled so the output can be differentiated with respect to the coordinates [S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def siren_forward(x, weights, biases, first_omega_0, hidden_omega_0, last_layer_linear):
    """
    Forward pass for a SIREN network.
    
    Args:
        x: Input coordinates, shape [B, 3].
        weights: List of weight matrices [W_0, W_1, ..., W_L].
        biases: List of bias vectors [b_0, b_1, ..., b_L].
        first_omega_0: Frequency for the first layer.
        hidden_omega_0: Frequency for hidden layers.
        last_layer_linear: Boolean, if True last layer is linear, else sine.
        
    Returns:
        Output scalar values, shape [B, 1].
    """
    import math

    def matmul(A, B):
        return [[sum(a * b for a, b in zip(row_A, col_B)) for col_B in zip(*B)] for row_A in A]

    def add(A, b):
        return [[a + bi for a, bi in zip(row_A, b)] for row_A in A]

    def scale(A, s):
        return [[a * s for a in row_A] for row_A in A]

    def sin(A):
        return [[math.sin(a) for a in row_A] for row_A in A]

    h = x
    
    # Input to first hidden layer
    z = add(matmul(h, weights[0]), biases[0])
    h = sin(scale(z, first_omega_0))
    
    # Hidden layers
    for l in range(1, len(weights) - 1):
        z = add(matmul(h, weights[l]), biases[l])
        h = sin(scale(z, hidden_omega_0))
        
    # Output layer
    z = add(matmul(h, weights[-1]), biases[-1])
    if last_layer_linear:
        output = z
    else:
        output = sin(scale(z, hidden_omega_0))
        
    return output
```

**Training:**
The network is trained end-to-end by minimizing a loss function (e.g., L1 or smooth L1) between the predicted values and ground truth voxel intensities or signed distances [S1][S4, unofficial].
*   **Optimizer:** Adam [S1][S8].
*   **Learning Rate:** $5 \times 10^{-5}$ [S6, unofficial] or $10^{-4}$ [S8].
*   **Epochs/Steps:** 200 epochs [S6, unofficial] or ~1000 steps for image fitting [S2, unofficial]. SIREN converges sharply in ~100 steps, whereas ReLU-MLP may not converge in 2000 steps [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Spectral Bias:** Standard MLPs suffer from spectral bias, learning low frequencies faster [S7, unofficial].
*   **Lightweight Architectures:** In intentionally underparameterized models, SIREN may lack fine detail compared to ReLU if complexity is too low [S6, unofficial].
*   **Derivatives:** SIREN allows analytical calculation of derivatives, which is advantageous for surface normals and curvatures [S4, unofficial].
*   **Coordinate Range:** Inputs should follow the $[-1, 1]$ convention to match the initialization scaling [S2, unofficial].

## Subtopics

### [Fourier Positional Encoding](1267-fourier-positional-encoding.md)
Fourier Positional Encoding (FPE) maps low-dimensional input coordinates into a higher-dimensional feature space using sinusoidal functions at exponentially increasing frequencies. It solves the problem of spectral bias in MLPs by lifting the query space, enabling the network to represent fine details. Unlike [Uncertainty-Aware SIREN](10449-uncertainty-aware-siren.md), which incorporates uncertainty estimates, FPE is a fixed (or optionally learned) input transformation.

### [Uncertainty-Aware SIREN](10449-uncertainty-aware-siren.md)
Uncertainty-Aware SIREN estimates prediction confidence in implicit neural representations of steady-state vector fields. It addresses the gap where standard neural fields do not quantify confidence, which is critical for scientific decisions. It sets itself apart from [SIREN Neural Field](1250-siren-neural-field.md) by augmenting the architecture with residual blocks and dropout layers to output uncertainty metrics alongside predicted values.

### Single Field Fitting
A method for rendering single-object fits via PDDF, requiring a single network evaluation per pixel [S8]. Normals and curvatures are obtained using backward passes on the same oriented point used in the forward pass [S8]. It uses SIREN MLPs (sine nonlinearity) to allow for higher-order derivatives [S8]. Ablating S-type data damages performance, and ablation of T-type data is most damaging for $L_\xi$-A error [S8].

### MDF Extraction and UDF Estimation
A method to extract Multi-Directional Fields (MDF) and estimate Unsigned Distance Functions (UDF) using a small SIREN network $g_v$ mapping position to $K_c$ candidate directions [S8]. The loss function includes terms for distance, angular separation, and normal alignment:
$$ L_{v^*} = \frac{1}{K_c} \sum_i [d(p, v^*_i(p)) - \xi(p, v^*_i(p))] + \frac{2\tau_{in}}{K_c^2 - K_c} \sum_i \sum_{j \neq i} v^*_i(p)^T v^*_j(p) + \frac{\tau_d}{K_c} \sum_i [v^*_i(p)^T n(p, v^*_i(p)) + 1]^2 $$
Parameters: $K_c=5$, $\tau_n=5 \times 10^{-3}$, $\tau_d=0.1$. Optimized for $10^4$ iterations with Adam [S8].

### FFEINR
Implicit neural representations applied to flow field Super-Resolution (SR) using spatially and temporally decoupled SIREN networks enhanced by ConvLSTM-based feature extraction [S5, unofficial]. It enables arbitrary-scale upscaling but has only been demonstrated on 2D flow fields [S5, unofficial].

### SIREN Lipschitz Bound
A method to compute the theoretical Lipschitz bound $\lambda$ for a Signed Distance Field represented by a SIREN [S9]. The gradient is $\nabla f = \nabla \bigcirc_{j=i}^n f_j$ [S9]. The theoretical Lipschitz bound is $\lambda \leq \bigcap_{i=1}^n w_i$ (note: source text uses intersection symbol, likely implying product or bound calculation based on weights) [S9].

## Operating characteristics
*   **Memory Complexity:** Decouples from spatial resolution [S5, unofficial]. Memory cost is fixed based on network size (e.g., ~5.7 MB for CoordNet [S5, unofficial], or ~0.07 MB for a small 3-layer SIREN [S7, unofficial]), allowing arbitrary query density without storing explicit voxels [S5, unofficial][S7, unofficial]. This prevents GPU memory overflow for large volumes [S1].
*   **Time Complexity:** Inference cost is high per query, requiring a full forward pass for each point [S5, unofficial]. Training time can range from minutes to hours depending on network capacity and target fidelity [S5, unofficial].
*   **Performance:** SIREN reaches sharp reconstructions in ~100 steps, significantly faster than ReLU-MLP which may fail to converge in 2000 steps [S2, unofficial]. It outperforms ReLU and tanh activations in representing high-frequency details [S7, unofficial].
*   **Strengths:** Memory efficiency, analytical derivatives, ability to represent high-frequency signals, resolution-independent inference [S4, unofficial][S5, unofficial].
*   **Limitations:** High per-query inference cost, potential for instability in lightweight architectures [S5, unofficial][S6, unofficial].
*   **When to Use:** When memory is constrained, high-frequency detail is critical, or analytical derivatives are needed (e.g., surface reconstruction, volume rendering) [S4, unofficial][S5, unofficial].
*   **When Not to Use:** For very lightweight models where ReLU suffices [S6, unofficial].

## Background
The SIREN Neural Field was introduced by Sitzmann et al. (2020b) [S6, unofficial]. It was developed to address the limitations of ReLU-based MLPs in representing high-frequency signals, a problem known as spectral bias [S6, unofficial][S7, unofficial]. The method parameterizes Implicit Neural Representations (INRs) using sinusoidal activation functions and a specific weight initialization scheme to ensure stability and convergence [S3]. Variants include H-Siren (using $\sin(\omega_0 \sinh(2x))$ for input) [S4, unofficial] and applications in flow field super-resolution (FFEINR) [S5, unofficial].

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

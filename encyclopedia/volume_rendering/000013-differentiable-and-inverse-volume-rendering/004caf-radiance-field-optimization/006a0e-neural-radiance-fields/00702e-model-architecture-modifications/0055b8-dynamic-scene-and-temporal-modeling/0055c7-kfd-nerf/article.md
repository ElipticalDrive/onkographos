# KFD-NeRF

Also called: Kalman Filter Guided Deformation Field NeRF, Kalman Filter Guided Dynamic NeRF

## Overview
KFD-NeRF is a dynamic neural radiance field method that models the 4D radiance field as a dynamic system with temporally varying states, estimated using a Kalman filter to combine observations from input data and predictions based on local linear motion equations [S1]. It differs from sibling methods like [Gear-NeRF](13848-gear-nerf.md) or [NeRF with Time Parameter](14705-nerf-with-time-parameter.md) by explicitly separating motion estimation into an observer branch (direct observation via a shallow MLP) and a predictor branch (history-based prediction), fusing them via a learnable Kalman gain [S1]. Unlike feature-interpolation approaches (e.g., [KPlanes](15546-dynamic-scene-and-temporal-modeling.md)), it uses deformation fields which are smoother and easier for MLPs to fit due to inductive smoothness bias [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D spatial coordinates $\mathbf{x}$, viewing direction $\mathbf{d}$, and timestamp $t_i$.
*   **Output:** Volume density $\sigma$, view-dependent color $\mathbf{c}$, and deformation field $\Delta \mathbf{x}$ (used to warp $\mathbf{x}$ to canonical space) [S1].

**Data Structures:**
1.  **Tri-plane Representation:** Three mutually orthogonal 2D planes encoding the canonical space [S1]. Features from these planes are concatenated with raw coordinate inputs to handle coordinate shift errors [S1].
2.  **Observer MLP:** A two-layer shallow MLP taking $(\mathbf{x}, t_i)$ as input [S1]. It outputs mean observation $\mathbf{y}_{t_i}$ and noise-related terms $\boldsymbol{\varepsilon}_{t_i}$ [S1].
3.  **Kalman Gain Network:** A linear layer $f$ taking $(\boldsymbol{\varepsilon}_{t_i}, \boldsymbol{\varepsilon}_{t_{i-1}}, t_i, t_{i-1})$ as input to compute Kalman gain $K_{t_i}$ [S1].

**Numbered Steps:**
1.  **Observer Query:** For current timestamp $t_i$, query the observer MLP with $\mathbf{x}$ and $t_i$ to obtain observation $\mathbf{y}_{t_i}$ and noise terms $\boldsymbol{\varepsilon}_{t_i}$ [S1].
2.  **Velocity Approximation:** Calculate velocity $\mathbf{v}_{t_i}$ using deformations from the two previous frames:
    $$ \mathbf{v}_{t_i} = (\Delta \mathbf{x}_{t_{i-1}} - \Delta \mathbf{x}_{t_{i-2}}) / \Delta t_i $$
    where $\Delta t_i = t_i - t_{i-1}$ [S1].
3.  **Prediction:** Compute the predicted deformation state $\hat{\Delta \mathbf{x}}_{t_i}^{-}$ using local linear motion:
    $$ \hat{\Delta \mathbf{x}}_{t_i}^{-} = 2\Delta \mathbf{x}_{t_{i-1}} - \Delta \mathbf{x}_{t_{i-2}} $$
    [S1].
4.  **Kalman Gain Calculation:** Compute $K_{t_i}$ using the linear layer $f$ with inputs $\boldsymbol{\varepsilon}_{t_i}, \boldsymbol{\varepsilon}_{t_{i-1}}, t_i, t_{i-1}$ [S1].
5.  **Deformation Estimation:** Combine observation and prediction:
    $$ \hat{\Delta \mathbf{x}}_{t_i} = \hat{\Delta \mathbf{x}}_{t_i}^{-} + K_{t_i} (\mathbf{y}_{t_i} - \hat{\Delta \mathbf{x}}_{t_i}^{-}) $$
    [S1].
6.  **Warping:** Warp real-space points $\mathbf{x}$ to canonical space $\mathbf{x}'$ using $\hat{\Delta \mathbf{x}}_{t_i}$ [S1].
7.  **Rendering:** Query the radiance field (using tri-plane features and $\mathbf{x}'$) to get $\sigma$ and $\mathbf{c}$, then render via standard volume rendering [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def relu(x):
    return max(0.0, x)

def sigmoid(x):
    return 1.0 / (1.0 + exp(-x))

def concat(a, b, axis=-1):
    # Standard concatenation along the specified axis [G]
    return [a[i] + b[i] for i in range(len(a))]

def trilinear_interpolate(grid, x):
    # Standard trilinear interpolation on a 3D tensor [G]
    # x is normalized to [0, 1]
    # Returns interpolated feature vector
    ...

def query_tri_plane(x, planes):
    features = []
    for plane in planes:
        features.append(trilinear_interpolate(plane, x))
    return concat(features, axis=-1)

def mlp_forward(x, d, weights):
    # Standard MLP forward pass for density and color [G]
    h = x
    for w in weights:
        h = relu(h @ w.T)
    sigma = exp(h[..., :1])
    color = sigmoid(h[..., 1:])
    return sigma, color

def kfd_nerf_forward(x, d, t_i, t_prev, t_prev_prev, observer_mlp, kalman_gain_net, tri_plane, mlp_weights):
    # Step 1: Observer for current frame
    y_ti, eps_ti = observer_mlp(x, t_i)
    
    # Step 2: Get previous deformations and noise terms
    dx_prev, eps_prev = observer_mlp(x, t_prev)
    dx_prev_prev, eps_prev_prev = observer_mlp(x, t_prev_prev)
    
    # Step 3: Velocity Calculation
    dt = t_i - t_prev
    v_ti = (dx_prev - dx_prev_prev) / dt
    
    # Step 4: Prediction
    dx_pred_minus = 2 * dx_prev - dx_prev_prev
    
    # Step 5: Kalman Gain
    K_ti = kalman_gain_net(eps_ti, eps_prev, t_i, t_prev)
    
    # Step 6: Final Deformation
    dx_est = dx_pred_minus + K_ti * (y_ti - dx_pred_minus)
    
    # Step 7: Warp to Canonical Space
    x_canonical = x + dx_est
    
    # Step 8: Tri-plane Feature Extraction
    features = query_tri_plane(x_canonical, tri_plane)
    input_features = concat(features, x_canonical)
    
    # Step 9: Radiance Field Query
    sigma, color = mlp_forward(input_features, d, mlp_weights)
    
    return sigma, color, dx_est
```

**Formulas:**
*   **Kalman Loss:** Minimizes error between observation and estimated deformation:
    $$ \mathcal{L}_{kf} = \frac{1}{\mathcal{N}} \sum_{\mathbf{x} \in \mathcal{N}} \| \mathbf{y}_{t_i} - \hat{\Delta \mathbf{x}}_{t_i} \|_2^2 $$
    where $\mathcal{N}$ is the batch of points [S1].
*   **Canonical Observation Loss:** Soft regularization for frame $t_0$:
    $$ \mathcal{L}_{co} = \frac{1}{\mathcal{N}} \sum_{\mathbf{x} \in \mathcal{N}} \mathbb{1}(t) \Delta \mathbf{x} $$
    where $\mathbb{1}(t) = 1$ if $t=0$ and $0$ otherwise [S1].
*   **Total Variation Loss:** Applied to each tri-plane to encourage sparse edges:
    $$ \mathcal{L}_{tv}(\mathbf{x}) = \frac{1}{|C|} \sum_{c, i, j} (\| \mathbf{x}_c^{i,j} - \mathbf{x}_c^{i-1,j} \|_2^2 + \| \mathbf{x}_c^{i,j} - \mathbf{x}_c^{i,j-1} \|_2^2) $$
    where $c$ is a plane from the tri-plane collection $C$, and $i, j$ are indices on the plane's resolution [S1].
*   **Total Loss:**
    $$ \mathcal{L} = \mathcal{L}_{image} + \mathcal{L}_{kf} + \mathcal{L}_{co} + \mathcal{L}_{prop} + \lambda_{tv} \mathcal{L}_{tv} $$
    where $\mathcal{L}_{prop}$ is a proposal consistency loss [S1].

**Parameters:**
*   **Total Variation Weight ($\lambda_{tv}$):** $1 \times 10^{-4}$ [S1].
*   **Observer MLP Depth:** 2 layers [S1].
*   **Spatial Representation:** Tri-plane [S1].

**Edge Cases and Pitfalls:**
*   **Initial Training:** Predictions primarily influence the process to facilitate convergence for frames with substantial motion [S1].
*   **Late Training:** Observations take precedence to recover precise and fine-grained motion details [S1].
*   **Coordinate Shift:** Finite resolution tri-planes cause coordinate shift errors; mitigated by concatenating raw coordinates with encoded features [S1].
*   **Canonical Space Regularization:** KFD-NeRF replaces hard zero-masking at $t_0$ with a soft canonical observation loss to avoid making the canonical space too complex for warping [S1].
*   **Training Schedule:** Gradually release training images in chronological order to ensure previous frames offer ample priors for current frame learning [S1].

## Operating characteristics
*   **Time Complexity:** Training time is comparable to other dynamic NeRF methods [S1].
*   **Memory Complexity:** The tri-plane representation significantly reduces memory consumption compared to high-resolution MLP-based backbones, enabling fast canonical space reconstruction [S1].
*   **Performance (Synthetic):** PSNR 35.73 dB, SSIM 0.984, LPIPS 0.045, Average 0.0131 [S1].
*   **Performance (Real):** PSNR 28.75 dB, SSIM 0.891, LPIPS 0.115, Average 0.0389 [S1].
*   **Strengths:** High-quality motion reconstruction, efficient convergence due to tri-plane, smooth deformation fields [S1].
*   **Limitations:** Relies on local linear motion assumption; may struggle with highly non-linear or abrupt motions not captured by the predictor [S1].

## Background
KFD-NeRF was introduced by Li, Niu, Zhong, Nobuhara, Nishino, and Zheng in 2024 [S1]. It draws inspiration from control theory, modeling the 4D radiance field as a dynamic system [S1]. It improves upon previous methods like D-NeRF by replacing the MLP-based spatial representation with a tri-plane and integrating a Kalman filter for deformation estimation [S1].

## Sources
[S1] KFD-NeRF: Rethinking Dynamic NeRF with Kalman Filter, https://doi.org/10.1007/978-3-031-72995-9_1, fetched 2026-10-26

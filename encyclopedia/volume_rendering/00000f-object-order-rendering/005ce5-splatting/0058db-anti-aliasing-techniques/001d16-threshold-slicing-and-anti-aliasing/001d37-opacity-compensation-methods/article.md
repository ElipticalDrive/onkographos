# Opacity Compensation Methods


## Overview
Opacity compensation methods adjust sample opacity contributions to correct inaccuracies from splatting approximations or premature transparency accumulation in volume rendering [S1, unofficial][S3]. They solve the problem of incorrect surface appearance or occluded internal features by modulating opacity based on value proximity, depth, or statistical uncertainty [S2, unofficial][S3][S4, unofficial]. Unlike fixed transfer functions, these methods dynamically scale opacity to preserve structural detail [S2, unofficial][S3].

## How it works
### Inputs and Outputs
*   **Inputs:** Sample values ($v$), sample depths ($d$), target values, allowable deviations, statistical moments (mean $\mu$, covariance $\Sigma$), and rendering parameters (max opacity, modulation factors) [S2, unofficial][S3][S4, unofficial].
*   **Outputs:** Compensated opacity ($\alpha$), and optionally compensated mean color ($\mu_{cond}$) and covariance ($\Sigma_{cond}$) [S2, unofficial][S3][S4, unofficial].

### Data Structures
Standard sample buffers containing position, value, and depth are sufficient for VIPER and Depth Measure. Uncertainty-Based Slicing requires covariance matrices ($\Sigma$) and their Cholesky factors ($\hat{L}$) [S4, unofficial].

### Formulas and Parameters

#### 1. VIPER Opacity Formula
This formula calculates surface opacity based on the proximity of a sample's value to a target value, differing from Levy's thickness-based approach [S2, unofficial].

$$
\alpha = \alpha_{max} \times \left( 1.0 - \frac{|v - v_{target}|}{\delta_{allow}} \right)
$$

*   **$\alpha_{max}$**: Maximum surface opacity, range $[0.0, 1.0]$. $0.0$ is transparent/colorless; $1.0$ is completely opaque [S2, unofficial].
*   **$v$**: Current sample value [S2, unofficial].
*   **$v_{target}$**: Target value for surface rendering [S2, unofficial].
*   **$\delta_{allow}$**: Allowable deviation defining the "window" of values rendered. Samples near the center are more opaque than those near the edges [S2, unofficial].

**Logic:**
1.  Calculate the absolute difference $|v - v_{target}|$ [S2, unofficial].
2.  If $|v - v_{target}| > \delta_{allow}$, assign $\alpha = 0.0$ [S2, unofficial].
3.  Otherwise, compute $\alpha$ using the formula above [S2, unofficial].

**Comparison:** Levy's formula uses surface thickness and local gradient: $\alpha_{Levy} = 1 - \frac{|v - v_{target}|}{thickness \times local\_gradient}$ [S2, unofficial]. VIPER is computationally faster and produces brighter images [S2, unofficial].

#### 2. Depth Measure
This method compensates for quick transparency accumulation in standard volume compositing by using depth values to calculate importance, assuming important features are further down the viewing ray [S3].

$$
\beta = 1 - (d_i - d_{i-1}) = 1 - \Delta_{step}
$$

*   **$\beta$**: Modulation factor for accumulated transparency [S3].
*   **$d_i$**: Depth value of the incoming sample [S3].
*   **$d_{i-1}$**: Depth value of the previous sample [S3].
*   **$\Delta_{step}$**: Sample step (distance between samples) [S3].

**Logic:**
1.  Compute the depth difference between consecutive samples along the viewing ray [S3].
2.  Calculate $\beta$ as $1 - \Delta_{step}$ [S3].
3.  Apply $\beta$ to modulate the transparency accumulation [S3].

**Pitfall:** Since $\Delta_{step} > 0$, $\beta < 1$. Consequently, accumulated transparency can never reach full opacity, resulting in a transparent look where all samples contribute [S3]. This reveals underlying structures occluded in direct volume rendering [S3].

#### 3. Uncertainty-Based Slicing (UBS)
UBS evaluates modulation factors and computes covariance-derived slicing using tanh-capped values for opacity and diagonal coupling for mean/covariance [S4, unofficial].

**Parameters:**
*   **$\hat{L}_q$**: Cholesky factor of $\Sigma_{qq}$ such that $\hat{L}_q \hat{L}_q^\top = \Sigma_{qq}$ [S4, unofficial].
*   **$\beta_i$**: Modulation factor, evaluated as $4 \exp(\beta^{raw}_i)$ [S4, unofficial].
*   **$\Lambda_\beta$**: Coupling factor, evaluated as $\min(\beta/4, 1)$ [S4, unofficial].

**Formulas:**
1.  Compute intermediate variable $Z^{UBS}$ and depth term $d_i$:
    $$
    Z^{UBS} = \hat{L}_q^{-1} \delta
    $$
    $$
    d_i = \tanh((z_i^{UBS})^2)
    $$
2.  Compute compensated opacity $\alpha_{cond}$:
    $$
    \alpha_{cond} = \alpha \prod_{i=1}^C (1 - d_i)^{\beta_i}
    $$
3.  Compute compensated mean $\mu_{cond}$:
    $$
    \mu_{cond} = \mu_p + \Sigma_{pq} \Sigma_{qq}^{-1} \text{diag}(\Lambda_B) \delta
    $$
4.  Compute compensated covariance $\Sigma_{cond}$:
    $$
    \Sigma_{cond} = \Sigma_{pp} - \Sigma_{pq} \Sigma_{qq}^{-1} \text{diag}(\Lambda_\beta) \Sigma_{qp}
    $$

**Pitfall:** Tanh values are capped below one for finite opacity evaluation [S4, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def matmul(A, B):
    """Matrix multiplication for 2D lists."""
    rows_A, cols_A = len(A), len(A[0])
    rows_B, cols_B = len(B), len(B[0])
    C = [[0.0] * cols_B for _ in range(rows_A)]
    for i in range(rows_A):
        for j in range(cols_B):
            s = 0.0
            for k in range(cols_A):
                s += A[i][k] * B[k][j]
            C[i][j] = s
    return C

def solve_triangular(L, b):
    """Solves Lx = b for x, where L is lower triangular."""
    n = len(b)
    x = [0.0] * n
    for i in range(n):
        s = b[i]
        for j in range(i):
            s -= L[i][j] * x[j]
        x[i] = s / L[i][i]
    return x

def inv(M):
    """Computes inverse of a square matrix M using Gauss-Jordan elimination."""
    n = len(M)
    aug = [M[i] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for i in range(n):
        pivot = aug[i][i]
        for j in range(2 * n):
            aug[i][j] /= pivot
        for k in range(n):
            if k != i:
                factor = aug[k][i]
                for j in range(2 * n):
                    aug[k][j] -= factor * aug[i][j]
    return [row[n:] for row in aug]

def diag(v):
    """Creates a diagonal matrix from a vector v."""
    n = len(v)
    return [[v[i] if i == j else 0.0 for j in range(n)] for i in range(n)]

def compute_viper_opacity(value, target, allowable_deviation, opacity_max):
    diff = abs(value - target)
    if diff > allowable_deviation:
        return 0.0
    return opacity_max * (1.0 - (diff / allowable_deviation))

def compute_depth_modulation(depth_current, depth_previous):
    sample_step = depth_current - depth_previous
    return 1.0 - sample_step

def compute_ubs_slicing(delta, L_q_hat, alpha, beta_raw, mu_p, Sigma_pp, Sigma_pq, Sigma_qq, Sigma_qp):
    # 1. Z_UBS = L_q_hat^-1 * delta
    Z_UBS = solve_triangular(L_q_hat, delta)
    # 2. d_i = tanh((z_i^UBS)^2)
    d_i = [math.tanh(z ** 2) for z in Z_UBS]
    # 3. Modulation factors (element-wise)
    beta_i = [4.0 * math.exp(b) for b in beta_raw]
    Lambda_beta = [min(b / 4.0, 1.0) for b in beta_i]
    Lambda_B = Lambda_beta
    # 4. alpha_cond = alpha * product((1 - d_i)^beta_i)
    alpha_cond = alpha
    for d, b in zip(d_i, beta_i):
        alpha_cond *= (1.0 - d) ** b
    # 5. mu_cond = mu_p + Sigma_pq * Sigma_qq^-1 * diag(Lambda_B) * delta
    Sigma_qq_inv = inv(Sigma_qq)
    diag_LB = diag(Lambda_B)
    temp = matmul(matmul(Sigma_pq, Sigma_qq_inv), diag_LB)
    temp = matmul(temp, [[d] for d in delta])
    mu_cond = [mu_p[i] + temp[i][0] for i in range(len(mu_p))]
    # 6. Sigma_cond = Sigma_pp - Sigma_pq * Sigma_qq^-1 * diag(Lambda_beta) * Sigma_qp
    coupling = matmul(matmul(Sigma_qq_inv, diag(Lambda_beta)), Sigma_qp)
    Sigma_cond = [[Sigma_pp[i][j] - matmul(Sigma_pq, coupling)[i][j] for j in range(len(Sigma_pp[0]))] for i in range(len(Sigma_pp))]
    return alpha_cond, mu_cond, Sigma_cond
```

## Subtopics

### VIPER Opacity Formula
A formula to calculate surface opacity based on proximity to a target value, differing from Levy's thickness-based approach [S2, unofficial]. It is computationally faster and produces brighter images than Levy's method [S2, unofficial]. Choose this when bright, value-proximity-based surface rendering is desired without the complexity of gradient/thickness calculations [S2, unofficial].

### Depth Measure
A method to compensate for quick transparency accumulation in standard volume compositing by using depth values to calculate importance, assuming important features are further down the viewing ray [S3]. It makes occluding structures transparent, revealing underlying structures and keeping local contrast from shading and detailed features [S3]. Choose this when deep internal features are occluded by superficial ones in standard compositing [S3].

### Uncertainty-Based Slicing (UBS)
UBS evaluates $\beta_i$ and $\Lambda_\beta$, then computes covariance-derived slicing using tanh-capped values for opacity and diagonal coupling for mean/covariance [S4, unofficial]. Variants like dBS retain the same opacity decay, bandwidth activation, and clipped coupling as UBS but replace the triangular solve and covariance-derived regression [S4, unofficial]. Choose this when statistical uncertainty modeling is required for splatting parameters [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** VIPER is noted as computationally faster than Levy's method [S2, unofficial]. Depth Measure complexity is Not given in the sources. UBS involves matrix operations (Cholesky solve, inversion) which are generally more expensive, scaling with the dimensionality of the covariance matrix [S4, unofficial].
*   **Memory Complexity:** VIPER and Depth Measure require minimal additional memory (scalar values) [S2, unofficial][S3]. UBS requires storage for covariance matrices and their factors [S4, unofficial].
*   **Strengths:** VIPER provides bright, clear surface rendering [S2, unofficial]. Depth Measure reveals occluded internal structures and preserves local contrast [S3]. UBS provides statistically grounded opacity and parameter compensation [S4, unofficial].
*   **Limitations:** VIPER hides samples outside the allowable deviation window [S2, unofficial]. Depth Measure prevents full opacity accumulation, resulting in a transparent look [S3]. UBS has capped tanh values for finite opacity [S4, unofficial].
*   **When to use:** Use VIPER for surface visualization [S2, unofficial]. Use Depth Measure for exploring internal structures in dense data [S3]. Use UBS for advanced splatting with uncertainty [S4, unofficial].

## Background
Opacity compensation terms were proposed to address approximations in volume splatting that compromise rendering accuracy [S1, unofficial]. The concept of compensating for transparency accumulation using depth measures was introduced to improve the visualization of internal features in volumetric data [S3]. Uncertainty-Based Slicing (UBS) is a formulation within conditional parameterization for N-dimensional splatting, where variants like dGS-O demonstrate adaptive coupling for dynamic scenes but may suffer quality drops in specific contexts [S4, unofficial].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S2] DTIC ADA202661: Volumetric Rendering Techniques for the Display of Three-Dimensional Aerodynamic Flow Field Data, https://archive.org/details/DTIC_ADA202661, fetched 2026-10-26 (unofficial)
[S3] Fast Volumetric Data Exploration with Importance-Based Accumulated Transparency Modulation, https://doi.org/10.2312/vg/vg10/061-068, fetched 2026-10-26
[S4] Direct Conditional Parameterization for N-Dimensional Splatting, https://arxiv.org/abs/2610.22778, fetched 2026-10-30 (unofficial)

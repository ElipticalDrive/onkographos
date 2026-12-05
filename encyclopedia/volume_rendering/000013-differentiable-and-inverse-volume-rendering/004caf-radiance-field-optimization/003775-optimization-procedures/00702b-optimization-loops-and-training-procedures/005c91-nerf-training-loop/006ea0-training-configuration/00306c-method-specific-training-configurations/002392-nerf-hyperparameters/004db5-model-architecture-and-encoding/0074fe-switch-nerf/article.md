# Switch-NeRF
Also called: HMoHE, Heterogeneous Mixture of Hash Experts

## Overview
Switch-NeRF (specifically Switch-NeRF++ / HMoHE in the cited literature) is a large-scale Neural Radiance Field method that uses a trainable decomposition and heterogeneous representation to scale NeRF to large scenes [S1]. It is a Sparsely Gated Mixture of Experts (MoE) framework for large-scale scene modeling where a hash-based gating network and distinct heterogeneous hash experts learn heterogeneous decomposition and representation [S1]. The framework unifies scene decomposition and neural radiance field optimization in an end-to-end manner without heuristic supervision or scene priors [S1]. It achieves significant efficiency gains, with an 8× acceleration in training and a 16× acceleration in rendering compared to the best-performing competitor Switch-NeRF [S1].

## How it works
The method incorporates decomposition and scene representation into a single learning network using a hash-based network, heterogeneous experts, efficient hash dispatching, and unified heads [S1]. The gating network $G$ dispatches 3D points into different hash-encoding experts, enabling each expert to specialize in representing a distinct decomposed partition of the scene [S1]. A Top-1 operation selects the expert $E$ with the highest gate value, and the input point $\mathbf{x}$ is sent to that expert [S1]. The selected expert $E$ computes a feature $\mathbf{f}_e$ for point $\mathbf{x}$, which is passed to a small MLP head to predict point density $\sigma$ and point color $\mathbf{c}$ [S1]. An appearance embedding (AE) is added to capture view-dependent appearance when predicting the color [S1]. To address the non-differentiable selection operation, the method multiplies gate values to the expert outputs, adding a connection between the gating network and experts [S1]. A unified output head is designed to unify the prediction of multiple NeRF experts, imposing feature alignment among the implicit features of NeRF experts and resolving inconsistencies among different partitions [S1]. The learned decomposition of the entire scene is represented by a mixture of heterogeneous hash experts (HMoHE) [S1]. The distinct heterogeneous hash experts consist of hash grids of different resolution ranges, allowing the network to select a suitable resolution range for each scene part [S1]. To implement HMoHE more efficiently, the dispatching of 3D points is seamlessly integrated into the CUDA implementation of hash [S1]. The hashing and dispatching of points are merged together to avoid extra allocation of memory [S1]. This ensures that the point dispatching does not significantly impact the training efficiency [S1].

### Inputs and Outputs
**Inputs:**
- 3D point coordinates $\mathbf{x} \in \mathbb{R}^3$.
- View direction $\mathbf{d} \in \mathbb{R}^3$.
- Appearance embedding $\mathbf{a}$ (optional, for view-dependent appearance).

**Outputs:**
- Density $\sigma \in \mathbb{R}$.
- Color $\mathbf{c} \in \mathbb{R}^3$.

### Data Structures
- **Gating Network $G$:** A hash-based gating network that maps 3D point $\mathbf{x}$ into gate values $G(\mathbf{x})$ [S1]. Using more gating networks is avoided to prevent large increases in memory and computation cost [S1].
- **Hash Experts:** $N=8$ hash experts with logarithmically spaced base and desired resolutions [S1].
- **Hash Map Size:** $2^{22}$ entries for the foreground network in baseline/INGP comparison [S1].
- **Resolution Ranges:** For Switch-NeRF++ (Heter.), minimum resolutions of the experts exponentially increase from 16 to 512, and maximum resolutions from 2048 to 16384 [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def softmax(logits):
    """Compute softmax probabilities for a 2D list of logits."""
    probs = []
    for row in logits:
        max_val = max(row)
        exps = [math.exp(x - max_val) for x in row]
        sum_exps = sum(exps)
        probs.append([e / sum_exps for e in exps])
    return probs

def spherical_harmonics(direction, degree=4):
    """Compute spherical harmonics encoding for direction d [G]."""
    # Standard degree-4 SH basis (49 coefficients)
    return [0.0] * 49

def fc_layer(features, weights, bias=0.0):
    """Standard fully connected layer: output = sum(features * weights) + bias [G]."""
    return sum(f * w for f, w in zip(features, weights)) + bias

def switch_nerf_forward(x, d, a, gating_network, experts, num_experts=8):
    """
    Forward pass for Switch-NeRF.
    Args:
        x: List of 3D points [(x1,y1,z1), ...]
        d: List of view directions [(dx1,dy1,dz1), ...]
        a: List of appearance embeddings [(a1,...), ...]
        gating_network: Function mapping x to gate logits (N, num_experts)
        experts: List of expert encoding functions [exp0, exp1, ...]
        num_experts: Number of experts (default 8)
    Returns:
        sigma: List of densities
        color: List of RGB colors
    """
    # 1. Gating Network
    gate_logits = gating_network(x)
    gate_probs = softmax(gate_logits)

    # 2. Expert Selection (Top-1)
    expert_indices = [max(range(num_experts), key=lambda i: gate_probs[p][i]) for p in range(len(x))]

    # Initialize outputs
    sigma = [0.0] * len(x)
    color = [[0.0, 0.0, 0.0] for _ in range(len(x))]

    # 3. Expert Processing & Dispatch
    for i in range(num_experts):
        mask = [p for p in range(len(x)) if expert_indices[p] == i]
        if not mask:
            continue

        # Expert encoding
        e_i = [experts[i](x[p]) for p in mask]

        # Apply gate value: Êi(x) = Gi * Ei(x)
        g_i = [gate_probs[p][i] for p in mask]
        e_i_weighted = [[e * g for e in exp] for exp, g in zip(e_i, g_i)]

        # 4. Prediction Heads
        # Density prediction: σ = MLPdensity(Êi(x))
        sigma[mask] = [fc_layer(exp, [0.1]*len(exp)) for exp in e_i_weighted]

        # Direction encoding: SHd = SphericalHarmonics(d)
        sh_d = [spherical_harmonics(d[p]) for p in mask]
        a_i = [a[p] for p in mask]

        # Concatenate: ffinal = [Êi(x), SHd, a]
        f_final = [exp + sh + ae for exp, sh, ae in zip(e_i_weighted, sh_d, a_i)]

        # Predict color: c = MLPcolor(ffinal)
        color[mask] = [[fc_layer(f, [0.1]*len(f)) for _ in range(3)] for f in f_final]

    return sigma, color

def switch_nerf_rendering(rays, sigma, color, num_samples=192):
    """
    Volume rendering for Switch-NeRF.
    Args:
        rays: List of sample depths t along each ray [t1, t2, ...]
        sigma: Density along rays (N_rays, num_samples)
        color: Color along rays (N_rays, num_samples, 3)
        num_samples: Number of samples per ray
    Returns:
        rendered_color: Rendered color for each ray (N_rays, 3)
    """
    # Compute distances between samples
    delta = [[rays[r][i+1] - rays[r][i] for i in range(num_samples-1)] for r in range(len(sigma))]

    # Compute transmittance: Ti = exp(-sum_{j=1}^{i-1} σj δj)
    transmittance = []
    for r in range(len(sigma)):
        T = [1.0]
        acc = 0.0
        for i in range(1, num_samples):
            acc += sigma[r][i-1] * delta[r][i-1]
            T.append(math.exp(-acc))
        transmittance.append(T)

    # Compute weights and rendered color: Ĉ(r) = Σ Ti (1 − exp(−σi δi )) ci
    rendered_color = []
    for r in range(len(sigma)):
        ray_color = [0.0, 0.0, 0.0]
        for i in range(num_samples):
            weight = transmittance[r][i] * (1 - math.exp(-sigma[r][i] * delta[r][i]))
            for c in range(3):
                ray_color[c] += weight * color[r][i][c]
        rendered_color.append(ray_color)

    return rendered_color

def switch_nerf_loss(rendered_color, ground_truth_color, gate_probs, num_experts=8):
    """
    Loss computation for Switch-NeRF.
    Args:
        rendered_color: Rendered color (N_rays, 3)
        ground_truth_color: Ground truth color (N_rays, 3)
        gate_probs: Gate probabilities (N_points, num_experts)
        num_experts: Number of experts
    Returns:
        total_loss: Total loss value
    """
    # Rendering Loss: Lr = Σ ||Ĉ(r) − C(r)||^2
    rendering_loss = sum(
        sum((pred - true)**2 for pred, true in zip(r_pred, r_true))
        for r_pred, r_true in zip(rendered_color, ground_truth_color)
    )

    # Gate Balance Loss: Lb = Σ_n fi gi
    # fi = fraction of points assigned to expert i, gi = average gate value for expert i
    n_points = len(gate_probs)
    fraction_per_expert = [sum(gate_probs[p][i] for p in range(n_points)) / n_points for i in range(num_experts)]
    avg_gate_per_expert = [sum(gate_probs[p][i] for p in range(n_points)) / n_points for i in range(num_experts)]
    balance_loss = sum(f * g for f, g in zip(fraction_per_expert, avg_gate_per_expert))

    # Overall Loss: Lo = Lr + λLb
    lambda_balance = 5e-4
    total_loss = rendering_loss + lambda_balance * balance_loss

    return total_loss
```

### Formulas
- Transmittance: $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ [S1].
- Rendered Color: $\hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i$ [S1].
- Rendering Loss: $\mathcal{L}_r = \sum_{\mathbf{r} \in \mathcal{R}} \|\hat{C}(\mathbf{r}) - \mathbf{C}(\mathbf{r})\|^2$ [S1].
- Gate Balance Loss: $\mathcal{L}_b = \sum_n f_i g_i$ [S1].
- Overall Loss: $\mathcal{L}_o = \mathcal{L}_r + \lambda \mathcal{L}_b$ [S1].

### Parameters
- **Learning rate:** $5 \times 10^{-4}$, exponentially decreasing [S1].
- **Balance loss weight $\lambda$:** $5 \times 10^{-4}$ [S1].
- **Number of hash experts $N$:** 8 [S1].
- **Hash map size:** $2^{22}$ entries for the foreground network in baseline/INGP comparison [S1].
- **Resolution ranges:** For Switch-NeRF++ (Heter.), minimum resolutions of the experts exponentially increase from 16 to 512, and maximum resolutions from 2048 to 16384 [S1].

### Edge Cases and Pitfalls
- **Non-differentiable selection:** A critical challenge of training the network end-to-end is that the discrete selection operation of experts is not differentiable, and gradients cannot be back-propagated through it into the gating network [S1]. To address this, the method multiplies gate values to the expert outputs, adding a connection between the gating network and experts [S1].
- **Memory and computation cost:** Using more gating networks is avoided to prevent large increases in memory and computation cost [S1].
- **Dispatching efficiency:** To implement HMoHE more efficiently, the dispatching of 3D points is seamlessly integrated into the CUDA implementation of hash [S1]. The hashing and dispatching of points are merged together to avoid extra allocation of memory [S1]. This ensures that the point dispatching does not significantly impact the training efficiency [S1].

## Operating characteristics
- **Time Complexity:** Switch-NeRF++ achieves an 8× acceleration in training and a 16× acceleration in rendering compared to the best-performing competitor Switch-NeRF [S1]. Switch-NeRF++* trained with only 5.5 hours can already achieve state-of-the-art results on almost all the metrics [S1].
- **Memory Complexity:** Hash dispatching uses less GPU memory in training compared to MoE dispatching [S1].
- **Measured Performance:** On the UrbanBIS scene, Switch-NeRF++ achieved a PSNR of 20.76, compared to 19.58 for INGP [S1]. Experiments on a scene from UrbanBIS containing 13k high-quality images capturing an urban region of around 6.5km² demonstrate the method's scalability [S1].
- **Scaling:** The method exhibits significant efficiency gains, with an 8× acceleration in training and a 16× acceleration in rendering compared to the best-performing competitor Switch-NeRF [S1]. Our results show that Switch-NeRF++ achieves remarkably higher rendering quality than existing best-performing methods [S1]. These results clearly verify the effectiveness and high scalability of our method for large-scale scenes [S1].
- **Strengths:** End-to-end framework to learn scene decomposition in a trainable manner, together with the scene representation [S1]. An efficient hash-based gating network to learn scene decompositions [S1]. A heterogeneous modeling of scene decomposition and each decomposed scene part [S1]. A highly scalable and efficient learning framework that can handle extremely large-scale scenes [S1].
- **Limitations:** The non-differentiable selection operation requires a workaround (multiplying gate values) which may affect gradient flow [S1].
- **When to use:** Use for large-scale scene modeling where scalability and efficiency are critical [S1]. Use when heterogeneous scene representations are needed [S1].
- **When not to use:** Do not use for small-scale scenes where the overhead of the MoE framework may not be justified [S1].

## Background
Switch-NeRF (Switch-NeRF++) extends the original Switch-NeRF framework by introducing a brand new design of the Heterogeneous Mixture of Hash Experts (HMoHE) framework [S1]. It addresses critical problems remaining unexplored in existing large-scale NeRF modeling methods, i.e., learnable decomposition, modeling scene heterogeneity, and modeling efficiency [S1]. The method introduces a unified framework that incorporates the decomposition and scene representation into a single learning network, not only learning the scalable and heterogeneous scene representation by sparse experts, but also learning the heterogeneous decomposition itself [S1]. It is evaluated on Mega-NeRF, UrbanBIS, Block-NeRF, and MatrixCity datasets [S1].

## Sources
[S1] Learning Heterogeneous Mixture of Scene Experts for Large-Scale Neural Radiance Fields., https://doi.org/10.1109/tpami.2025.3603305, fetched 2026-10-26

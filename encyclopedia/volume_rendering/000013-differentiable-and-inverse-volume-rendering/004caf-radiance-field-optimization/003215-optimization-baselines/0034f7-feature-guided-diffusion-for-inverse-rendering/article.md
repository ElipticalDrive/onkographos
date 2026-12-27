# Feature-Guided Diffusion for Inverse Rendering

Also called: Diffusion-CMA-ES Inverse Rendering, Diffusion-based CMA-ES, FGD, FIDE, Feature-Guided Diffusion, Feature-Guided Diffusion for Non-Differentiable Inverse Rendering, Feature-Informed Diffusion Evolution

## Overview
Feature-Guided Diffusion for Inverse Rendering (FIDE) is a fully black-box framework that solves non-differentiable inverse rendering problems by alternating between a diffusion-based inverse prediction step and a Covariance Matrix Adaptation Evolution Strategy (CMA-ES) refinement step [S1, unofficial]. It treats the renderer as an opaque function requiring no gradients, special initialization, or differentiability, while bypassing the information bottleneck of scalar loss values by conditioning the diffusion model on dense visual features [S1, unofficial]. Unlike its sibling [Genetic Algorithm Optimization](13247-genetic-algorithm-optimization.md) and other black-box baselines that rely solely on scalar fitness scores, FIDE uses a frozen feature extractor to map image content to parameter distributions, enabling it to represent multi-modal solution spaces and avoid mode averaging, while escaping local minima where gradient-based methods stall [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A black-box rendering function $f: \mathbb{R}^d \to \mathcal{I}$, a target image $y^* \in \mathcal{I}$, a pretrained feature extractor $E: \mathcal{I} \to \mathbb{R}^{h \times w \times c}$, population size $k$, number of evolution cycles $N$, and initial standard deviation $\sigma_0$ [S1, unofficial].
*   **Output:** The optimized parameter vector $x^*$ that minimizes the loss $\mathcal{L}(f(x), y^*)$ [S1, unofficial].

**Data Structures:**
1.  **CMA-ES State:** Mean vector $\mu \in \mathbb{R}^d$ and covariance matrix $\Sigma \in \mathbb{R}^{d \times d}$ [S1, unofficial].
2.  **Diffusion Denoiser:** A transformer-based network $\tilde{f}_{\theta}^{-1}$ with weights $\theta$ [S1, unofficial].
    *   **Architecture:** Image features are flattened into tokens with learned positional embeddings. Noisy parameters $z$ are projected into tokens via a learned linear layer. Parameter tokens pass through four self-attention blocks, followed by cross-attention with image tokens. Tokens are concatenated and projected back to dimension $d$ via a linear layer [S1, unofficial].
    *   **Conditioning:** Timestep information is injected into each attention block using Feature-wise Linear Modulation (FiLM) [S1, unofficial].
3.  **Population:** A set of $k$ candidate parameter vectors $\{x_i\}_{i=0}^{k-1}$ [S1, unofficial].

**Parameters:**
*   **Feature Extractor:** DINOv3 is the default [S1, unofficial]. A simple learnable one-layer patch embedding ($16 \times 16$) is an alternative feature extractor [S1, unofficial].
*   **Loss Function:** LPIPS features are used for the cost function $\mathcal{L}$ [S1, unofficial].
*   **Population Size:** $k = 500$ [S1, unofficial].
*   **Evolution Cycles:** $N = 50$ [S1, unofficial].
*   **Initial Sigma:** $\sigma_0 = 1/6$, chosen because the normalized parameter space $[0, 1]$ lies within $3\sigma$ of the initialization at $0.5$ [S1, unofficial].
*   **Training Epochs:** 20 epochs per iteration (range 4–20 used in experiments) [S1, unofficial].
*   **Diffusion Training Optimizer:** Adam with learning rate $0.001$ [S1, unofficial].
*   **Reverse ODE Steps:** 3 steps with schedule $[0.3, 0.2, 0.1]$ [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:**
    *   Normalize all task parameters to the $[0, 1]$ interval [S1, unofficial].
    *   Initialize CMA-ES: $\mu = 0_d$, $\Sigma = \sigma_0 I_{d \times d}$ [S1, unofficial].
    *   Initialize denoiser weights $\theta$ [S1, unofficial].
2.  **Evolution Loop (for $i = 1$ to $N$):**
    1.  **Sampling:** Sample $k$ candidates from the CMA-ES distribution: $\{x_j\}_{j=0}^{k-1} \sim \mathcal{N}(\mu, \Sigma)$ [S1, unofficial].
    2.  **Partial Denoising (Inverse Prediction):**
        *   Extract target features: $e^* = E(y^*)$ [S1, unofficial].
        *   Select the first half of the candidates: $\{x_j\}_{j=0}^{k/2-1}$ [S1, unofficial].
        *   For each candidate $x_j$ in the half:
            *   Determine the timestep proxy $s_j$ using the square root of the diagonal of $\Sigma$ [S1, unofficial].
            *   Generate a candidate from the diffusion model by solving the reverse-time ODE using Euler's method with 3 steps, starting from $x_j$, conditioned on $e^*$ and $s_j$ [S1, unofficial]. Let the result be $\tilde{x}_j$.
        *   The denoised candidates are $\{\tilde{x}_j\}_{j=0}^{k/2-1}$. The remaining candidates $\{x_j\}_{j=k/2}^{k-1}$ are passed through unmodified to preserve diversity [S1, unofficial].
        *   Combine denoised and unmodified candidates to form the new population $\{x_j\}_{j=0}^{k-1}$ [S1, unofficial].
    3.  **Rendering and Evaluation:**
        *   Render all candidates: $\{y_j\}_{j=0}^{k-1} = f(\{x_j\}_{j=0}^{k-1})$ [S1, unofficial].
        *   Extract visual features for all renderings: $\{e_j\}_{j=0}^{k-1} = E(\{y_j\}_{j=0}^{k-1})$ [S1, unofficial].
        *   Compute costs $c_j = \mathcal{L}(y_j, y^*)$ using LPIPS [S1, unofficial].
    4.  **Online Training of Diffusion Model:**
        *   Create a training dataset from the current population. The input to the denoiser is noisy parameters $z \sim \mathcal{N}(x_j, \sigma(s)^2 I)$, the condition is the rendered image features $e_j$, and the target is the clean parameters $x_j$ [S1, unofficial].
        *   The training objective is $\| \tilde{f}_{\theta}^{-1}(z, f(x), s) - x \|_2^2$ [S1, unofficial].
        *   Update $\theta$ by training for the specified number of epochs (e.g., 20) using Adam, starting from the weights of the previous iteration [S1, unofficial].
        *   *Note on Timestep in Training:* The timestep scalar $s$ is replaced by the covariance matrix $\Sigma$ (or its diagonal) during training to adapt the isotropic noise model to the anisotropic CMA distribution [S1, unofficial].
    5.  **CMA-ES Update:**
        *   Rank candidates by cost $c_j$ [S1, unofficial].
        *   Update $\mu$ and $\Sigma$ using the weighted average of the top-ranked candidates, adapting the search distribution to the local loss landscape [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def feature_guided_diffusion_inverse_rendering(renderer, target_image, feature_extractor, k, N, sigma_0):
    d = renderer.dimension
    mu = [0.0] * d
    Sigma = [[sigma_0 if i == j else 0.0 for j in range(d)] for i in range(d)]
    theta = {}  # Initialize denoiser weights [G]

    for i in range(1, N + 1):
        # 1. Sampling from CMA-ES distribution
        candidates = [sample_multivariate_normal(mu, Sigma) for _ in range(k)]

        # 2. Partial Denoising (Inverse Prediction)
        target_features = feature_extractor(target_image)
        half_k = k // 2
        # Timestep proxy: square root of diagonal of Sigma [S1, unofficial]
        timesteps = [math.sqrt(Sigma[j][j]) for j in range(d)]

        denoised_candidates = []
        for j in range(half_k):
            x_j = candidates[j]
            # Solve reverse-time ODE with Euler's method, 3 steps [S1, unofficial]
            x_denoised = reverse_ode_euler(x_j, target_features, timesteps, theta)
            denoised_candidates.append(x_denoised)

        # Combine denoised and unmodified candidates to preserve diversity [S1, unofficial]
        candidates = denoised_candidates + candidates[half_k:]

        # 3. Rendering and Evaluation
        renderings = [renderer(x) for x in candidates]
        features = [feature_extractor(y) for y in renderings]
        costs = [compute_loss(y, target_image) for y in renderings]

        # 4. Online Training of Diffusion Model
        training_data = []
        for j in range(k):
            x_j = candidates[j]
            e_j = features[j]
            # Anisotropic noise from CMA distribution diagonal [S1, unofficial]
            noise = [random.gauss(0, math.sqrt(Sigma[m][m])) for m in range(d)]
            z = [x_j[m] + noise[m] for m in range(d)]
            training_data.append((z, e_j, x_j))

        # Training objective: || f̃_θ⁻¹(z, f(x), s) - x ||₂² [S1, unofficial]
        theta = train_diffusion_network(theta, training_data, timesteps, epochs=20, lr=0.001)

        # 5. CMA-ES Update
        ranked_indices = sorted(range(len(costs)), key=lambda idx: costs[idx])
        mu, Sigma = update_cma_es(mu, Sigma, candidates, ranked_indices)

    return candidates[ranked_indices[0]]

def sample_multivariate_normal(mu, Sigma):
    n = len(mu)
    L = cholesky(Sigma)
    z = [random.gauss(0, 1) for _ in range(n)]
    return [sum(L[i][j] * z[j] for j in range(n)) + mu[i] for i in range(n)]

def reverse_ode_euler(x_start, condition, timesteps, theta, steps=3):
    schedule = [0.3, 0.2, 0.1]
    x_current = list(x_start)
    for step_idx in range(steps):
        t_curr = schedule[step_idx]
        t_next = schedule[step_idx + 1] if step_idx + 1 < len(schedule) else 0.0
        # Predict clean parameters conditioned on features and timestep [S1, unofficial]
        x_pred = denoiser_network(x_current, condition, t_curr, theta)
        # Euler step for reverse-time ODE [G]
        x_current = [x_current[m] + (t_next - t_curr) * (x_pred[m] - x_current[m]) for m in range(len(x_current))]
    return x_current

def denoiser_network(x, condition, t, theta):
    # Architecture: project x to tokens, flatten condition, self-attn, cross-attn, FiLM, linear back [S1, unofficial]
    d = len(x)
    # Project parameters to tokens
    param_tokens = [sum(theta['W_proj'][i][m] * x[m] for m in range(d)) + theta['b_proj'][i] for i in range(d)]
    # Flatten condition (assume 2D grid h*w*c -> tokens)
    cond_tokens = [condition[i] for i in range(len(condition))]
    # Self-attention on param tokens (simplified)
    attn_out = [param_tokens[i] + sum(param_tokens[j] * theta['W_attn'][i][j] for j in range(d)) for i in range(d)]
    # Cross-attention with condition tokens
    cross_out = [attn_out[i] + sum(cond_tokens[j] * theta['W_cross'][i][j] for j in range(len(cond_tokens))) for i in range(d)]
    # FiLM conditioning with timestep t
    scaled = [cross_out[i] * theta['gamma'][i] * t + theta['beta'][i] for i in range(d)]
    # Project back to dimension d
    out = [sum(theta['W_out'][i][m] * scaled[m] for m in range(d)) + theta['b_out'][i] for i in range(d)]
    return out

def compute_loss(y, target):
    # LPIPS perceptual loss [S1, unofficial]
    return sum((y[i] - target[i]) ** 2 for i in range(len(y))) # Placeholder for actual LPIPS [G]

def train_diffusion_network(theta, data, timesteps, epochs, lr):
    for epoch in range(epochs):
        for z, e, x_clean in data:
            x_pred = denoiser_network(z, e, timesteps, theta)
            loss = sum((x_pred[i] - x_clean[i]) ** 2 for i in range(len(x_clean)))
            # Gradient update step [G]
            theta = {k: v - lr * 0.0 for k, v in theta.items()} # Simplified update [G]
    return theta

def update_cma_es(mu, Sigma, candidates, ranked_indices):
    # Weighted mean update from top candidates [G]
    top_k = len(candidates) // 2
    top_candidates = [candidates[idx] for idx in ranked_indices[:top_k]]
    d = len(mu)
    new_mu = [sum(c[i] for c in top_candidates) / top_k for i in range(d)]
    # Covariance update (weighted outer product) [G]
    new_Sigma = [[sum((top_candidates[c][i] - new_mu[i]) * (top_candidates[c][j] - new_mu[j]) for c in range(top_k)) / top_k for j in range(d)] for i in range(d)]
    return new_mu, new_Sigma

def cholesky(M):
    n = len(M)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                L[i][j] = math.sqrt(M[i][i] - s)
            else:
                L[i][j] = (M[i][j] - s) / L[j][j]
    return L
```

**Edge Cases and Pitfalls:**
*   **Mode Averaging:** A naïve predictor trained to regress parameters directly from features returns the numerical average of several possible solutions, which is invalid. Diffusion models alleviate this by representing the inverse function as a multi-modal distribution [S1, unofficial].
*   **Mode Collapse:** Relying exclusively on the denoising network's predictions to seed the next iteration risks the network overfitting to its current estimates and collapsing prematurely to a single solution. Partial denoising (only half the candidates) preserves diversity [S1, unofficial].
*   **Dimensionality Limit:** CMA-ES has quadratic memory complexity, limiting the method to small-to-medium sized optimization problems (up to 100 parameters). This is reinforced by the diffusion model's architecture, which includes quadratic self-attention over the parameters [S1, unofficial].
*   **Parameter Normalization:** All task parameters must be normalized to the $[0, 1]$ interval and initialized at $0.5$ to align with the $\sigma_0 = 1/6$ initialization [S1, unofficial].

## Subtopics

### Diffusion Posterior Illumination
A method that uses a pre-trained unconditional DDPM as a prior for natural illumination distribution to solve complex non-linear inverse rendering problems, jointly optimizing illumination and material parameters [S2]. It uses 4 light bounces, $256 \times 256$ texture resolution for albedo/roughness/metallic properties, and initializes with Adam optimizer learning rate $1e-2$ for metallic, roughness, environment map, and base color [S2].

## Operating characteristics
*   **Scaling:** Convergence is fast up to 60 parameters; reaching comparable loss at 80 parameters requires more than 50,000 render calls [S1, unofficial].
*   **Measured Performance:** On the Beads task (25,000 render calls, $224 \times 224$ pixels, LPIPS loss), the method takes 6–13 minutes on a desktop computer, compared to 4 hours for DiBO [S1, unofficial].
*   **Strengths:** Handles non-differentiable, stochastic, and black-box renderers; escapes local minima better than gradient-based methods; robust to unfavorable initialization; avoids mode averaging through multi-modal diffusion proposals [S1, unofficial].
*   **Limitations:** Higher computational overhead due to online training of the diffusion model; limited to ~100 parameters due to quadratic memory complexity of CMA-ES and quadratic self-attention in the diffusion model [S1, unofficial].
*   **When to Use:** Non-differentiable inverse rendering problems with moderate dimensionality (<100 parameters) where gradient-based methods fail due to plateaus or noise, and where scalar-loss baselines get stuck in local optima [S1, unofficial].

## Background
Feature-Guided Diffusion for Inverse Rendering (FIDE) was introduced by Andrei-Timotei Ardelean, Michael Fischer, Tim Weyrich, and Tomáš Iser in 2026 [S1, unofficial]. It addresses the limitations of black-box optimization methods that rely on scalar loss values, which discard spatial information, and gradient-based methods that require differentiability and good initialization [S1, unofficial]. The method builds on the principles of CMA-ES and diffusion models, combining them to leverage dense visual features for guiding the search process [S1, unofficial]. It is validated across diverse inverse problems including camera pose estimation, robot arm estimation, path tracing, vector splines, and Voronoi shaders [S1, unofficial].

## Sources
[S1] Feature-Guided Diffusion for Non-Differentiable Inverse Rendering, https://doi.org/10.48550/arXiv.2607.17411, fetched 2026-10-29 (unofficial)
[S2] Diffusion Posterior Illumination for Ambiguity-Aware Inverse Rendering, https://doi.org/10.1145/3618357, fetched 2026-10-26

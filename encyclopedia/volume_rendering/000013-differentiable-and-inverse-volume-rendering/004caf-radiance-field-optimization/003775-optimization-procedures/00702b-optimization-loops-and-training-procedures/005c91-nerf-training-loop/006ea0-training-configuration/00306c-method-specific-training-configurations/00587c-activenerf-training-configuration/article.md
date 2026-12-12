# ActiveNeRF Training Configuration

Also called: Active Learning with Uncertainty Estimation, ActiveNeRF, ActiveNeRF optimization settings, NeRF training hyperparameters

## Overview
ActiveNeRF is a training configuration that integrates uncertainty estimation into a Neural Radiance Field (NeRF) to enable active learning, selecting new training viewpoints that maximize information gain under constrained input budgets [S1]. It differs from standard NeRF configurations by modeling radiance as Gaussian distributions to quantify aleatoric uncertainty, and from uncertainty-aware variants like NeRF-W or S-NeRF by using this uncertainty specifically to drive an acquisition function for viewpoint selection rather than just modeling transient objects or requiring multiple inferences [S1].

## How it works
**Inputs:** Initial set of posed images $D_1$; candidate camera poses for new views; hyperparameters $\lambda$ (regularization strength), $r$ (resolution reduction factor), $k$ (number of top candidates) [S1].
**Outputs:** Updated NeRF model parameters; selected new training images $D_2$ [S1].

**Data Structures:**
*   **Coarse Model:** Standard NeRF MLP. Outputs density $\sigma$ and feature vector $f$ [S1].
*   **Fine Model:** Extended NeRF MLP. Outputs density $\sigma$, feature vector $f$, and raw variance $\beta^2$ [S1].
*   **Color MLP:** Separate MLP taking $f$ and direction encoding $\gamma_d(d)$ to output mean color $\bar{c}$ [S1].
*   **Positional Encoding:** Standard hierarchical sine/cosine encoding $\gamma_x$ for coordinates and $\gamma_d$ for directions [S1].

**Numbered Steps:**

1.  **Initialize Models:** Train coarse and fine models on initial dataset $D_1$ [S1]. The coarse model uses standard NeRF architecture [S1]. The fine model extends the standard architecture with an additional output branch for raw variance $\beta^2$ [S1].
2.  **Uncertainty Rendering:** For a ray $r$ with $N_s$ sampled points $t_j$, compute the mean color $\bar{C}(r)$ and variance $\bar{\beta}^2(r)$ using volume rendering equations:
    $$ \bar{C}(r) = \sum_{j=1}^{N_s} \alpha_j \bar{c}(r(t_j)) $$
    $$ \bar{\beta}^2(r) = \sum_{j=1}^{N_s} \alpha_j^2 \bar{\beta}^2(r(t_j)) $$
    where $\alpha_j$ are the standard NeRF transmittance weights [S1].
3.  **Loss Computation:** Minimize the negative log-likelihood of the rendered colors combined with a density regularization term to prevent collapse to trivial solutions (large non-zero density) [S1]:
    $$ \mathcal{L}^{uct} = \frac{1}{N} \sum_{i=1}^N \left( \frac{\|C(r_i) - \bar{C}(r_i)\|_2^2}{2\bar{\beta}^2(r_i)} + \frac{\log \bar{\beta}^2(r_i)}{2} + \frac{\lambda}{N_s} \sum_{j=1}^{N_s} \sigma_i(r_i(t_j)) \right) $$
    The total loss for training is $\mathcal{L}^{uct}$ for the fine model plus the squared reconstruction error for the coarse model [S1].
4.  **Candidate Generation:** Sample candidate camera poses from a spherical space surrounding the scene [S1].
5.  **Acquisition Function Evaluation:** For each candidate view, estimate the information gain [S1].
    *   Evaluate new inputs with lower resolution by sampling $H/r \times W/r$ rays instead of full $H \times W$ rays, approximating the influence of the whole image with $1/r^2$ time consumption [S1].
    *   For each ray $r_i$ in the candidate view and each sample $t_j$, calculate the posterior variance $\text{Var}^{(\text{post})}$ given the new observation [S1]. The prior variance is the current model's $\bar{\beta}^2(r_i(t_j))$ [S1].
    *   The posterior variance for a single new ray $r_2$ observing location $x=r_2(t_k)$ is:
        $$ \text{Var}^{(\text{post})}(x) = \left( \frac{1}{\bar{\beta}^2(x)} + \frac{\alpha_k^2}{\bar{\beta}^2(r_2)} \right)^{-1} = \frac{\bar{\beta}^2(x)\bar{\beta}^2(r_2)}{\alpha_k^2\bar{\beta}^2(x) + \bar{\beta}^2(r_2)} $$
        where $\alpha_k$ is the weight of the sample at $t_k$ in the new ray, and $\bar{\beta}^2(r_2)$ is the total variance of the new ray [S1].
    *   The acquisition function $\mathcal{A}(D_2)$ for a candidate set $D_2$ is the sum of variance reductions:
        $$ \mathcal{A}(D_2) = \sum_{r_i \in D_2} \sum_{j=1}^{N_s} \left( \text{Var}^{(\text{pri})}(r_i(t_j)) - \text{Var}^{(\text{post})}(r_i(t_j)) \right) $$
        [S1].
    *   For multiple new images, the posterior variance updates cumulatively:
        $$ \text{Var}^{(\text{post})}(x) = \left( \frac{1}{\bar{\beta}^2(x)} + \sum_{i} \frac{\alpha_{k_i}^2}{\bar{\beta}^2(r_i(t_{k_i}))} \right)^{-1} $$
        [S1].
6.  **Selection:** Select the top-$k$ candidates with the highest $\mathcal{A}(D_2)$ scores [S1].
7.  **Incorporation:** Choose one of two methods to add the new data $D_2$ to the training set:
    *   **Bayesian Estimation (BE):** Compute the posterior mean of the radiance field for the new locations using the ground truth colors from $D_2$ and update the model weights directly without backpropagation through the new data's training loop [S1]. The posterior mean is:
        $$ \gamma \left( \frac{C(r_2) - b(t_k)}{\alpha_k} \right) + (1-\gamma)\bar{c}(r_2(t_k)) $$
        where $\gamma = \frac{\alpha_k^2 \bar{\beta}^2(x)}{\alpha_k^2 \bar{\beta}^2(x) + \bar{\beta}^2(r_2)}$ and $b(t_k)$ is the contribution of other samples [S1]. This avoids collateral training [S1].
    *   **Continuous Learning (CL):** Add $D_2$ to $D_1$ and fine-tune the model using gradient descent [S1]. Control the fraction of rays from new images to focus optimization on newly observed regions [S1].
8.  **Iteration:** Repeat steps 2-7 at specified intervals (e.g., every 40K iterations) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def softplus(x):
    return math.log(1 + math.exp(x))

def volume_render_uncertain(sigma, c_mean, beta2_raw, beta0_sq, near, far, Ns):
    """Standard differentiable volume rendering with uncertainty."""
    ts = [near + (far - near) * (i + 0.5) / Ns for i in range(Ns)]
    ds = [ts[i+1] - ts[i] if i < Ns-1 else (far - ts[-1]) for i in range(Ns)]
    
    alphas = []
    Ts = [1.0]
    for i in range(Ns):
        alpha = 1.0 - math.exp(-sigma[i] * ds[i])
        alphas.append(Ts[-1] * alpha)
        Ts.append(Ts[-1] * (1.0 - alpha))
        
    c_bar = sum(alphas[i] * c_mean[i] for i in range(Ns))
    beta2_ray = sum(alphas[i]**2 * (beta0_sq + softplus(beta2_raw[i])) for i in range(Ns))
    return c_bar, beta2_ray, alphas, Ts

def compute_posterior_variance(var_prior, alpha_k, var_ray):
    """Posterior variance for a single observation."""
    return 1.0 / (1.0 / var_prior + alpha_k**2 / var_ray)

def compute_acquisition(candidates, fine_model, color_model, beta0_sq, Ns, r_factor):
    """Calculate information gain for candidate views."""
    scores = []
    for view in candidates:
        rays = view.sample_rays(resolution_factor=r_factor)
        total_gain = 0.0
        for ray in rays:
            coords = ray.sample_points(Ns)
            sigma_f, f_f, beta2_raw = fine_model(coords)
            c_f = color_model(f_f, ray.directions)
            c_bar, beta2_ray, alphas, _ = volume_render_uncertain(sigma_f, c_f, beta2_raw, beta0_sq, ray.near, ray.far, Ns)
            
            for j in range(Ns):
                var_prior = beta0_sq + softplus(beta2_raw[j])
                var_post = compute_posterior_variance(var_prior, alphas[j], beta2_ray)
                total_gain += (var_prior - var_post)
        scores.append(total_gain)
    return scores

def adam_step(params, grads, m_params, v_params, lr, t, beta1=0.9, beta2=0.999, eps=1e-8):
    """Standard Adam optimizer step."""
    for i, (p, g) in enumerate(zip(params, grads)):
        m_params[i] = beta1 * m_params[i] + (1 - beta1) * g
        v_params[i] = beta2 * v_params[i] + (1 - beta2) * g**2
        m_hat = m_params[i] / (1 - beta1**t)
        v_hat = v_params[i] / (1 - beta2**t)
        params[i] -= lr * m_hat / (math.sqrt(v_hat) + eps)
    return params

def train_activenrf(initial_images, candidate_views, num_iterations, interval=40000, k=4):
    coarse_mlp = init_nerf_mlp()
    fine_mlp = init_activenrf_mlp()
    color_mlp = init_color_mlp()
    beta0_sq = 1e-3  # [G]
    lambda_reg = 0.1  # [G]
    lr_init = 5e-4
    lr_final = 5e-5
    batch_size = 1024
    Ns_coarse = 64
    Ns_fine = 128
    r_factor = 2  # [G]
    
    training_data = initial_images
    params = [*coarse_mlp.parameters(), *fine_mlp.parameters(), *color_mlp.parameters()]
    m_params = [0.0] * len(params)
    v_params = [0.0] * len(params)
    
    for iteration in range(1, num_iterations + 1):
        lr = lr_init * (lr_final / lr_init) ** (iteration / num_iterations)
        batch_rays = sample_rays(training_data, batch_size)
        
        # Coarse pass
        sigma_c, f_c = coarse_mlp(batch_rays.coords)
        c_c = color_mlp(f_c, batch_rays.directions)
        c_coarse, _, _, _ = volume_render_uncertain(sigma_c, c_c, [0.0]*Ns_coarse, beta0_sq, batch_rays.near, batch_rays.far, Ns_coarse)
        loss_coarse = sum((c - c_coarse)**2 for c in batch_rays.colors) / batch_size
        
        # Fine pass
        sigma_f, f_f, beta2_raw = fine_mlp(batch_rays.coords)
        c_f = color_mlp(f_f, batch_rays.directions)
        c_bar, beta2_ray, _, _ = volume_render_uncertain(sigma_f, c_f, beta2_raw, beta0_sq, batch_rays.near, batch_rays.far, Ns_fine)
        
        nll = sum(((c - cb)**2 / (2 * br) + math.log(br) / 2) for c, cb, br in zip(batch_rays.colors, c_bar, beta2_ray)) / batch_size
        reg = lambda_reg * sum(sigma_f) / (batch_size * Ns_fine)
        loss_fine = nll + reg
        
        total_loss = loss_coarse + loss_fine
        grads = compute_gradients(total_loss, params)  # [G]
        params = adam_step(params, grads, m_params, v_params, lr, iteration)
        
        # Active learning step
        if iteration % interval == 0:
            scores = compute_acquisition(candidate_views, fine_mlp, color_mlp, beta0_sq, Ns_fine, r_factor)
            top_k_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
            new_data = [candidate_views[i] for i in top_k_indices]
            training_data.extend(new_data)
            
    return coarse_mlp, fine_mlp, color_mlp
```

**Parameters:**
*   **Learning Rate:** Initial $5 \times 10^{-4}$, decaying exponentially to $5 \times 10^{-5}$ [S1].
*   **Batch Size:** 1024 rays [S1].
*   **Sampling Points:** 64 points per ray for coarse model, 128 points per ray for fine model [S1].
*   **Regularization ($\lambda$):** Controls the strength of the density sparsity regularization term [S1]. Value not explicitly given in sources [S1].
*   **Resolution Reduction ($r$):** Factor for evaluating candidate views (e.g., $r=2$ for $H/2 \times W/2$) [S1].
*   **Active Iteration Interval:** Every 40,000 iterations [S1].
*   **Initial Training Set:** 4 images (empirically adjusted) [S1].
*   **Hardware:** Single RTX 2080 Ti GPU [S1].

**Edge Cases and Pitfalls:**
*   **Trivial Solutions:** Minimizing only the negative log-likelihood drives weights $\alpha_i$ to be similar, causing large fractions of non-zero density and blurred surfaces. The regularization term $\lambda \sum \sigma$ is required to prevent this [S1].
*   **Uncertainty Calibration:** The variance output must be constrained to be positive using the softplus function plus a minimum variance $\beta_0^2$ [S1].
*   **Candidate Evaluation Cost:** Evaluating full-resolution candidate views is expensive. Using lower resolution ($H/r \times W/r$) approximates the influence with $1/r^2$ time consumption [S1].

## Subtopics

### Uncertainty-Guided Novel View Selection Policy
A view selection policy that uses U-NeRF's color/depth uncertainties and E-SCRNet's epistemic uncertainties to select samples with the most information gain, improving data efficiency for scene coordinate regression [S2]. It generates a novel view dataset using U-NeRF, prunes invalid views based on U-NeRF’s uncertainties (color and depth reliability), and selects views with high information gain ($S_{high}$) based on E-SCRNet’s epistemic uncertainties from the pruned set [S2]. Unlike random view synthesis which may contain large redundancy, this policy selects samples with the most information gain [S2].

## Operating characteristics
*   **Time Complexity:** Bayesian Estimation (BE) saves 75% of time consumption compared to Continuous Learning (CL) because it avoids collateral training [S1].
*   **Memory Complexity:** Requires storing two parallel networks (coarse and fine) plus the color MLP branch for variance, similar to standard NeRF but with additional outputs [S1].
*   **Performance:** In Setting I (20 total observations, synthetic scenes), ActiveNeRF-BE achieved 25.67 PSNR in 30 minutes, while ActiveNeRF-CL achieved 26.24 PSNR in 2.2 hours [S1]. In Setting II (10 total observations), ActiveNeRF-BE achieved 18.25 PSNR in 16 minutes, while ActiveNeRF-CL achieved 20.01 PSNR in 1.1 hours [S1].
*   **Strengths:** Improves model performance upper bounds under limited training budgets; robust to few observations; avoids collateral training with BE [S1].
*   **Limitations:** BE shows inferior performance to CL; requires careful tuning of $\lambda$ and initial training set size; candidate evaluation can be costly if not downsampled [S1].
*   **When to use:** Resource-constrained scenarios where capturing new data is expensive or slow, and the goal is to maximize information gain per new view [S1].
*   **When not to use:** Not given in the sources [S1].

## Background
ActiveNeRF was presented by X. Pan et al. [S1]. It builds on the NeRF framework and Bayesian neural network concepts for uncertainty estimation [S1]. It addresses the limitation of NeRF failing to generalize well from sparse observations by incorporating uncertainty estimation to guide active learning [S1]. It differs from NeRF-W, which models uncertainty for transient objects, and S-NeRF, which uses variational inference and requires multiple inferences [S1].

## Sources
[S1] ActiveNeRF: Learning Where to See with Uncertainty Estimation, https://link.springer.com/chapter/10.1007/978-3-031-19827-4_14, fetched 2026-10-28
[S2] Leveraging Neural Radiance Fields for Uncertainty-Aware Visual Localization, https://doi.org/10.1109/icra57147.2024.10610126, fetched 2026-10-26

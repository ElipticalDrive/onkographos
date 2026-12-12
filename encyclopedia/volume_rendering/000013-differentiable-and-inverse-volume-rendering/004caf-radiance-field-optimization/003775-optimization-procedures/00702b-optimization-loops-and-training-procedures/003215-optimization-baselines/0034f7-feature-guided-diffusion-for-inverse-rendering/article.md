# Feature-Guided Diffusion for Inverse Rendering

Also called: Diffusion-CMA-ES Inverse Rendering, Diffusion-based CMA-ES, FGD, Feature-Guided Diffusion, Feature-Guided Diffusion for Non-Differentiable Inverse Rendering, Feature-Informed Diffusion Evolution

## Overview
Feature-Guided Diffusion for Inverse Rendering (FIDE) is a fully black-box framework for solving non-differentiable inverse rendering problems by combining a diffusion-based inverse prediction model with Covariance Matrix Adaptation Evolution Strategy (CMA-ES) [S1, unofficial]. It treats the renderer as an opaque function, requiring no gradients or special initialization, and solves the inverse problem by extracting dense visual features from the target image to guide the proposal of candidate parameters, thereby avoiding the information bottleneck of scalar loss values [S1, unofficial]. Unlike gradient-based methods or scalar-conditioned baselines like DiBO, FIDE uses a multi-modal diffusion model to handle the ambiguity of non-injective rendering functions, preventing mode averaging and mode collapse while iteratively refining the search space [S1, unofficial].

## How it works
FIDE operates in an iterative loop where a diffusion model proposes candidates conditioned on image features, and CMA-ES refines the distribution of these candidates [S1, unofficial]. The method alternates between an inverse prediction step and an evolution step [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Black-box renderer $f: \mathbb{R}^d \rightarrow \mathcal{I}$, where $\mathcal{I}$ is the image space [S1, unofficial].
    *   Target image $y^* \in \mathcal{I}$ [S1, unofficial].
    *   Pretrained frozen feature extractor $E: \mathcal{I} \rightarrow \mathbb{R}^{h \times w \times c}$ (default: DINOv3) [S1, unofficial].
    *   Cost function $\mathcal{L}(y, y^*)$ (default: LPIPS) [S1, unofficial].
*   **Outputs:**
    *   Optimized parameter vector $x^* \in \mathbb{R}^d$ [S1, unofficial].

### Data Structures
1.  **CMA-ES State:** Mean $\mu \in \mathbb{R}^d$ and covariance matrix $\Sigma \in \mathbb{R}^{d \times d}$ [S1, unofficial].
2.  **Diffusion Denoiser:** Transformer-based network $\tilde{f}_{\theta}^{-1}$ with weights $\theta$ [S1, unofficial].
    *   Input: Noisy parameters $z \in \mathbb{R}^d$, image features $E(y) \in \mathbb{R}^{h \times w \times c}$, and timestep proxy $s \in \mathbb{R}^d$ (derived from $\Sigma$) [S1, unofficial].
    *   Output: Predicted clean parameters $\hat{x} \in \mathbb{R}^d$ [S1, unofficial].
3.  **Population:** Set of $k$ candidate parameters $\{x_i\}_{i=0}^{k-1}$ [S1, unofficial].

### Parameters
*   Population size $k = 500$ [S1, unofficial].
*   Number of evolution cycles $N = 50$ [S1, unofficial].
*   Initial standard deviation $\sigma_0 = 1/6$ [S1, unofficial].
*   Diffusion training epochs: 20 [S1, unofficial].
*   Adam learning rate for diffusion: $0.001$ [S1, unofficial].
*   Reverse ODE steps: 3, with schedule $[0.3, 0.2, 0.1]$ [S1, unofficial].

### Algorithm Steps
1.  **Initialization:** Initialize CMA-ES with $\mu = \mathbf{0}_d$ and $\Sigma = \sigma_0^2 I_{d \times d}$ [S1, unofficial]. (Note: The source Algorithm 1 specifies $\mu = 0_d$, while the text states parameters are normalized to $[0,1]$ and initialized at $0.5$; we follow the explicit algorithm line $\mu = 0_d$ [S1, unofficial]). Initialize denoiser weights $\theta$ [S1, unofficial].
2.  **Iteration Loop** ($i = 1$ to $N$):
    1.  **Sample:** Draw $k$ candidates from the CMA-ES distribution: $\{x_j\}_{j=0}^{k-1} \sim \mathcal{N}(\mu, \Sigma)$ [S1, unofficial].
    2.  **Inverse Prediction (Partial Denoising):** Compute the timestep proxy $s = \sqrt{\text{diag}(\Sigma)}$ [S1, unofficial]. Extract target features $E(y^*)$ [S1, unofficial]. Denoise the first half of the candidates $\{x_j\}_{j=0}^{\lfloor k/2 \rfloor - 1}$ using the reverse-time ODE solver (Euler method, 3 steps) with $\tilde{f}_{\theta}^{-1}$ conditioned on $E(y^*)$ and $s$ [S1, unofficial]. Pass the remaining half unmodified to preserve diversity [S1, unofficial]. Combine denoised and undenoised candidates [S1, unofficial].
    3.  **Evaluation:** Render all $k$ candidates: $\{y_j\}_{j=0}^{k-1} = f(\{x_j\})$ [S1, unofficial]. Extract features for all renderings: $\{e_j\}_{j=0}^{k-1} = E(\{y_j\})$ [S1, unofficial]. Compute loss for all candidates: $\mathcal{L}_j = \mathcal{L}(y_j, y^*)$ [S1, unofficial].
    4.  **Online Training:** Create a training dataset from the current population [S1, unofficial]. For each candidate $x_j$ and rendering $y_j$, generate noisy input $z \sim \mathcal{N}(x_j, \sigma(s)^2)$ using the anisotropic Gaussian derived from CMA-ES to replace the standard isotropic noise model [S1, unofficial]. Train $\tilde{f}_{\theta}^{-1}$ on this dataset using the objective $\|\tilde{f}_{\theta}^{-1}(z, E(y), s) - x\|_2^2$ for 20 epochs with Adam optimizer (lr=0.001) [S1, unofficial].
    5.  **CMA-ES Update:** Rank candidates by loss $\mathcal{L}_j$ and update $\mu$ and $\Sigma$ using a weighted average of the top-scoring candidates [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def feature_guided_diffusion_inverse_rendering(renderer, target_image, feature_extractor, loss_fn, 
                                               d, k=500, N=50, sigma0=1/6, epochs=20, lr=0.001):
    # 1. Initialize CMA-ES
    mu = np.zeros(d)  # Matches Algorithm 1 line: mu = 0_d [S1, unofficial]
    Sigma = (sigma0 ** 2) * np.eye(d)
    
    # 2. Initialize Diffusion Denoiser
    denoiser = initialize_denoiser(d)
    
    # 3. Evolution Loop
    for i in range(N):
        # Sample candidates
        candidates = np.random.multivariate_normal(mu, Sigma, size=k)
        
        # Partial Denoising: Denoise first half
        half_k = k // 2
        noisy_params = candidates[:half_k]
        
        # Prepare conditioning
        target_features = feature_extractor(target_image)
        # Timestep proxy: sqrt of diagonal of Sigma [S1, unofficial]
        timestep_proxy = np.sqrt(np.diag(Sigma))
        
        # Denoise using reverse-time ODE (Euler, 3 steps, schedule [0.3, 0.2, 0.1])
        denoised_params = reverse_diffusion_step(denoiser, noisy_params, target_features, timestep_proxy)
        
        # Combine: denoised first half, original second half [S1, unofficial]
        candidates[:half_k] = denoised_params
        
        # Evaluate
        renderings = np.array([renderer(x) for x in candidates])
        features = np.array([feature_extractor(y) for y in renderings])
        losses = np.array([loss_fn(y, target_image) for y in renderings])
        
        # Online Training of Diffusion Model
        train_dataset = []
        for j in range(k):
            x_clean = candidates[j]
            y_rendered = renderings[j]
            y_features = features[j]
            # Generate noisy version using current CMA covariance [S1, unofficial]
            noise = np.random.multivariate_normal(0, Sigma)
            x_noisy = x_clean + noise
            train_dataset.append((x_noisy, y_features, timestep_proxy, x_clean))
            
        train_denoiser(denoiser, train_dataset, epochs=epochs, lr=lr)
        
        # CMA-ES Update
        sorted_indices = np.argsort(losses)
        mu, Sigma = cma_es_update(candidates, losses, sorted_indices, mu, Sigma)
        
    return candidates[np.argmin(losses)]

def initialize_denoiser(d):
    """
    Transformer-based parameter refinement architecture [S1, unofficial].
    Image features are flattened into tokens with learned positional embeddings.
    Noisy parameters z are projected into tokens via a learned linear layer.
    Parameter tokens pass through four self-attention blocks followed by 
    cross-attention with image tokens. Finally, tokens are concatenated and 
    projected back to problem dimension d via a linear layer.
    FiLM conditioning injects timestep information into each attention block.
    """
    class DenoiserNet:
        def __init__(self, d):
            self.d = d
            # Simplified architecture representation for implementation clarity
            self.param_proj = lambda x: x  # Placeholder for linear projection to tokens
            self.pos_embed = lambda x: x   # Placeholder for learned positional embeddings
            self.self_attn = lambda x: x   # Placeholder for 4 self-attention blocks
            self.cross_attn = lambda x, img: x  # Placeholder for cross-attention with image tokens
            self.out_proj = lambda x: x    # Placeholder for linear projection back to d
            self.film = lambda x, t: x * (1 + t) + t  # Feature-wise Linear Modulation [S1, unofficial]
        def forward(self, z, img_features, timestep):
            # z: (batch, d), img_features: (batch, h, w, c), timestep: (d,)
            # Flatten image features to tokens
            img_tokens = img_features.reshape(img_features.shape[0], -1, img_features.shape[-1])
            img_tokens = self.pos_embed(img_tokens)
            # Project parameters to tokens
            param_tokens = self.param_proj(z)
            # Self-attention on parameters
            param_tokens = self.self_attn(param_tokens)
            # FiLM conditioning on timestep
            param_tokens = self.film(param_tokens, timestep)
            # Cross-attention with image tokens
            param_tokens = self.cross_attn(param_tokens, img_tokens)
            # Project back to d
            out = self.out_proj(param_tokens)
            return out
    return DenoiserNet(d)

def train_denoiser(denoiser, dataset, epochs=20, lr=0.001):
    """
    Online training loop using Adam optimizer [S1, unofficial].
    """
    optimizer = type('Adam', (), {'step': lambda: None, 'zero_grad': lambda: None})() # Simplified optimizer interface
    for epoch in range(epochs):
        for x_noisy, y_features, timestep, x_clean in dataset:
            pred = denoiser(x_noisy, y_features, timestep)
            loss = np.mean((pred - x_clean) ** 2)
            # Backpropagation and update would occur here [G]
            optimizer.step()

def reverse_diffusion_step(denoiser, noisy_params, target_features, timestep_proxy):
    """
    Solve reverse-time ODE with Euler's method [S1, unofficial].
    Schedule: [0.3, 0.2, 0.1]
    """
    schedule = [0.3, 0.2, 0.1]
    current_params = noisy_params.copy()
    for step_t in schedule:
        pred_clean = denoiser(current_params, target_features, timestep_proxy)
        # Euler step for reverse ODE (x-pred formulation)
        current_params = current_params + step_t * (pred_clean - current_params)
    return current_params

def cma_es_update(candidates, losses, sorted_indices, mu, Sigma):
    """
    Standard CMA-ES update: weighted average of top candidates [S1, unofficial].
    """
    k = len(candidates)
    top_k = candidates[sorted_indices[:k // 2]]
    # Compute weighted mean (simplified equal weighting for top half)
    mu_new = np.mean(top_k, axis=0)
    # Compute covariance update from top candidates
    diff = top_k - mu_new
    Sigma_new = np.dot(diff.T, diff) / (k // 2)
    return mu_new, Sigma_new
```

### Edge Cases and Pitfalls
*   **Mode Averaging:** Naïve inverse predictors regress the mean of multiple valid solutions, which is invalid. FIDE avoids this by using a diffusion model to sample from a multi-modal distribution [S1, unofficial].
*   **Mode Collapse:** Relying exclusively on denoising risks the network overfitting to current estimates. FIDE mitigates this by only denoising half the population and passing the rest through unmodified [S1, unofficial].
*   **Dimensionality Limit:** CMA-ES has quadratic memory complexity, and the diffusion model has quadratic self-attention over parameters. This limits the method to small-to-medium problems (up to ~100 parameters) [S1, unofficial].
*   **Initialization:** The method requires no special initialization, but parameters are normalized to $[0, 1]$ and initialized at $0.5$ in practice, while the algorithm pseudocode specifies $\mu = 0_d$ [S1, unofficial].

## Subtopics

### Diffusion Posterior Illumination
A variant that uses a pre-trained unconditional DDPM as a prior for natural illumination distribution to solve complex non-linear inverse rendering problems, jointly optimizing illumination and material parameters [S2]. It uses 4 light bounces, 256x256 material textures, and an Adam optimizer with learning rate $1e-2$ for metallic, roughness, environment map, and base color [S2].

## Operating characteristics
*   **Time Complexity:** The per-iteration runtime is roughly constant across dimensionality, but the number of render calls required to converge grows non-linearly with dimensionality [S1, unofficial].
*   **Memory Complexity:** Quadratic in $d$ due to CMA-ES covariance matrix and diffusion self-attention, limiting $d \lesssim 100$ [S1, unofficial].
*   **Performance:** On the Beads task (25,000 render calls, 224x224 pixels, LPIPS loss), FIDE takes 6-13 minutes on a desktop computer, compared to 4 hours for DiBO [S1, unofficial].
*   **Scaling:** Convergence is fast up to 60 parameters; at 80 parameters, it requires >50,000 render calls [S1, unofficial].
*   **Strengths:** Handles non-differentiable black-box renderers, escapes local minima better than gradient-based methods, and avoids mode collapse/averaging [S1, unofficial].
*   **Limitations:** Higher overhead than simple baselines; limited to ~100 parameters [S1, unofficial].

## Background
FIDE was introduced by Andrei-Timotei Ardelean, Michael Fischer, Tim Weyrich, and Tomáš Iser [S1, unofficial]. It addresses the limitations of black-box optimizers that rely on scalar loss values, which discard spatial image information, and gradient-based methods that fail on non-differentiable or noisy renderers [S1, unofficial]. The method combines principles from diffusion models (handling ambiguity) and CMA-ES (population-based search) [S1, unofficial].

## Sources
[S1] Feature-Guided Diffusion for Non-Differentiable Inverse Rendering, https://doi.org/10.48550/arXiv.2607.17411, fetched 2026-10-29 (unofficial)
[S2] Diffusion Posterior Illumination for Ambiguity-Aware Inverse Rendering, https://doi.org/10.1145/3618357, fetched 2026-10-26

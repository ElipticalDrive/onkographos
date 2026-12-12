# Proposal Network Sampling

Also called: Proposal Network Sampler, PDF Approaches

## Overview
Proposal Network Sampling is a hierarchical sampling strategy that uses a lightweight neural network (the proposal network) to estimate the probability density function (PDF) of significant contributions along a camera ray, enabling adaptive refinement of sample locations [S1][S2, unofficial]. Unlike spatial skipping methods that discard empty space entirely, proposal networks concentrate samples on high-contribution areas (surfaces) while spreading them in empty or occluded regions, providing more accurate transmittance estimation [S1]. It builds on [Hierarchical Sampling (Inverse CDF Sampling)](973-hierarchical-sampling-inverse-cdf-sampling.md) by replacing static bin weights with learned, ray-dependent PDFs.

## How it works
**Inputs and Outputs:**
- Input: Camera ray parameters (origin, direction, near/far planes), current scene representation (coarse MLP or radiance field), and optional low-resolution probe data (for high-res variants) [S1, S9].
- Output: A set of sample positions $t_i$ along the ray and their associated weights/densities, used to compute the final rendered color and depth [S1][S2, unofficial].

**Data Structures:**
- **Proposal Network:** An MLP (or lightweight CNN) that takes ray parameters (and optionally position) as input and outputs density values $\sigma(t_i)$ or direct PDF weights $p(t_i)$ [S1, S3, S9].
- **Annealing State:** Internal state tracking the current annealing factor $\alpha$ and steps since last update to control sampling frequency during training [S2, S4, unofficial].
- **Histogram/Weights:** Discrete probability distribution represented as a vector of weights summing to 1, used for inverse CDF sampling [S1, S5].

**Numbered Steps:**
1. **Initialization:** Initialize the first iteration sampler (e.g., `UniformLinDispPiecewiseSampler`) and set annealing factor $\alpha = 1.0$ [S2, unofficial]. If using multiple proposal networks, initialize them based on configuration flags (`use_same_proposal_network`) [S4, unofficial].
2. **Proposal Network Query:** For each ray, query the proposal network to obtain density estimates $\sigma(t_i)$ at uniform or pre-defined intervals $t_i$ along the ray [S1, S3].
3. **PDF Construction:** Convert density estimates to a PDF using the formula:
   $$p(t_i) = \sigma(t_i) \exp(-\sigma(t_i) dt)$$
   where $dt$ is the distance between adjacent sample points [S1].
4. **Transmittance Estimation:** Compute the cumulative transmittance estimator:
   $$T(t_i) = \exp\left(-\sum_{j=1}^{i-1} \sigma(t_j) dt\right)$$
   [S1].
5. **Annealing and Update Schedule:** During training, update the proposal network parameters via gradient descent on the volumetric rendering loss [S1]. The update frequency is controlled by an annealing schedule: interpolate between 0 and `proposal_update_every` over `proposal_warmup` steps, clamped to $[1, \text{proposal\_update\_every}]$ [S4, unofficial]. The annealing factor $\alpha$ is updated via `step_cb(step)` [S2, unofficial].
6. **Sampling:** Use the constructed PDF $p(t_i)$ to sample new sample locations $t_i$ along the ray using inverse CDF sampling (as defined in [Hierarchical Sampling (Inverse CDF Sampling)](973-hierarchical-sampling-inverse-cdf-sampling.md)) [S1][S2, unofficial].
7. **Refinement:** Query the fine radiance field (or shading network) at the sampled locations to compute final color and depth [S1, S3].
8. **Iteration:** Repeat steps 2-7 for `num_proposal_network_iterations` (default 2) times per ray [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def uniform_sampler(near, far, num_samples):
    """Generates uniform samples with linear dispersion jitter."""
    step = (far - near) / num_samples
    return [near + (i + random.random()) * step for i in range(num_samples)]

def inverse_cdf_sample(pdf, near, far, num_samples):
    """Samples from a discrete PDF using inverse CDF interpolation."""
    cdf = [0.0]
    for p in pdf:
        cdf.append(cdf[-1] + p)
    max_cdf = cdf[-1]
    cdf = [c / max_cdf for c in cdf]
    samples = []
    for _ in range(num_samples):
        u = random.random()
        idx = 0
        while idx < len(cdf) - 1 and cdf[idx + 1] < u:
            idx += 1
        t = near + (idx / (len(pdf) - 1)) * (far - near)
        samples.append(t)
    return samples

def compute_dt(samples):
    dt = [samples[i+1] - samples[i] for i in range(len(samples)-1)]
    dt.append(dt[-1])
    return dt

def update_schedule_fn(iteration, warmup, update_every):
    if warmup <= 0:
        return update_every
    progress = min(iteration / warmup, 1.0)
    val = progress * update_every
    return max(1, int(val))

def update_anneal(current_anneal):
    return current_anneal

def compute_loss(predicted, target):
    return sum((p - t) ** 2 for p, t in zip(predicted, target))

def proposal_network_sampling(ray_near, ray_far, proposal_network, fine_network, config, is_training, ground_truth):
    num_nerf_samples = config.get('num_nerf_samples_per_ray', 32)
    num_proposal_samples = config.get('num_proposal_samples_per_ray', (64,))
    num_iterations = config.get('num_proposal_network_iterations', 2)
    warmup = config.get('proposal_warmup', 1000)
    update_every = config.get('proposal_update_every', 100)

    samples = uniform_sampler(ray_near, ray_far, num_nerf_samples)
    anneal = 1.0
    steps_since_update = 0

    for iteration in range(num_iterations):
        densities = proposal_network(samples)
        dt = compute_dt(samples)
        pdf = [d * math.exp(-d * d_dt) for d, d_dt in zip(densities, dt)]
        pdf_sum = sum(pdf)
        pdf = [p / pdf_sum for p in pdf]

        samples = inverse_cdf_sample(pdf, ray_near, ray_far, num_proposal_samples[iteration])

        if is_training:
            steps_since_update += 1
            threshold = update_schedule_fn(iteration, warmup, update_every)
            if steps_since_update >= threshold:
                fine_outputs = fine_network(samples)
                loss = compute_loss(fine_outputs, ground_truth)
                # loss.backward() and optimizer.step() would happen here
                steps_since_update = 0
        anneal = update_anneal(anneal)

    final_outputs, _ = fine_network(samples)
    return final_outputs
```

**Parameters:**
- `num_proposal_samples_per_ray`: Number of samples per ray for each proposal step. Default: (64,) [S2, unofficial].
- `num_nerf_samples_per_ray`: Number of samples for the initial NERF model. Default: 32 [S2, unofficial].
- `num_proposal_network_iterations`: Number of proposal iterations. Default: 2 [S2, unofficial].
- `single_jitter`: Use same random jitter for all samples along a ray. Default: False [S2, unofficial].
- `proposal_warmup`: Steps for proposal network update schedule interpolation [S4, unofficial].
- `proposal_update_every`: Maximum frequency for proposal network updates [S4, unofficial].
- `use_same_proposal_network`: Share single network across iterations. Default: True [S4, unofficial].
- `initial_sampler`: Sampler for first iteration. Default: `UniformLinDispPiecewiseSampler` [S2, unofficial].
- `pdf_sampler`: Sampler for subsequent iterations. Default: `PDFSampler` [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Depth Discontinuities:** Accurate estimates around depth discontinuities are difficult, leading to visual artifacts if the oracle predicts exact geometric structures [S3]. Mitigation: Allow the oracle to return the same result for rays around discontinuities (sampling both foreground and background) [S3].
- **Aliasing:** Piece-wise linearity assumption for transmittance estimation introduces aliasing effects (z-aliasing) [S1].
- **Uniform Spread:** Samples are always spread out throughout the entire space without skipping, unlike spatial skipping methods [S1].

## Subtopics

### [Occupancy Proposal Sampling](14956-occupancy-proposal-sampling.md)
Occupancy Proposal Sampling is a ray sampling strategy that queries a lightweight occupancy proposal network at uniform intervals along each camera ray, then selects additional samples based on the initial samples to accelerate rendering. It differs from its parent, Proposal Network Sampling, by specifically utilizing an occupancy-based signal and employing separate hash table-backed static and dynamic branches for temporal scenes.

### [Ray-Conditioned Sample Prediction with Geometric Primitives](21371-ray-conditioned-sample-prediction-with-geometric-primitives.md)
This method predicts sample locations for volume rendering by intersecting input rays with predicted geometric primitives, ensuring multi-view consistency and efficient sampling. It differs from sibling methods like [Occupancy Proposal Sampling](14956-occupancy-proposal-sampling.md) by explicitly modeling sample positions as intersections with world-space primitives (planes or spheres) rather than discrete probability distributions or occupancy grids.

### Histogram Dilation
A technique to dilate proposal histograms to reduce aliasing artifacts caused by the proposal MLP being supervised only on rays corresponding to input pixels [S5]. It computes probability density $\hat{p}_i = \hat{w}_i / (\hat{s}_{i+1} - \hat{s}_i)$ from histogram $(\hat{s}, \hat{w})$, dilates by computing $\max_{s-\epsilon \leq s' < s+\epsilon} \hat{\boldsymbol{p}}_{\hat{\boldsymbol{s}}}(s')$, constructs new intervals with endpoints $\text{sort}(\hat{s} \cup \hat{s} - \epsilon \cup \hat{s} + \epsilon)$, computes max of all intervals in expanded set, converts dilated $\hat{p}$ back to histogram by multiplying by interval size, and normalizes histogram to sum to 1 [S5]. Dilation factor $\epsilon_k$ for level $k$: $\epsilon_k = \frac{a}{\prod_{k'=1}^{k-1} n_{k'}} + b$ where $n_{k'}$ is the sample count at level $k'$ [S5]. Hyperparameter $a = 0.5$ determines dilation relative to expected bin size, $b = 0.0025$ determines dilation in absolute terms [S5].

### Chunked Proposal Network Rendering
A chunked rendering pipeline that uses a PropNetEstimator to sample from a sequence of proposal networks, then composites results using the main radiance field [S6, unofficial]. It defines `prop_sigma_fn` to query proposal networks at midpoints (setting last sample sigma to infinity if `opaque_bkgd` is true), defines `rgb_sigma_fn` to query radiance field for RGB and sigma at midpoints (similar opaque background handling), loops over rays in chunks calling `estimator.sampling` with a list of proposal sigma functions, `prop_samples` per network, total `num_samples`, and `sampling_type`, calls rendering with `t_starts`, `t_ends`, `ray_indices=None`, `n_rays=None`, and `rgb_sigma_fn` to composite, and collates chunk results using `torch.cat` for tensors and reshape to image dimensions [S6, unofficial].

### Learning Sample Importance
A mechanism to predict the importance of each proposal sample to reduce computational burden by querying the fine network only on important samples [S7, unofficial]. The proposer predicts importance scores by regressing another set of $N_c + N_f$ scalars using the same mechanism as proposal generation (e.g., FC head on 'ray representation' vector for Pool and MLPMix architectures) [S7, unofficial]. Training uses the weight $w_i$ (from eq. 1) that each fine sample contributes to the final rendering as the target signal, thresholded at 0.03 to define positive (important) and negative (unimportant) samples, and trains the predictor using balanced logistic regression loss [S7, unofficial]. Importance threshold: 0.03 [S7, unofficial].

### Deep Learning Path Guiding
Müller et al. proposed a deep neural network model for the probability density function of samples, leveraging the learned model for sampling the ray’s outgoing direction [S8]. It is independent from scenes and local point parameters (e.g., including the textured BRDF) [S8]. However, the method is biased and sampling is very expensive [S8].

### Robust Sampling from Proposal
A sampling strategy that filters predicted PDFs to focus on high-probability bins, resembling nucleus sampling in NLP, to handle high-frequency integrands and bimodal distributions [S9]. For each predicted PDF $\hat{p}$, it finds the smallest subset $I \subseteq \{1..192\}$ such that $\sum_{i \in I} \hat{p}_i \geq \tau$ (where $\tau=0.98$), defines sampling PDF $q$ with $q_i = 1/|I|$ if $i \in I$ else 0, computes CDF $\Phi$ of $q$, and performs stratified inverse transform sampling to create samples [S9]. Threshold $\tau$: 0.98. Total samples per pixel: 12 from coarse probe + 18 additional adaptive samples = 30 total [S9].

### High-Resolution Proposal Network
A lightweight CNN that takes low-resolution probe outputs ($I_{128}, P_{128}$) and predicts high-resolution volume rendering weights ($\hat{P}_{512}$) for importance sampling [S9]. Formula: $\hat{P}_{512} = \text{Softmax}(\text{CNN}(P_{128}, I_{128})) \in \mathbb{R}^{192 \times 512 \times 512}$ where CNN is a lightweight network, Softmax produces discrete distributions along each ray, and $\hat{P}_{512}$ are the estimated proposal weights [S9]. Allocating 192 samples at $128 \times 128$ is computationally equivalent to allocating just 12 samples at $512 \times 512$, making the probe cheap relative to the high-res output [S9].

## Operating characteristics
**Time and Memory Complexity:**
- Time complexity is dominated by proposal and fine network queries, multiplied by `num_proposal_network_iterations` [S1][S7, unofficial]. Memory scales with proposal network size and per-ray sample storage [S1, S9]. Annealing and update schedules balance training quality and speed [S4, unofficial]. High-resolution probing at $128 \times 128$ with 192 samples is computationally equivalent to 12 samples at $512 \times 512$ [S9].

**Measured Performance:**
- Proposal networks can accelerate rendering by up to 64× in some scenarios by reducing the number of required samples for the fine network [S3].
- High-resolution proposal networks allow cheap probing at low resolution ($128 \times 128$) to guide sampling at high resolution ($512 \times 512$), with 192 samples at low res being equivalent to 12 samples at high res [S9].

**Strengths and Limitations:**
- Strengths: More accurate transmittance estimation, concentrates samples on high-contribution areas, reduces computational burden via importance prediction [S1][S7, unofficial].
- Limitations: Samples are always spread out throughout the entire space without skipping [S1]. Piece-wise linearity assumption for transmittance estimation introduces aliasing effects (z-aliasing) [S1]. Depth discontinuities are difficult to handle accurately, leading to visual artifacts [S3]. Deep learning path guiding variants are biased and sampling is very expensive [S8].

**When to Use:**
- Use when high-quality rendering with fewer samples is needed, and computational resources allow for neural network inference [S1, S3].

**When Not to Use:**
- Avoid when real-time performance is critical and neural network inference is too slow [S3].
- Avoid when depth discontinuities are prevalent and accurate geometric reconstruction is required without artifacts [S3].

## Background
Proposal Network Sampling originated from the Mip-NeRF 360 paper, which proposed using proposal networks to speed up PDF construction in neural radiance fields [S1, S5]. It was further developed in various NeRF variants and related works, including DONeRF (using depth oracle networks) [S3], GANeRF (using multiple proposal networks) [S4, unofficial], and NeRF in Detail (learning sample importance) [S7, unofficial]. The method is part of a broader trend towards importance sampling in volume rendering, unified under the concept of transmittance estimation [S1]. It is widely used in modern NeRF training pipelines, such as nerfstudio [S2, unofficial], and in high-fidelity 3D GAN rendering [S9].

## Sources
[S1] NerfAcc: Efficient Sampling Accelerates NeRFs, https://doi.org/10.1109/iccv51070.2023.01699, fetched 2026-10-26
[S2] nerfstudio-project/nerfstudio, https://github.com/nerfstudio-project/nerfstudio, fetched 2026-10-26 (unofficial)
[S3] DONeRF: Towards Real‐Time Rendering of Compact Neural Radiance Fields using Depth Oracle Networks, https://doi.org/10.1111/cgf.14340, fetched 2026-10-26
[S4] barbararoessle/ganerf, https://github.com/barbararoessle/ganerf, fetched 2026-10-27 (unofficial)
[S5] Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00539, fetched 2026-10-26
[S6] Yosshi999/faster-occgrid, https://github.com/Yosshi999/faster-occgrid, fetched 2026-10-24 (unofficial)
[S7] NeRF in detail: Learning to sample for view synthesis, https://doi.org/10.48550/arxiv.2106.05264, fetched 2026-10-27 (unofficial)
[S8] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
[S9] What You See is What You GAN: Rendering Every Pixel for High-Fidelity Geometry in 3D GANs, https://doi.org/10.1109/cvpr52733.2024.02148, fetched 2026-10-26

# Hard Sample Mining

Also called: HSM

## Overview
Hard Sample Mining (HSM) is an optimization strategy for neural radiance field (NeRF) training that reduces iteration time and memory usage by focusing gradient updates on a subsampled "hard" minibatch of point samples [S1]. It differs from sibling methods like [Nerfacc](5938-ray-centric-adaptive-step-and-termination.md) by explicitly ranking samples based on propagated pixel loss rather than pruning low-weight samples, ensuring that computational resources are allocated to samples contributing most to the training error [S1].

## How it works
**Inputs:** A batch of rays, their corresponding point samples (positions and densities), and the rendered pixel values compared against ground truth images [G].
**Outputs:** A subset of point samples (the hard minibatch) used for the backward pass and parameter update [S1].

**Data Structures:**
*   **Point Samples:** A list or tensor of $N$ samples per ray. Each sample $i$ contains position $\mathbf{x}_i$, density $\sigma_i$, and accumulated loss $L_i$ [G].
*   **Hard Minibatch:** A subset of indices $\mathcal{H} \subset \{1, \dots, N\}$ selected for gradient computation [G].

**Parameters:**
*   $B$: Total batch size (number of rays processed per iteration). Typical values are $B=218$ for Nerfacto and $B=220$ for Instant-NGP [S1].

**Steps:**
1.  **Forward Pass:** Render the current batch of rays using the current network state to obtain predicted pixel colors $\hat{C}$ [G].
2.  **Loss Calculation:** Compute the pixel-wise loss (e.g., MSE) between the predicted colors $\hat{C}$ and the ground truth colors $C$ for each ray [G].
3.  **Loss Propagation:** Propagate the pixel loss back to individual point samples along each ray. The contribution of each sample $i$ to the total ray loss is determined by its density and position in the volume rendering integral. Let $L_i$ be the loss attributed to sample $i$ [S1].
4.  **Ranking:** Rank all point samples across the entire batch by their propagated loss $L_i$ in descending order. Samples with higher loss are considered "harder" or more informative for the gradient update [S1].
5.  **Subsampling:** Select the top $K$ samples with the highest loss to form the hard minibatch $\mathcal{H}$ [S1].
6.  **Gradient Update:** Perform the backward pass and parameter update using only the samples in $\mathcal{H}$. Samples not in $\mathcal{H}$ do not contribute to the gradient for this iteration [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hard_sample_mining(rays, ground_truth_pixels, network, batch_size_B, hard_batch_size_K):
    # 1. Forward pass: render rays
    predicted_pixels = []
    all_samples = []
    ray_indices = []
    for ray_idx, ray in enumerate(rays):
        ray_samples = []
        t = ray.near
        T = 1.0
        color = [0.0, 0.0, 0.0]
        while t < ray.far:
            sigma = network.query_density(t)
            alpha = 1.0 - exp(-sigma * ray.step_size)
            c = network.query_color(t)
            color = [color[k] + T * alpha * c[k] for k in range(3)]
            T = T * (1.0 - alpha)
            ray_samples.append({'pos': t, 'sigma': sigma, 'T': T, 'alpha': alpha, 'c': c})
            t += ray.step_size
        predicted_pixels.append(color)
        all_samples.extend(ray_samples)
        ray_indices.extend([ray_idx] * len(ray_samples))

    # 2. Calculate pixel loss (MSE)
    pixel_losses = []
    for pred, gt in zip(predicted_pixels, ground_truth_pixels):
        loss = sum((p - g) ** 2 for p, g in zip(pred, gt)) / len(pred)
        pixel_losses.append(loss)

    # 3. Propagate loss to samples
    for ray_idx, ray in enumerate(rays):
        ray_loss = pixel_losses[ray_idx]
        ray_sample_indices = [i for i, r in enumerate(ray_indices) if r == ray_idx]
        total_weight = sum(all_samples[i]['T'] * (1.0 - exp(-all_samples[i]['sigma'] * ray.step_size)) for i in ray_sample_indices)
        for i in ray_sample_indices:
            s = all_samples[i]
            weight = s['T'] * (1.0 - exp(-s['sigma'] * ray.step_size))
            s['loss'] = (weight / total_weight) * ray_loss if total_weight > 0 else 0.0

    # 4. Rank samples
    all_samples.sort(key=lambda s: s['loss'], reverse=True)

    # 5. Subsample hard minibatch
    hard_minibatch = all_samples[:hard_batch_size_K]

    # 6. Gradient update
    # Zero gradients for the network parameters [G]
    network.zero_grad()
    # Compute loss and backward pass only for the hard minibatch [G]
    hard_loss = compute_loss(hard_minibatch, network)
    hard_loss.backward()
    # Update parameters using an optimizer (e.g., Adam) [G]
    optimizer.step()

    return network
```

**Edge Cases and Pitfalls:**
*   **Uniformly Challenging Content:** In scenes with unbounded backgrounds or multiple outward-facing objects, the pixel loss distribution becomes more uniform. This limits the computational efficiency gains because few samples are significantly "harder" than others [S1].
*   **Pose Errors:** Severe pose mistakes in the training dataset can produce "impossible to learn" point samples. These samples will consistently have high loss and crowd the hard minibatch, potentially degrading training stability [S1]. Mitigation techniques like uncertainty or pose estimation can be applied [S1].

## Operating characteristics
*   **Time Complexity:** Reduces iteration time by performing backward passes on a smaller subset of samples. The source reports faster convergence (~2x) to a given PSNR level on Mip-NeRF-360 scenes [S1].
*   **Memory Complexity:** Reduces dynamic memory footprint. For Nerfacto, memory usage dropped from 300 MB to 160 MB for normal iterations [S1].
*   **Performance:** Achieves ~1 dB validation PSNR gain per same training time on Mip-NeRF-360 scenes compared to baseline [S1].
*   **Strengths:** Focuses updates on informative samples, improving training efficiency and quality [S1].
*   **Limitations:** Less effective in scenes with uniform difficulty. Sensitive to dataset pose errors [S1].

## Background
Hard Sample Mining was introduced by J. Korhonen et al. in the paper "Efficient NeRF Optimization -- Not All Samples Remain Equally Hard" [S1]. The method was applied to PyTorch reimplementations of Instant-NGP and Nerfacto on Mip-NeRF-360 and NeRF synthetic datasets [S1]. It is distinct from Nerfacc's approach of pruning low-weight samples, as it uses propagated pixel loss for ranking [S1].

## Sources
[S1] Efficient NeRF Optimization -- Not All Samples Remain Equally Hard, https://arxiv.org/abs/2408.03193v1, fetched 2026-10-27

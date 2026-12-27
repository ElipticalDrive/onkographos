# Metropolis Light Transport for Participating Media

Also called: MLT, MLT for Participating Media, MLT with volumetric scattering, Metropolis Light Transport (Pauly et al.), Metropolis Sampling for Light Transport, Metropolis sampling

## Overview
Metropolis Light Transport (MLT) for participating media is a Monte Carlo rendering method that extends the Metropolis Light Transport algorithm to simulate global illumination in scenes containing radiatively participating media [S3]. It solves the problem of efficiently sampling complex light transport paths, such as volume caustics and multiple scattering events, which are difficult to capture with standard path tracing [S3]. Unlike standard path tracing, which relies on independent samples and often misses high-contribution paths in complex scenes, MLT explores the path space locally via Markov Chain Monte Carlo (MCMC) mutations, distributing paths proportionally to their contribution to the final image [S1, S3]. It is distinguished from its siblings by its ability to handle inhomogeneous media and general geometric models with minimal memory usage, at the cost of being a view-dependent method [S1].

## How it works
The method samples interaction points from a function of the optical thickness $\kappa t$ [S1]. It generates a sequence of light transport paths by randomly mutating a single current path, exploring the path space locally to focus on paths that contribute most to the rendered image [S1].

### Inputs and Outputs
*   **Inputs:** Scene geometry, participating media properties (extinction $\sigma_e$, scattering $\sigma_s$, absorption $\sigma_a$, phase function $f_p$, emittance $L_e$), camera model (pinhole), and an initial seed path.
*   **Outputs:** A rendered image where each pixel accumulates energy from the generated paths [S3].

### Data Structures
*   **Light Transport Path $\bar{x}$:** A sequence of $k+1$ vertices $x_i$ for a path of length $k$ [S3].
*   **Path Characteristic $l$:** An integer classifying the path. The $i$-th bit $b_i$ of $l$ is 1 if vertex $x_i$ is on a surface ($\partial$) and 0 if $x_i$ is in the volume ($\Omega$) [S3].
*   **Pixel Accumulator:** Stores the accumulated radiance for each pixel.

### Initialization
1.  **Estimate Total Brightness:** Determine the total image brightness $b$ using a suitable rendering algorithm (e.g., bidirectional path tracing) with a low number of samples ($10^4$–$10^5$) [S4]. This cost is negligible [S4].
2.  **Generate Seed Path:** Generate a seed path $\bar{x}_0$ for the Markov chain using bidirectional path tracing extended for participating media [S3].
3.  **Select Initial State:** Select one of the approximation samples as the initial state with probability proportional to $f(\bar{x})/p(\bar{x})$, where $f$ is the measurement contribution function and $p$ is the sampling pdf [S4]. This avoids start-up bias [S4].

### Propagation in Participating Media
Propagation determines the next interaction point $x$ in direction $\omega$ from current point $x_0$ by sampling distance $d$ from the transmittance $\tau$ [S3]. The transmittance is $\tau(x_0, x) = e^{-\int_{x_0}^x \sigma_e(t) dt}$ [S3].

*   **Homogeneous Media:** The distance is sampled explicitly as $d = \frac{\ln(1-\xi)}{-\sigma_e}$, where $\xi$ is a uniform random variable in $[0, 1]$ [S3]. Compare $d$ with the distance $s$ to the closest surface point $x_\partial$. If $d < s$, set $x = x_0 + d\omega$. Otherwise, set $x = x_\partial$ and adapt the pdf [S3].
*   **Inhomogeneous Media:** Solve $\ln(1-\xi) = -\int_0^d \sigma_e(x_0 + t\omega) dt$ using an improved ray marching algorithm [S3]. Accumulate $\sigma_e$ along the ray until the threshold is reached or a surface is hit [S3]. Equidistant sampling is avoided to prevent aliasing artifacts [S3].

### Mutation Loop
For each mutation step, a new state $\bar{y}$ is generated from the current state $\bar{x}$ using a tentative transition function $T(\bar{x} \rightarrow \bar{y})$ [S4].

1.  **Select Mutation Strategy:** Randomly select one mutation strategy from a set (e.g., bidirectional mutations, perturbations) according to a discrete probability density function (pdf) [S3]. Equal weights are recommended for robustness, though perturbations may be weighted higher in simple scenes [S3].
2.  **Generate Proposal:** Apply the selected strategy to create $\bar{y}$ [S3].
    *   *Bidirectional Mutations:* Delete a contiguous section of the path and replace it by appending vertices to both ends [S1].
    *   *Propagation Perturbation:* Displace an interaction point spatially and re-connect to the eyepoint [S3].
3.  **Compute Acceptance Probability:** Calculate $\alpha$ [S3]:
    $$ a(\bar{x} \rightarrow \bar{y}) := \min \left\{ 1, \frac{f(\bar{y})T(\bar{y} \rightarrow \bar{x})}{f(\bar{x})T(\bar{x} \rightarrow \bar{y})} \right\} $$
    where $f(\bar{x})$ is the measurement contribution function [S4].
4.  **Accept/Reject:** Sample $\alpha$. If accepted, $\bar{y}$ becomes the new current path; otherwise, $\bar{x}$ is repeated [S3].

### Rendering
Deposit a constant amount of energy at each pixel a path passes through, updating the image [S3]. Paths are distributed proportionally to their contribution [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def metropolis_light_transport_participating_media(scene, camera, num_mutations_per_pixel):
    # 1. Initialization
    # Estimate total brightness b using a low-sample BDPT or similar method
    b = estimate_total_brightness(scene, camera, num_samples=10000)
    
    # Generate initial seed path using BDPT for participating media
    # This path is selected with probability proportional to f/p
    current_path = generate_seed_path_bdpt(scene, camera, b)
    
    # Initialize image buffer
    image = zeros(camera.resolution)
    
    # 2. Main Loop
    for pixel in camera.pixels:
        # Reset path for this pixel's chain (or continue from previous if correlated)
        # Note: Standard MLT runs one chain per pixel or a few chains
        path = current_path 
        
        for m in range(num_mutations_per_pixel):
            # Deposit energy
            deposit_energy(path, pixel, image)
            
            # Mutation Step
            # Select mutation strategy with equal weights (robust setting)
            strategy = select_mutation_strategy_uniformly()
            
            # Generate tentative sample y from x
            tentative_path = apply_mutation(path, strategy, scene)
            
            # Compute acceptance probability
            # f(x) is the measurement contribution function
            # T(x->y) is the transition probability
            f_x = compute_measurement_contribution(path, scene, camera)
            f_y = compute_measurement_contribution(tentative_path, scene, camera)
            
            # For symmetric perturbations, T(x->y) = T(y->x), simplifying the ratio
            # For general mutations, compute the ratio explicitly
            acceptance_ratio = (f_y * transition_probability(tentative_path, path)) / \
                               (f_x * transition_probability(path, tentative_path))
            
            alpha = min(1.0, acceptance_ratio)
            
            # Accept or reject
            if random_uniform() < alpha:
                path = tentative_path
            # Else: path remains unchanged (rejection)
            
        # Ergodicity: Occasionally generate independent paths to avoid getting stuck
        if random_uniform() < ergodicity_probability:
            path = generate_seed_path_bdpt(scene, camera, b)
            
    return image

def deposit_energy(path, pixel, image):
    # Deposit constant energy for each pixel the path passes through
    # Implementation depends on specific pixel filter and path contribution
    pass

def apply_mutation(path, strategy, scene):
    if strategy == "bidirectional":
        return bidirectional_mutation(path, scene)
    elif strategy == "propagation_perturbation":
        return propagation_perturbation(path, scene)
    elif strategy == "scattering_perturbation":
        return scattering_perturbation(path, scene)
    else:
        raise ValueError("Unknown strategy")
```

## Subtopics

### [Primary Sample Space Metropolis Light Transport (PSSMLT)](12269-primary-sample-space-metropolis-light-transport-pssmlt.md)
Applies mutations to random number vectors in primary sample space rather than path space. Limited by the expressiveness of the underlying path tracer.

### [Pseudo-marginal Metropolis Light Transport (PSSMLT)](12276-pseudo-marginal-metropolis-light-transport-pssmlt.md)
Enables MLT in heterogeneous media by replacing the intractable exact contribution with an unbiased estimator. Uses ratio tracking for speed.

### [Metropolis Light Transport](12286-metropolis-light-transport.md)
The base method for vacuum scenes, using MCMC to sample light paths via small and large mutations.

### [Bidirectional Mutations](21307-bidirectional-mutations.md)
A proposal strategy that deletes a contiguous path section and replaces it by appending vertices to both ends.

### Energy Redistribution Path Tracing
An extension to the original MLT algorithm that samples a large set of paths with standard path tracing methods and then runs many short MCMC chains starting from each initial sample [S5]. The main benefit is that a well-stratified initial sample set (e.g., one path per pixel) can be preserved [S5].

## Operating characteristics
*   **Time Complexity:** The method is computationally expensive. Performance depends heavily on the number of mutations per pixel and the complexity of the media. For example, rendering a 720x490 pixel image with 640 mutations per pixel took 15 hours on a 400 MHz CPU [S3].
*   **Memory Complexity:** Requires little storage as it is based on point sampling and does not require memory-intensive data structures for scene discretization [S3].
*   **Strengths:** Handles inhomogeneous media, multiple scattering, and complex geometries (procedural, fractals) without discretization [S3]. Effective for volume caustics and color bleeding [S3].
*   **Limitations:** View-dependent [S1]. Poor performance when light source and camera aperture are small and paths contain multiple singular scattering interactions separated by diffuse interactions [S3]. Caustic perturbations are ineffective for caustics seen through mirrors due to pinhole camera constraints [S3].
*   **Pitfalls:** Uneven sampling and sharp shadow boundary artifacts occur if perturbation weights are too high relative to bidirectional mutations in complex scenes [S3]. Ergodicity is not guaranteed by mutations alone; independent paths must be generated at random intervals [S4].

## Background
The Metropolis Light Transport algorithm was first presented by Veach and Guibas in 1997 [VG97] and strongly modified by Kelemen et al. in 2002 [KSKAC02] [S4]. The extension to participating media was proposed by Pauly et al. [67] (2000) [S2, S3]. It is based on the Metropolis sampling technique for handling difficult sampling problems in computational physics [MRR53] [S1, S3]. The method is used for complex scenes represented procedurally or by implicit models, and for participating media defined implicitly [S3].

## Sources
[S1] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S2] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
[S3] Metropolis Light Transport for Participating Media, https://doi.org/10.1007/978-3-7091-6303-0_2, fetched 2026-10-26
[S4] Unbiased Global Illumination with Participating Media, http://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/ugiwpm.pdf, fetched 2026-10-30
[S5] Pseudo-marginal metropolis light transport, https://doi.org/10.1145/2820903.2820922, fetched 2026-10-30

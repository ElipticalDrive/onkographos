# Noise Application

Also called: Poisson/Normal Noise Injection, Poisson Noise Modeling for Projection Data

## Overview
Noise Application simulates realistic detector noise in projection data by modeling photon counting statistics as a Poisson distribution, or by adding Gaussian noise [S1][S2, unofficial]. It solves the problem of generating synthetic data that reflects the statistical limitations of physical X-ray detectors, which is essential for training robust reconstruction algorithms [S1]. Unlike procedural density generation which creates spatial texture, this method operates on the measurement domain (projections) or point cloud geometry to introduce statistical variance [S1][S3, unofficial].

## How it works
The method covers X-ray projection noise modeling [S1], generalized Poisson/Normal noise injection [S2, unofficial], and point cloud displacement augmentation [S3, unofficial].

### Inputs and Outputs
*   **Input (X-ray):** Projection data $p$ (float array on negative logarithmic scale), noise level $\rho$ (float, optional) [S1].
*   **Input (Generalized):** Image data, mode ('poisson' or 'normal'), scaling parameter $\sigma$ (float) [S2, unofficial].
*   **Input (Point Cloud):** Point coordinates, scaling factor `coeff` [S3, unofficial].
*   **Output:** Noisy data and noise vector $e$ (for X-ray) [S1].

### Data Structures
*   **Projection Data:** 2D array of shape $(H, W)$ representing detector pixel intensities on a negative logarithmic scale [S1].
*   **Noise Vector:** 2D array of shape $(H, W)$ storing the difference $p_{noisy} - p$ in the log domain [S1].

### Steps (Poisson Model for X-ray Projections)
This algorithm converts log-scale projection data to photon counts, applies Poisson noise, and converts back [S1].

1.  **Convert to Photon Counts:** The input projection data $p$ is on a negative logarithmic scale. Convert to photon counts $N$ by exponentiating: $N = \exp(-p)$ [S1][G].
2.  **Integer Conversion:** Apply the floor function to ensure integer values, as photon counts are discrete: $N_{int} = \lfloor N \rfloor$ [S1].
3.  **Sample Poisson Distribution:** For each pixel $i$, sample a value $N'_{i}$ from a Poisson distribution with mean $\lambda = N_{int, i}$: $N'_{i} \sim \text{Poisson}(N_{int, i})$ [S1].
4.  **Convert Back to Log Scale:** Convert the noisy photon counts back to the negative logarithmic scale: $p_{noisy} = -\ln(N'_{i})$ [S1].
5.  **Compute Noise Vector:** Calculate the noise vector $e$ as the difference between the noisy projection and the original projection in the log domain: $e = p_{noisy} - p$ [S1].

### Steps (Generalized Mode Selection)
A generalized implementation allows switching between Poisson and Normal noise [S2, unofficial].

1.  If `mode` is 'poisson':
    *   Scale input image by parameter $\sigma$ (norm factor) [S2, unofficial].
    *   Sample from Poisson distribution using scaled intensity as mean [S2, unofficial].
    *   Return noisy image.
2.  If `mode` is 'normal':
    *   Sample from Normal distribution with mean = input image and standard deviation = parameter $\sigma$ [S2, unofficial].
    *   Return noisy image.

### Steps (Point Cloud Noise Injection)
For point cloud data augmentation, noise is applied as random displacement [S3, unofficial].

1.  **Calculate Bounding Box:** Compute the diagonal length $d$ of the point cloud's oriented bounding box using a geometry library [S3, unofficial].
2.  **Generate Offsets:** For each point, generate a random offset vector $\delta$. The magnitude is bounded by $\pm d \times \text{coeff}$, where `coeff` is a scaling factor [S3, unofficial].
3.  **Apply Offset:** Add $\delta$ to the point coordinates [S3, unofficial].

### Formulas
*   **Relative Noise Level:** The noise level $\rho$ is defined as the ratio of the noise vector norm to the forward projection of the ground truth volume $\bar{x}$ [S1]:
    $$ \rho = \frac{\|e\|_2}{\|A\bar{x}\|_2} $$
    Where:
    *   $e$ is the noise vector added to the forward projection [S1].
    *   $A$ is the forward projection operator [S1].
    *   $\bar{x}$ is the ground truth volume [S1].

### Parameters
*   **Noise Levels ($\rho$):** 0.25% (high-quality scan baseline), 1% (moderate), 5% (high) [S1].
*   **Mode:** String, 'poisson' or 'normal' [S2, unofficial].
*   **Parameter ($\sigma$):** Float. Norm factor for Poisson noise or standard deviation for Normal noise [S2, unofficial].
*   **Coeff:** Scaling factor for point cloud noise, sampled uniformly from [0.003, 0.01] [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def apply_poisson_noise(projection_data: np.ndarray) -> tuple:
    """
    Applies Poisson noise to X-ray projection data on a negative logarithmic scale.
    
    Args:
        projection_data: 2D array of float, negative log scale intensities.
        
    Returns:
        noisy_projection: 2D array of float, noisy negative log scale intensities.
        noise_vector: 2D array of float, difference between noisy and original.
    """
    # Step 1: Convert to photon counts
    photon_counts = np.exp(-projection_data)
    
    # Step 2: Integer conversion
    photon_counts_int = np.floor(photon_counts).astype(int)
    
    # Step 3: Sample Poisson distribution
    noisy_photon_counts = np.random.poisson(photon_counts_int)
    
    # Step 4: Convert back to log scale
    # Guard against log(0) when Poisson sample yields 0 [G]
    noisy_photon_counts = np.maximum(noisy_photon_counts, 1)
    noisy_projection = -np.log(noisy_photon_counts)
    
    # Step 5: Compute noise vector
    noise_vector = noisy_projection - projection_data
    
    return noisy_projection, noise_vector

def apply_generalized_noise(image: np.ndarray, mode: str, param: float) -> np.ndarray:
    """
    Applies either Poisson or Normal noise based on mode.
    
    Args:
        image: Input image data.
        mode: 'poisson' or 'normal'.
        param: Scaling factor (norm factor for Poisson, std dev for Normal).
        
    Returns:
        Noisy image.
    """
    if mode == 'poisson':
        scaled_image = image * param
        noisy_image = np.random.poisson(scaled_image)
        return noisy_image
    elif mode == 'normal':
        noisy_image = np.random.normal(loc=image, scale=param)
        return noisy_image
    else:
        raise ValueError("Mode must be 'poisson' or 'normal'")

def apply_point_cloud_noise(points: np.ndarray, coeff: float) -> np.ndarray:
    """
    Applies random displacement noise to point cloud vertices.
    
    Args:
        points: Array of shape (N, 3) representing point coordinates.
        coeff: Scaling factor for noise magnitude.
        
    Returns:
        Noisy points array.
    """
    # Step 1: Calculate bounding box diagonal
    min_coords = np.min(points, axis=0)
    max_coords = np.max(points, axis=0)
    diag_length = np.linalg.norm(max_coords - min_coords)
    
    # Step 2: Generate random offsets
    bounds = diag_length * coeff
    offsets = np.random.uniform(-bounds, bounds, size=points.shape)
    
    # Step 3: Apply offset
    noisy_points = points + offsets
    
    return noisy_points
```

### Edge Cases and Pitfalls
*   **Zero Counts:** When converting back from photon counts to log scale, if a Poisson sample yields 0, $\ln(0)$ is undefined. A guard value (e.g., 1) should be used [G].
*   **Single Energy Assumption:** Poisson noise modeling assumes a single energy spectrum. Real X-ray sources have a wider spectrum, leading to multiple Poisson distributions with different means [S1].
*   **Electrical Noise:** Detectors also exhibit electrical (Gaussian) noise, which is not captured by the Poisson model alone [S1].
*   **Integer Constraint:** Poisson noise requires integer inputs; the floor function must be applied before sampling [S1].

## Subtopics

### Point Cloud Noise Injection
A data augmentation technique that adds random displacement noise to point cloud vertices to simulate misalignment, noise, or outliers for training robustness [S3, unofficial]. It uses a scaling factor `coeff` sampled from [0.003, 0.01] to bound the displacement by the point cloud's bounding box diagonal [S3, unofficial].

### Energy-dependent DQE Noise Model
A noise simulation technique that applies energy-dependent Detective Quantum Efficiency (DQE) to photon-limited raytracing by adjusting Poisson sampling statistics per energy bin [S4, unofficial]. The mean number of photons $N_j$ with energy $E_j$ is calculated, and a Poisson distribution with mean $DQE \times N_j$ is sampled [S4, unofficial]. The result is divided by DQE to preserve average photon fluence [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of pixels or points, as noise is applied independently per element [G].
*   **Memory Complexity:** $O(N)$ to store the noise vector and output data [G].
*   **Performance:** The Poisson model is computationally inexpensive but assumes single-energy spectra, which may not reflect real laboratory X-ray sources with wider energy spectra [S1].
*   **Strengths:** Provides statistically realistic noise for X-ray projection data; simple to implement; supports both Poisson and Normal distributions [S1][S2, unofficial].
*   **Limitations:** Does not account for multi-energy effects or electrical noise without extensions; Poisson model is an approximation for real detectors [S1].
*   **When to Use:** When simulating X-ray CT projection data for reconstruction algorithm testing; when augmenting point cloud datasets [S1][S3, unofficial].
*   **When Not to Use:** When high-fidelity multi-energy spectral simulation is required (use Energy-dependent DQE Noise Model instead) [S4, unofficial].

## Background
Noise Application originated in the context of X-ray computed tomography (CT) simulation, where realistic noise models are essential for evaluating reconstruction algorithms [S1]. The Poisson noise model is based on the statistical nature of photon counting, where variance equals the signal [S1]. The relative noise level formula $\rho = \|e\|_2 / \|A\bar{x}\|_2$ was introduced to quantify noise levels in simulated experiments [S1]. The method has been extended to point cloud data augmentation for machine learning robustness [S3, unofficial] and to multi-energy simulations using DQE [S4, unofficial].

## Sources
[S1] Improved dynamic imaging of multiphase flow by constrained tomographic reconstruction., https://doi.org/10.1038/s41598-021-91776-1, fetched 2026-10-26
[S2] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)
[S3] pbonazzi/guassian-diffusion, https://github.com/pbonazzi/guassian-diffusion, fetched 2026-10-28 (unofficial)
[S4] Concluding Report: Quantitative Tomography Simulations and Reconstruction Algorithms, https://digital.library.unt.edu/ark:/67531/metadc1402437/?q=tomographic reconstruction, fetched 2026-10-28 (unofficial)

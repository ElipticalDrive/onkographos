# Neighborhood Weighted Gaussian Mixture Model

Also called: Gaussian Mixture Model with Neighborhood Weighting, NW-GMM, Neighborhood-weighted GMM, Weighted Gaussian Mixture Model

## Overview
The Neighborhood Weighted Gaussian Mixture Model (NW-GMM) is a statistical classification method for vectorial volumes that integrates spatial neighborhood information into the probability estimation of tissue classes to solve noise sensitivity and boundary misclassification [S1][S2, unofficial]. Unlike standard Gaussian Mixture Models (GMM) which rely solely on voxel intensity distributions, NW-GMM weights the likelihood of each class by the probabilities of neighboring voxels, producing more homogeneous regions and reducing partial volume effects [S2, unofficial]. It builds on [Gaussian Mixture Models](15189-gaussian-mixture-models.md) by modifying the Expectation-Maximization (EM) update step to incorporate spatial continuity constraints [S1][S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   A vectorial volume $V$ composed of $I$ voxels, denoted as $x_i$ for $i = 1, \dots, I$ [S1].
*   Each voxel $x_i$ is an $n$-dimensional vector representing $n$ registered acquisitions or channels [S1].
*   $K$: The number of tissue classes or materials [S1].
*   $N_i$: The spatial neighborhood set of voxels surrounding voxel $i$ [S2, unofficial].

**Outputs:**
*   Class probabilities $p(k|x_i, \Theta)$ for each voxel $i$ and each class $k \in \{1, \dots, K\}$ [S1].
*   Model parameters $\Theta$ [S1].

### Data Structures
*   **Voxel Data:** A 3D array of shape $(I_x, I_y, I_z)$ where each element is a vector of size $n$ [S1].
*   **Probabilities:** A 2D array `prob[I][K]` storing $p(k|x_i, \Theta)$ for all voxels and classes [G].
*   **Parameters:** Mixing coefficients $\alpha_k$ (S1 denotes them as $\beta_k$) summing to 1, means $\boldsymbol{\mu}_k$ (size $n$), and covariances $\boldsymbol{\Sigma}_k$ ($n \times n$) [S1][S2, unofficial].
*   **Weights:** A 2D array `W[I][K]` storing neighborhood weights $W_{ik}$ for each voxel and class [S2, unofficial].

### Formulas
The probability density function for class $k$ at voxel $x_i$ is the multivariate Gaussian:
$$ f_k(x_i) = \mathcal{N}(x_i | \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k) $$

The neighborhood weight $W_{ik}$ for class $k$ at voxel $i$ is defined as the sum of the probabilities of class $k$ in the neighborhood $N_i$:
$$ W_{ik}^{(t)} = \sum_{n \in N_i} p(k|x_n, \Theta^{(t)}) $$

The final classification probability for class $k$ at voxel $i$, incorporating the neighborhood weight, is:
$$ p(k|x_i, \Theta^{(t)}) = \frac{W_{ik}^{(t)} \alpha_k f_k(x_i | \Theta^{(t)})}{\sum_{j=1}^{K} W_{ij}^{(t)} \alpha_j f_j(x_i | \Theta^{(t)})} $$

### Parameters
*   $K$: Number of classes [S1].
*   $n$: Dimensionality of the voxel vector, equal to the number of registered acquisitions [S1].
*   $N_i$: Neighborhood definition [S2, unofficial].
*   $\Theta_k$: Parameters governing the $k$-th component density, consisting of the mean and covariance/standard deviation [S1].

### Steps
1.  **Initialization:** Initialize parameters $\Theta^{(0)}$ (means, covariances, mixing coefficients) [G].
2.  **Iteration:** Repeat until convergence:
    a.  **Compute Neighborhood Weights:** For each voxel $i$ and class $k$, calculate $W_{ik}^{(t)}$ using the probabilities from the previous iteration [S2, unofficial].
    b.  **Update Probabilities:** For each voxel $i$ and class $k$, compute the weighted posterior probability using the formula above [S2, unofficial].
    c.  **Update Parameters:** Estimate new parameters $\Theta^{(t+1)}$ using the standard GMM Maximum Likelihood Estimation (MLE) formulas weighted by the updated probabilities [S2, unofficial][G].
3.  **Output:** Return the final class probabilities $p(k|x_i, \Theta)$ and parameters $\Theta$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def zeros(shape):
    return [[0.0 for _ in range(shape[1])] for _ in range(shape[0])]

def gaussian_pdf(x, mu, sigma_inv, log_det):
    """Compute multivariate Gaussian PDF value [G]."""
    diff = [x[j] - mu[j] for j in range(len(x))]
    quad = sum(diff[j] * sigma_inv[j][k] * diff[k] for j in range(len(x)) for k in range(len(x)))
    return math.exp(-0.5 * quad - 0.5 * log_det - len(x) * 0.5 * math.log(2 * math.pi))

def initialize_means(voxels, K):
    """Random initialization of means [G]."""
    n = len(voxels[0])
    min_val = min(v[d] for v in voxels for d in range(n))
    max_val = max(v[d] for v in voxels for d in range(n))
    return [[random.uniform(min_val, max_val) for _ in range(n)] for _ in range(K)]

def nw_gmm(vectorial_volume, K, max_iterations, neighborhood_func):
    """
    vectorial_volume: 3D array of shape (D, H, W) where each element is a vector of size n.
    K: Number of classes.
    max_iterations: Maximum number of EM iterations.
    neighborhood_func: Function that returns list of neighbor indices for a given voxel index.
    """
    # Flatten 3D volume to 1D list of vectors for algorithmic simplicity
    voxels = [v for row in vectorial_volume for col in row for v in col]
    I = len(voxels)
    n = len(voxels[0])
    
    # Initialize parameters
    mu = initialize_means(voxels, K)
    # Assume diagonal covariance for brevity; full covariance inversion is standard [G]
    sigma = [[[[1.0 if i==j else 0.0 for j in range(n)] for i in range(n)] for _ in range(K)]
    alpha = [1.0 / K for _ in range(K)]
    
    # Initialize probabilities using standard GMM [G]
    prob = zeros((I, K))
    for i in range(I):
        x = voxels[i]
        for k in range(K):
            sigma_inv = [[1.0/sigma[k][r][r] if r==c else 0.0 for c in range(n)] for r in range(n)]
            log_det = sum(math.log(sigma[k][r][r]) for r in range(n))
            prob[i][k] = gaussian_pdf(x, mu[k], sigma_inv, log_det)
        denom = sum(alpha[k] * prob[i][k] for k in range(K))
        for k in range(K):
            prob[i][k] /= denom
            
    for t in range(1, max_iterations + 1):
        # Step 1: Compute Neighborhood Weights
        W = zeros((I, K))
        for i in range(I):
            neighbors = neighborhood_func(i)
            for k in range(K):
                W[i][k] = sum(prob[n_idx][k] for n_idx in neighbors)
        
        # Step 2: Update Probabilities with Weights
        new_prob = zeros((I, K))
        for i in range(I):
            x = voxels[i]
            for k in range(K):
                sigma_inv = [[1.0/sigma[k][r][r] if r==c else 0.0 for c in range(n)] for r in range(n)]
                log_det = sum(math.log(sigma[k][r][r]) for r in range(n))
                fk = gaussian_pdf(x, mu[k], sigma_inv, log_det)
                weighted_likelihood = W[i][k] * alpha[k] * fk
                
                denominator = 0.0
                for j in range(K):
                    sigma_inv_j = [[1.0/sigma[j][r][r] if r==c else 0.0 for c in range(n)] for r in range(n)]
                    log_det_j = sum(math.log(sigma[j][r][r]) for r in range(n))
                    fj = gaussian_pdf(x, mu[j], sigma_inv_j, log_det_j)
                    denominator += W[i][j] * alpha[j] * fj
                
                new_prob[i][k] = weighted_likelihood / denominator
        
        prob = new_prob
        
        # Step 3: Update Parameters (MLE with weights)
        for k in range(K):
            N_k = sum(prob[i][k] for i in range(I))
            if N_k == 0:
                continue
            alpha[k] = N_k / I
            
            mu[k] = [sum(prob[i][k] * voxels[i][d] for i in range(I)) / N_k for d in range(n)]
            
            sigma[k] = [[0.0 for _ in range(n)] for _ in range(n)]
            for i in range(I):
                diff = [voxels[i][d] - mu[k][d] for d in range(n)]
                for r in range(n):
                    for c in range(n):
                        sigma[k][r][c] += prob[i][k] * diff[r] * diff[c]
            for r in range(n):
                for c in range(n):
                    sigma[k][r][c] /= N_k
            
    return prob, mu, sigma, alpha
```

### Edge Cases and Pitfalls
*   **Boundary Misclassification:** Standard GMM fails at boundaries due to intensity mixing, which NW-GMM addresses by incorporating neighborhood information [S1].
*   **Noise Sensitivity:** NW-GMM is less sensitive to noise than standard GMM, though severe noise can still distort neighborhood weights [S2, unofficial].
*   **Partial Volume Effects:** The method handles partial volume effects better than scalar-based methods by considering spatial continuity [S2, unofficial].
*   **Convergence:** The EM algorithm may converge to local optima, making initialization critical [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Strengths:** Produces more homogeneous segmentation regions; significantly reduces noise sensitivity; effectively handles boundary misclassification and partial volume effects in vectorial volumes [S2, unofficial].
*   **Limitations:** Requires careful selection of neighborhood size; performance depends on the quality of initial parameter estimates [S1][S2, unofficial].
*   **When to Use:** Ideal for medical imaging vectorial volumes (e.g., multi-phase CT, MRI) where spatial continuity is important and noise/boundary issues are prevalent [S1][S2, unofficial].
*   **When Not to Use:** Not given in the sources [S1][S2, unofficial].

## Background
The Neighborhood Weighted Gaussian Mixture Model was proposed to address the limitations of standard GMM in classifying vectorial volumes, particularly in medical imaging [S1]. Standard GMM relies solely on intensity distributions, leading to misclassification on boundaries and in inhomogeneous regions with noise [S1]. The method integrates spatial neighborhood information into the EM algorithm, assuming that tissue classes are continuous and that the probability of a class at a voxel is influenced by its neighbors [S2, unofficial]. It was applied to soft segmentation of tissues after 3D/3D registration of multi-volume data [S1]. The approach was evaluated on synthetic 2D images with vector data, demonstrating improved homogeneity and noise robustness compared to standard GMM [S2, unofficial].

## Sources
[S1] A multivolume visualization method for spatially aligned volumes after 3D/3D image registration, https://doi.org/10.1016/j.irbm.2011.01.040, fetched 2026-10-26
[S2] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)

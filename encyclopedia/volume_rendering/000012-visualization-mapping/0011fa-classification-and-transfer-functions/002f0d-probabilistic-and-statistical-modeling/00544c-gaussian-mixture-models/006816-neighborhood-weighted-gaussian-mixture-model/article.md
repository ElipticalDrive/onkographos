# Neighborhood Weighted Gaussian Mixture Model

Also called: Gaussian Mixture Model with Neighborhood Weighting, NW-GMM, Neighborhood-weighted GMM, Weighted Gaussian Mixture Model

## Overview
The Neighborhood Weighted Gaussian Mixture Model (NW-GMM) is a statistical classification method for vectorial volumes that integrates spatial neighborhood information into the probability estimation of tissue classes [S1][S2, unofficial]. It solves the problem of noise sensitivity and partial volume effects inherent in standard GMMs, which rely solely on voxel intensity distributions and often suffer from misclassification at boundaries [S1][S2, unofficial]. Unlike standard GMMs, NW-GMM weights the likelihood of a class at a voxel by the posterior probabilities of that class in its spatial neighborhood, enforcing spatial continuity [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A vectorial volume consisting of $I$ voxels, where each voxel $x_i$ is an $n$-dimensional vector representing registered acquisitions (e.g., multi-phase CT values) [S1][S2, unofficial].
*   **Input:** $K$, the number of tissue/material classes [S1].
*   **Input:** $N_i$, the spatial neighborhood set of voxels surrounding voxel $i$ [S2, unofficial].
*   **Output:** For each voxel $i$ and class $k$, the posterior probability $p(k|x_i; \Theta)$ [S1][S2, unofficial].

**Data Structures:**
*   **Volume Data:** A 3D array of vectors of size $n$ [S1][S2, unofficial].
*   **Parameters $\Theta_k$:** For each class $k \in \{1, \dots, K\}$, a mean vector $\mu_k \in \mathbb{R}^n$ and a covariance matrix $\Sigma_k \in \mathbb{R}^{n \times n}$ [S2, unofficial].
*   **Mixing Coefficients:** A vector $\alpha \in \mathbb{R}^K$ (denoted $\beta_k$ in [S1]), where $\sum_{k=1}^K \alpha_k = 1$ [S1][S2, unofficial].
*   **Probabilities:** A 2D array of size $I \times K$ storing $p(k|x_i; \Theta^t)$ for the current iteration $t$ [S2, unofficial].
*   **Weights:** A 2D array of size $I \times K$ storing $W_{ik}$ [S2, unofficial].

**Algorithm Steps:**
The method uses the Expectation-Maximization (EM) algorithm to estimate parameters, modified to include neighborhood weights [S1][S2, unofficial].

1.  **Initialization:** Initialize parameters $\Theta^0 = \{\mu_k^0, \Sigma_k^0\}_{k=1}^K$ and mixing coefficients $\alpha^0$ [S2, unofficial]. Initialize probabilities $p(k|x_i; \Theta^0)$ using standard GMM likelihoods [S2, unofficial].
2.  **Iteration:** Repeat until convergence for iteration $t = 0, 1, \dots$:
    a.  **Compute Neighborhood Weights:** For each voxel $i$ and class $k$, calculate the weight $W_{ik}$ based on the probabilities of the neighbors in $N_i$ [S2, unofficial]:
        $$ W_{ik} = \sum_{n \in N_i} p(k|x_n; \Theta^t) $$
    b.  **E-Step (Update Probabilities):** Update the posterior probability for each voxel $i$ and class $k$ using Bayes' rule with the neighborhood weight [S2, unofficial]:
        $$ p(k|x_i; \Theta^t) = \frac{\beta_k W_{ik} p_k(x_i | \Theta_k^t)}{\sum_{j=1}^{K} \beta_k W_{jk} p_j(x_i | \Theta_j^t)} $$
        where $p_k(x_i | \Theta_k^t)$ is the multivariate Gaussian probability density function for class $k$ at voxel $i$ [S2, unofficial]. The factor $\beta_k$ cancels in the numerator and denominator, yielding $\frac{W_{ik} p_k(x_i | \Theta_k^t)}{\sum_{j=1}^{K} W_{jk} p_j(x_i | \Theta_j^t)}$ [S1].
    c.  **M-Step (Update Parameters):** Estimate the new parameter set $\Theta^{t+1}$ and mixing coefficients $\alpha^{t+1}$ based on the updated probabilities $p(k|x_i; \Theta^t)$ [S2, unofficial]. The standard M-step for GMM is weighted by the posterior probabilities [S2, unofficial].
        *   Update mixing coefficients:
            $$ \alpha_k^{t+1} = \frac{1}{I} \sum_{i=1}^{I} p(k|x_i; \Theta^t) $$
        *   Update mean:
            $$ \mu_k^{t+1} = \frac{\sum_{i=1}^{I} p(k|x_i; \Theta^t) x_i}{\sum_{i=1}^{I} p(k|x_i; \Theta^t)} $$
        *   Update covariance:
            $$ \Sigma_k^{t+1} = \frac{\sum_{i=1}^{I} p(k|x_i; \Theta^t) (x_i - \mu_k^{t+1})(x_i - \mu_k^{t+1})^T}{\sum_{i=1}^{I} p(k|x_i; \Theta^t)} $$

**Parameters:**
*   $K$: Number of classes/tissues [S1].
*   $n$: Dimensionality of the voxel vector (number of acquisitions) [S1][S2, unofficial].
*   $N_i$: Neighborhood set. Typically a 6-, 18-, or 26-neighborhood in 3D [S2, unofficial]. Not given in the sources.

**Pitfalls:**
*   Standard GMM is susceptible to noise and boundary misclassification; NW-GMM addresses this by incorporating neighborhood information [S1][S2, unofficial].
*   The method assumes tissue continuity [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def neighborhood_weighted_gmm(volume, K, neighborhood_indices, max_iter=100, tol=1e-4):
    """
    volume: np.array of shape (I, n), where I is number of voxels, n is dimensionality.
    K: number of classes.
    neighborhood_indices: list of lists, where neighborhood_indices[i] contains indices of neighbors for voxel i.
    """
    I, n = volume.shape
    
    # Initialize parameters using K-means [G]
    means, covs, alphas = _initialize_gmm(volume, K)
    
    # Initialize probabilities using standard GMM likelihoods [S2, unofficial]
    probs = _compute_gmm_probs(volume, means, covs, alphas)
    
    for t in range(max_iter):
        # 1. Compute Neighborhood Weights
        # W[i, k] = sum of probs[n, k] for n in neighborhood_indices[i] [S2, unofficial]
        weights = np.zeros((I, K))
        for i in range(I):
            for k in range(K):
                weights[i, k] = np.sum(probs[neighborhood_indices[i], k])
        
        # 2. E-Step: Update Probabilities
        # Compute likelihoods f_k(x_i) [S2, unofficial]
        likelihoods = np.zeros((I, K))
        for k in range(K):
            diff = volume - means[k]
            L = np.linalg.cholesky(covs[k])
            y = np.linalg.solve(L, diff.T)
            dist = np.sum(y**2, axis=0)
            log_det = 2 * np.sum(np.log(np.diag(L)))
            log_pdf = -0.5 * (n * np.log(2 * np.pi) + log_det + dist)
            likelihoods[:, k] = np.exp(log_pdf)
        
        # Numerator: alpha_k * W_ik * f_k(xi) [S1]
        numerator = alphas * weights * likelihoods
        
        # Denominator: sum_j (alpha_j * W_ij * f_j(xi)) [S1]
        # Note: [S1] writes denominator as sum_j(beta_k W_jk p_j), but beta_k cancels with numerator beta_k.
        # We implement the non-canceling weighted form consistent with spatial weighting.
        denominator = np.sum(alphas * weights * likelihoods, axis=1)
        
        # Avoid division by zero
        denominator = np.maximum(denominator, 1e-10)
        
        probs_new = numerator / denominator[:, np.newaxis]
        
        # Check convergence
        if np.max(np.abs(probs_new - probs)) < tol:
            probs = probs_new
            break
        probs = probs_new
        
        # 3. M-Step: Update Parameters [S2, unofficial]
        # Update mixing coefficients
        alphas = np.mean(probs, axis=0)
        
        # Update means and covariances
        for k in range(K):
            p_k = probs[:, k]
            sum_p = np.sum(p_k)
            if sum_p < 1e-10:
                continue
            means[k] = np.sum(p_k[:, np.newaxis] * volume, axis=0) / sum_p
            diff = volume - means[k]
            covs[k] = np.dot((diff * p_k[:, np.newaxis]).T, diff) / sum_p
            
    return probs, means, covs, alphas

def _initialize_gmm(volume, K):
    I, n = volume.shape
    # Random initialization within data bounds [G]
    means = np.random.rand(K, n) * (np.ptp(volume, axis=0) + 1e-8) + np.min(volume, axis=0)
    covs = [np.eye(n) for _ in range(K)]
    alphas = np.ones(K) / K
    return means, covs, alphas

def _compute_gmm_probs(volume, means, covs, alphas):
    I, n = volume.shape
    probs = np.zeros((I, K))
    for k in range(len(means)):
        diff = volume - means[k]
        L = np.linalg.cholesky(covs[k])
        y = np.linalg.solve(L, diff.T)
        dist = np.sum(y**2, axis=0)
        log_det = 2 * np.sum(np.log(np.diag(L)))
        log_pdf = -0.5 * (n * np.log(2 * np.pi) + log_det + dist)
        probs[:, k] = np.exp(log_pdf)
    # Normalize
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    return probs
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Standard EM GMM requires $O(T \cdot I \cdot K \cdot (n^3 + n))$ operations per iteration, where $T$ is the number of iterations [G].
*   **Memory Complexity:** Not given in the sources. Requires $O(I \cdot n + I \cdot K + K \cdot n^2)$ space for volume data, probabilities, weights, and parameters [G].
*   **Strengths:** Produces more homogeneous regions and is less sensitive to noise and partial volume effects compared to standard GMM [S2, unofficial]. Effective for soft segmentation of tissues in medical imaging [S1].
*   **Limitations:** Computationally more expensive than standard GMM due to neighborhood weight calculation [S1].
*   **When to use:** When classifying vectorial volumes (e.g., multi-phase CT, registered MRI) where spatial continuity is expected and noise/boundary misclassification is a concern [S1][S2, unofficial].
*   **When not to use:** For scalar volumes where standard GMM suffices, or when real-time performance is critical and neighborhood computation is too costly [S1].

## Background
The Neighborhood Weighted Gaussian Mixture Model was proposed to address the limitations of standard GMM in vectorial volume classification, specifically misclassification on boundaries and in inhomogeneous regions with noise [S1]. It was presented in previous work by the authors of [S1] [S1]. The method extends the standard GMM, which is typically used on scalar data, to vector data by using multivariate normal distributions [S2, unofficial]. It has been applied to medical imaging vectorial volumes for soft segmentation of tissues after 3D/3D registration [S1].

## Sources
[S1] A multivolume visualization method for spatially aligned volumes after 3D/3D image registration, https://doi.org/10.1016/j.irbm.2011.01.040, fetched 2026-10-26
[S2] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)

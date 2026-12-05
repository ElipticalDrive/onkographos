# Neighborhood Weighted Gaussian Mixture Model

Also called: Gaussian Mixture Model with Neighborhood Weighting, NW-GMM, Neighborhood-weighted GMM, Weighted Gaussian Mixture Model

## Overview
The Neighborhood Weighted Gaussian Mixture Model (NW-GMM) is a statistical classification method for vectorial volumes that integrates spatial neighborhood information into the Gaussian mixture model to solve misclassification on boundaries and inhomogeneous regions with noise [S1][S2, unofficial]. It extends the standard Gaussian Mixture Model (GMM) by weighting class probabilities with the probabilities of neighboring voxels, thereby enforcing spatial continuity [S1][S2, unofficial]. Unlike standard GMM, which relies solely on voxel intensity distributions and is susceptible to noise and partial volume effects, NW-GMM produces more homogeneous regions and is less sensitive to noise [S1][S2, unofficial]. It builds on [Gaussian Mixture Models](15189-gaussian-mixture-models.md) by modifying the probability estimation step within the Expectation-Maximization (EM) algorithm [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A vectorial volume composed of $I$ voxels $x_i$ ($i=1 \dots I$), where each voxel is an $n$-dimensional vector representing $n$ registered acquisitions [S1].
*   **Input:** $K$, the number of tissues or materials (classes) [S1].
*   **Input:** $N_i$, the chosen neighborhood set of voxels surrounding voxel $i$ [S2, unofficial].
*   **Output:** Class probabilities $p(k|x_i, \Theta)$ for each voxel $i$ and class $k=1 \dots K$ [S1].
*   **Output:** Model parameters $\Theta$ (means, covariances) and mixing coefficients [S1].

**Data Structures:**
*   **Vectorial Volume:** $I$ voxels, each storing an $n$-dimensional intensity vector [S1].
*   **Parameters $\Theta_k$:** For each class $k$, a mean vector $\mu_k$ of size $n$ and a covariance matrix $\Sigma_k$ of size $n \times n$ [S2, unofficial][G].
*   **Mixing Coefficients:** A vector $\alpha$ (denoted $\beta$ in [S1]) of size $K$, where $\sum_{k=1}^K \alpha_k = 1$ [S1][S2, unofficial].
*   **Probabilities:** A 2D array of size $I \times K$, storing $p(k|x_i, \Theta)$ for each voxel and class [S1].
*   **Neighborhood Weights:** A temporary 2D array of size $I \times K$, storing $W_{ik}$ for each voxel and class [S2, unofficial].

**Algorithm Steps:**
The method uses the Expectation-Maximization (EM) algorithm to estimate parameters and mixing coefficients, with a modified E-step that incorporates neighborhood weights [S1][S2, unofficial].

1.  Represent the registered multi-volume as a vectorial volume with $I$ voxels $x_i$, each an $n$-dimensional vector [S1].
2.  Assume each voxel is composed of $K$ component densities mixed with $K$ mixing coefficients [S1].
3.  Estimate parameters and mixing coefficients using maximum likelihood estimation [S1].
4.  Optimize using the Expectation-Maximization (EM) algorithm, integrating the neighborhood weight $W_{ik}$ into the iterative scheme [S1][S2, unofficial].
5.  Output class probabilities for each voxel [S1].

**Formulas:**
*   **Neighborhood Weight:** $W_{ik} = \sum_{n \in N_i} p(k|x_n, \Theta^{(t)})$, where $N_i$ is the neighborhood set for voxel $i$, and $p(k|x_n, \Theta^{(t)})$ is the class probability from the previous iteration [S2, unofficial].
*   **Weighted Posterior Probability:** $p(k|x_i, \Theta^{(t)}) = \frac{\alpha_k W_{ik} f_k(x_i | \Theta^{(t)})}{\sum_{j=1}^{K} \alpha_j W_{ij} f_j(x_i | \Theta^{(t)})}$, where $\alpha_k$ is the mixing coefficient, $f_k(x_i | \Theta^{(t)})$ is the multivariate Gaussian probability density function for class $k$ at voxel $x_i$, and $W_{ij}$ is the neighborhood weight for class $j$ at voxel $i$ [S2, unofficial]. (Note: The source denominator contains a typo $W_{ik}$; it is corrected here to $W_{ij}$ for mathematical consistency.)
*   **Component Density:** $f_k(x_i | \Theta^{(t)}) = \frac{1}{(2\pi)^{n/2} |\Sigma_k|^{1/2}} \exp\left(-\frac{1}{2} (x_i - \mu_k)^T \Sigma_k^{-1} (x_i - \mu_k)\right)$ [G].

**Parameters:**
*   $K$: Number of tissues/materials. Typical values depend on the medical imaging application (e.g., 3-10) [S1][S2, unofficial].
*   $n$: Dimensionality of the voxel vector, equal to the number of registered acquisitions [S1].
*   $N_i$: Neighborhood set. Not given in the sources.
*   $\epsilon$: Convergence threshold. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Boundary Misclassification:** Standard GMM fails here due to intensity mixing; NW-GMM addresses this by using neighbor probabilities [S1][S2, unofficial].
*   **Noise Sensitivity:** Standard GMM is sensitive to noise; NW-GMM is less sensitive due to spatial smoothing via neighborhood weights [S1][S2, unofficial].
*   **Partial Volume Effects:** NW-GMM handles these better than standard GMM [S2, unofficial].
*   **Empty Classes:** If a class has no voxels with significant probability, the M-step update for that class may fail (division by zero). A guard is needed [G].
*   **Covariance Singularity:** If a class has very few voxels or they are collinear, the covariance matrix may become singular. Regularization (adding a small value to the diagonal) is recommended [G].
*   **Neighborhood Boundary:** Voxels on the volume boundary have fewer neighbors. The neighborhood set $N_i$ must be defined to handle boundaries (e.g., by excluding out-of-bounds neighbors) [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def neighborhood_weighted_gmm(voxels, K, neighborhood_map, max_iter=100, tol=1e-4):
    """
    voxels: ndarray of shape (I, n), n-dimensional vectors per voxel
    K: int, number of classes
    neighborhood_map: list of lists, mapping voxel index to list of neighbor indices
    max_iter: int, maximum number of EM iterations
    tol: float, convergence tolerance
    """
    I, n = voxels.shape
    
    # Initialize parameters [G]
    indices = np.random.choice(I, K, replace=False)
    mu = voxels[indices].copy()
    Sigma = np.array([np.eye(n) for _ in range(K)])
    alpha = np.ones(K) / K
    
    # Initialize probabilities
    p = np.zeros((I, K))
    
    for t in range(max_iter):
        # --- E-step ---
        
        # 1. Calculate likelihoods f_k(x_i) for all voxels and classes
        likelihoods = np.zeros((I, K))
        for k in range(K):
            diff = voxels - mu[k]  # (I, n)
            inv_Sigma = np.linalg.inv(Sigma[k])
            temp = diff @ inv_Sigma  # (I, n)
            mahal = np.sum(temp * diff, axis=1)  # (I,)
            
            sign, log_det = np.linalg.slogdet(Sigma[k])
            norm_const = -0.5 * n * np.log(2 * np.pi) - 0.5 * log_det
            likelihoods[:, k] = np.exp(norm_const - 0.5 * mahal)
            
        # 2. Calculate neighborhood weights W_ik
        # W_ik = sum_{n in N_i} p(k|x_n, Theta_t)
        W = np.zeros((I, K))
        for i in range(I):
            neighbors = neighborhood_map[i]
            for k in range(K):
                # Guard for boundary neighbors [G]
                valid_neighbors = [n for n in neighbors if 0 <= n < I]
                if valid_neighbors:
                    W[i, k] = np.sum(p[valid_neighbors, k])
                else:
                    W[i, k] = 0.0
                
        # 3. Calculate weighted posterior probabilities p(k|x_i, Theta_t)
        # p(k|x_i) = (alpha_k * W_ik * f_k(x_i)) / sum_j (alpha_j * W_ij * f_j(x_i))
        numerator = alpha * W * likelihoods  # (I, K)
        denominator = np.sum(numerator, axis=1, keepdims=True)  # (I, 1)
        
        # Avoid division by zero
        denominator = np.maximum(denominator, 1e-10)
        
        p_new = numerator / denominator  # (I, K)
        
        # Check convergence
        if np.max(np.abs(p_new - p)) < tol:
            p = p_new
            break
        p = p_new
        
        # --- M-step ---
        # Update parameters based on previous probabilities [S2, unofficial]
        # Standard GMM M-step formulas apply [G]
        
        # Update mixing coefficients
        alpha = np.mean(p, axis=0)
        
        # Update means and covariances
        for k in range(K):
            N_k = np.sum(p[:, k])
            if N_k < 1e-10:
                continue  # Guard for empty class [G]
            
            # Update mean
            mu[k] = np.sum(p[:, k, np.newaxis] * voxels, axis=0) / N_k
            
            # Update covariance
            diff = voxels - mu[k]  # (I, n)
            weighted_diff = diff * p[:, k, np.newaxis]  # (I, n)
            Sigma[k] = (weighted_diff.T @ diff) / N_k
            
            # Regularization for covariance singularity [G]
            Sigma[k] += np.eye(n) * 1e-6
            
    return p, mu, Sigma, alpha
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** Not given in the sources. [G]
*   **Scaling:** Not given in the sources. [G]
*   **Strengths:** Less sensitive to noise and partial volume effects than standard GMM. Produces more homogeneous regions. Handles vectorial data [S1][S2, unofficial].
*   **Limitations:** More computationally expensive than standard GMM due to neighborhood weight calculation. Requires defining a neighborhood [S1][S2, unofficial].
*   **When to Use:** Medical imaging vectorial volumes for soft segmentation of tissues after 3D/3D registration, especially when noise and boundary misclassification are concerns [S1][S2, unofficial].
*   **When Not to Use:** Not given in the sources. [G]

## Background
The Neighborhood Weighted Gaussian Mixture Model was proposed to address the limitations of standard GMM in classifying vectorial volumes, specifically misclassification on boundaries and sensitivity to noise [S1][S2, unofficial]. It was presented in a previous paper [14] by the authors of [S1] and [S2, unofficial]. The method integrates neighborhood information into the EM algorithm by weighting class probabilities with the probabilities of neighboring voxels, based on the hypothesis that tissues are continuous [S2, unofficial]. It is applied to medical imaging vectorial volumes for soft segmentation of tissues after 3D/3D registration [S1][S2, unofficial].

## Sources
[S1] A multivolume visualization method for spatially aligned volumes after 3D/3D image registration, https://doi.org/10.1016/j.irbm.2011.01.040, fetched 2026-10-26
[S2] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)

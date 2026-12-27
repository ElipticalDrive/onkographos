# Weighted Prior Based Reconstruction

Also called: Tomographic Reconstruction to Detect New Structures, Weighted Prior

## Overview
Weighted Prior Based Reconstruction is a tomographic reconstruction method that uses spatially varying weights to moderate the local influence of prior templates, allowing for the detection and accurate reconstruction of new structures in longitudinal scans while suppressing prior dominance in unchanged regions [S1, unofficial]. Unlike existing prior-based methods that impose an inflexible constant weight, this method computes regional weights that temper the role of priors, preventing the suppression of new features in the test object [S1, unofficial].

## How it works
**Inputs:**
*   $y$: Measured tomographic projections of the test volume.
*   $\{Q_i\}_{i=1}^L$: A set of $L$ high-quality prior template volumes.
*   $\Phi$: Matrix modelling the measurement geometry (forward projection operator).
*   $\Psi$: Basis in which data is assumed to be sparse.
*   $\lambda_1, \lambda_2$: Tunable weights for sparsity and prior terms.
*   $k$: Scaling constant for the weight function.
*   $M$: Number of reconstruction algorithms to use for pilot reconstructions.

**Outputs:**
*   $x$: The reconstructed volume.
*   $W$: Spatially varying weight matrix.

**Data Structures:**
*   $x$: 3D volume array.
*   $W$: 3D volume array of same dimensions as $x$, containing scalar weights.
*   $\theta$: Sparse coefficient vector such that $x = \Psi \theta$.
*   $\alpha$: Eigen-coefficient vector for the prior subspace.
*   $\mu$: Mean vector of the template set.
*   $V_i$: $i$-th principal component (eigenvector) of the template set.

**Formulas:**
The reconstruction minimizes the energy function [S1, unofficial]:
$$ E(\theta, \alpha) = \|\Phi x - y\|_2^2 + \lambda_1 \|\theta\|_1 + \lambda_2 \|W (x - (\mu + \sum_i \alpha_i V_i))\|_2^2 $$
where $x = \Psi \theta$ [S1, unofficial]. The unknowns $\theta$ and $\alpha$ are solved via alternate minimization [S1, unofficial]. $\theta$ is solved using a basis pursuit Compressed Sensing (CS) solver [S1, unofficial].

**Algorithm Steps:**

1.  **Preliminary Test Reconstruction:** Perform a preliminary reconstruction $X_{\text{fdk}}$ of the test volume using the Feldkamp-Davis-Kress (FDK) algorithm on the measured projections $y$ [S1, unofficial].
2.  **Compute Low-Quality Template Volumes:** 
    (a) For each template $Q_i$ ($i=1 \dots L$), generate simulated measurements $y_{Qi}$ using the exact same projection views and imaging geometry as the test measurements $y$ [S1, unofficial]. 
    (b) Perform preliminary FDK reconstructions of each template $Q_i$ from its simulated measurements $y_{Qi}$ [S1, unofficial]. Let this set be denoted by $\{Y_i^{\text{fdk}}\}_{i=1}^L$ [S1, unofficial].
3.  **Build Primary Eigenspace:** Build an eigenspace $E_{\text{low}}^{\text{fdk}}$ from the set $\{Y_i^{\text{fdk}}\}_{i=1}^L$ [S1, unofficial]. Let $P^{\text{fdk}}$ denote the projection of $X_{\text{fdk}}$ onto $E_{\text{low}}^{\text{fdk}}$ [S1, unofficial].
4.  **Multi-Method Pilot Reconstructions:** 
    (a) Perform pilot reconstructions of the test volume using $M$ different reconstruction algorithms [S1, unofficial]. Let this set be denoted as $\{X_j\}_{j=1}^M$, where $X_1 = X_{\text{fdk}}$ [S1, unofficial]. 
    (b) For each template $Q_i$ and each reconstruction algorithm $j$ ($j=1 \dots M$), perform a reconstruction of $Q_i$ using the simulated measurements $y_{Qi}$ [S1, unofficial]. Let this set be denoted by $\{Y_{ij}\}_{j=1}^M$ for each $i$, where $Y_{i1} = Y_i^{\text{fdk}}$ [S1, unofficial]. 
    (c) For each reconstruction algorithm $j$, build an eigenspace $E_{\text{low}}^j$ from the set of reconstructed templates $\{Y_{1j}, Y_{2j}, \dots, Y_{Lj}\}$ [S1, unofficial]. 
    (d) For each algorithm $j$, project the pilot test reconstruction $X_j$ onto $E_{\text{low}}^j$ [S1, unofficial]. Let this projection be denoted by $P^j$ [S1, unofficial].
5.  **Compute Discrepancy:** To remove reconstruction-method-dependent false positives, compute the minimum absolute difference across all methods for each voxel $(x, y, z)$ [S1, unofficial]:
    $$ D(x, y, z) = \min_j |X_j(x, y, z) - P^j(x, y, z)| $$
6.  **Compute Weight Matrix:** Calculate the weight $W(x, y, z)$ for each voxel coordinate using the discrepancy $D(x, y, z)$ [S1, unofficial]:
    $$ W(x, y, z) = (1 + k \cdot D(x, y, z))^{-1} $$
    In regions of change in test data, we want lower weights for the prior when compared to regions that are similar to the prior [S1, unofficial].
7.  **Final Reconstruction:** Solve the optimization problem $E(\theta, \alpha)$ using the computed weight matrix $W$ to obtain the final volume $x$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.linalg import svd

def weighted_prior_reconstruction(y, templates_Q, Phi, Psi, lambda1, lambda2, k, M_methods):
    """
    y: measured projections of test volume (1D array)
    templates_Q: list of L template volumes (3D arrays)
    Phi: forward projection matrix
    Psi: sparsity basis matrix
    lambda1, lambda2: regularization weights
    k: weight scaling constant
    M_methods: list of M reconstruction functions, M_methods[0] is FDK
    """
    L = len(templates_Q)
    M = len(M_methods)
    
    # Step 1: Preliminary test reconstruction using FDK
    X_fdk = M_methods[0](y)
    
    # Step 2: Compute low-quality template volumes using FDK
    Y_fdk_list = []
    for Q_i in templates_Q:
        y_Qi = Phi @ Q_i.flatten()
        Y_i_fdk = M_methods[0](y_Qi)
        Y_fdk_list.append(Y_i_fdk)
        
    # Step 3: Build eigenspace from low-quality templates
    Y_fdk_matrix = np.array([Y.flatten() for Y in Y_fdk_list])
    Y_fdk_mean = np.mean(Y_fdk_matrix, axis=0)
    Y_fdk_centered = Y_fdk_matrix - Y_fdk_mean
    _, _, Vt = svd(Y_fdk_centered, full_matrices=False)
    E_low_fdk = Vt.T  # Columns are eigenvectors
    
    X_fdk_flat = X_fdk.flatten()
    X_fdk_centered = X_fdk_flat - Y_fdk_mean
    P_fdk_flat = E_low_fdk @ (E_low_fdk.T @ X_fdk_centered)
    P_fdk = P_fdk_flat.reshape(X_fdk.shape)
    
    # Step 4: Multi-method pilot reconstructions
    X_pilots = [X_fdk]
    P_pilots = [P_fdk]
    
    for j in range(1, M):
        recon_func = M_methods[j]
        # 4a: Reconstruct test volume
        X_j = recon_func(y)
        X_pilots.append(X_j)
        
        # 4b: Reconstruct templates
        Y_pilots_j = []
        for Q_i in templates_Q:
            y_Qi = Phi @ Q_i.flatten()
            Y_ij = recon_func(y_Qi)
            Y_pilots_j.append(Y_ij)
            
        # 4c: Build eigenspace for method j
        Y_pilots_j_matrix = np.array([Y.flatten() for Y in Y_pilots_j])
        Y_pilots_j_mean = np.mean(Y_pilots_j_matrix, axis=0)
        Y_pilots_j_centered = Y_pilots_j_matrix - Y_pilots_j_mean
        _, _, Vt_j = svd(Y_pilots_j_centered, full_matrices=False)
        E_low_j = Vt_j.T
        
        # 4d: Project X_j onto eigenspace j
        X_j_flat = X_j.flatten()
        X_j_centered = X_j_flat - Y_pilots_j_mean
        P_j_flat = E_low_j @ (E_low_j.T @ X_j_centered)
        P_j = P_j_flat.reshape(X_j.shape)
        P_pilots.append(P_j)
        
    # Step 5: Compute discrepancy
    discrepancy = np.full(X_fdk.shape, np.inf)
    for j in range(M):
        diff = np.abs(X_pilots[j] - P_pilots[j])
        discrepancy = np.minimum(discrepancy, diff)
        
    # Step 6: Compute weight matrix
    W = 1.0 / (1.0 + k * discrepancy)
    
    # Step 7: Final Reconstruction
    # The sources do not specify the exact alternate minimization loop or solver details.
    # A standard implementation would alternate:
    #   1. Fix alpha, solve for theta via basis pursuit (L1 minimization)
    #   2. Fix theta, solve for alpha via least squares
    # until convergence, then reconstruct x = Psi @ theta.
    return W
```

**Edge Cases and Pitfalls:**
*   **Alignment:** If alignment is not present between scans, all template volumes must be pre-aligned before computing the eigenspace, and the test volume must be registered to the templates after its preliminary pilot reconstruction [S1, unofficial].
*   **False Positives:** The use of multiple reconstruction methods and taking the minimum difference helps remove reconstruction-method-dependent false positives [S1, unofficial].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Validated on synthetic and real volume data, specifically biological specimens in longitudinal studies (Potato dataset with 5% projection views, Okra dataset with 10% projection views) [S1, unofficial].
*   **Strengths:** Significantly improves overall quality of reconstructed data while minimizing the impact of priors on regions containing new information [S1, unofficial].
*   **Limitations:** Requires a set of high-quality prior templates. Not given in the sources.

## Background
*   **Origin:** The method was introduced in "Learning from past scans: Tomographic reconstruction to detect new structures" [S1, unofficial].
*   **History:** Prior-based methods using eigenspaces were shown to better accommodate variation in the match of a test volume to a set of templates [S1, unofficial]. However, global priors impose inflexible constant weights, leading to suppression of new features in longitudinal studies [S1, unofficial]. This method addresses that limitation by computing regional weights [S1, unofficial].
*   **Usage:** Longitudinal studies where the same object is scanned multiple times to monitor for small changes over time [S1, unofficial].

## Sources
[S1] Learning from past scans: Tomographic reconstruction to detect new structures, https://arxiv.org/abs/1812.10998v1, fetched 2026-10-26 (unofficial)

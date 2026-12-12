# AdaBoost Volume Classification

Also called: ECOC-AdaBoost Volume Classification, GPU-Parallelized AdaBoost Volume Classification, Intelligent Interactive Volume Classification

## Overview
AdaBoost Volume Classification is an interactive, supervised framework for segmenting multiple regions of interest in volume data on demand without preprocessing or prior segmentation [S1, unofficial]. It solves the problem of real-time, multi-class volume segmentation by combining Error Correcting Output Codes (ECOC) with Discrete AdaBoost classifiers, trained on user-labeled samples and applied to the entire volume [S1, unofficial]. It differs from graph-based methods like Graph Cuts or Random Walker by avoiding complex optimization procedures and neighborhood segmentation dependencies, making it suitable for real-time applications and handling thinned or complex structures more effectively [S1, unofficial].

## How it works
The method operates in three stages: Visualization (user labeling), Training (ECOC-AdaBoost), and Testing (classification and rendering) [S1, unofficial].

**Inputs and Outputs**
*   **Input:** A voxel volume $V^M$ of size $dim_x \times dim_y \times dim_z$. A set of $k$ training samples $\mathcal{T} = \{(\boldsymbol{\rho}_i, l(\boldsymbol{\rho}_i))\}_{i=1}^k$, where each sample consists of a feature vector $\boldsymbol{\rho}_i$ and a user-defined label $l(\boldsymbol{\rho}_i)$ [S1, unofficial].
*   **Output:** A classification map assigning each voxel to one of $N$ classes, driving the transfer function for rendering [S1, unofficial].

**Data Structures**
1.  **Feature Vector ($\boldsymbol{\rho}$):** An 8-dimensional vector for each voxel [S1, unofficial]:
    $$ \boldsymbol{\rho} = [x, y, z, d, g_x, g_y, g_z, |\mathbf{g}|] $$
    Where $x,y,z$ are spatial coordinates, $d$ is density/intensity, $g_x, g_y, g_z$ are gradient components, and $|\mathbf{g}|$ is gradient magnitude [S1, unofficial].
2.  **Look-Up Table (LUT) ($L$):** A matrix of size $3 \times (|\boldsymbol{\rho}| \times W_c)$ used to store weak classifiers for GPU parallelization [S1, unofficial].
    *   $|\boldsymbol{\rho}| = 8$ (feature dimensionality) [S1, unofficial].
    *   $W_c = \frac{N(N-1)}{2}$ (number of weak classifiers in one-versus-one ECOC design for $N$ classes) [S1, unofficial].
    *   **Row 1:** Stores weights $c_m$ for weak classifiers [S1, unofficial]. Position $i$ stores the weight for feature $\text{mod}(i, |\boldsymbol{\rho}|)$ [S1, unofficial]. The next weight for the same feature is at $i + |\boldsymbol{\rho}|$ [S1, unofficial]. Positions for features not considered by a specific stump are zero [S1, unofficial].
    *   **Row 2:** Stores polarity $P_m$ for each weak classifier [S1, unofficial].
    *   **Row 3:** Stores threshold $T_m$ for each weak classifier [S1, unofficial].

**Algorithm Steps**
1.  **ECOC Design:** For $N$ classes, generate $\frac{N(N-1)}{2}$ binary dichotomizers (one-versus-one coding design) [S1, unofficial].
2.  **Training (Discrete AdaBoost):** For each dichotomizer, train a weak classifier using Algorithm 1 [S1, unofficial].
3.  **LUT Construction:** Populate $L$ with the parameters ($c_m, P_m, T_m$) of the trained weak classifiers [S1, unofficial].
4.  **Testing:** Apply the LUT to all voxels in the volume using Algorithm 2 to compute the final decision [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def adaboost_train(training_samples, num_iterations):
    """
    Trains a Discrete AdaBoost classifier for a single binary problem.
    training_samples: List of tuples (feature_vector, label), where label is +1 or -1.
    num_iterations: M, the number of weak classifiers.
    Returns: List of tuples (c_m, P_m, T_m, feature_index) for each weak classifier.
    """
    k = len(training_samples)
    weights = [1.0 / k] * k
    weak_classifiers = []

    for m in range(num_iterations):
        best_err = float('inf')
        best_params = None

        for feat_idx in range(8):
            feat_vals = [s[0][feat_idx] for s in training_samples]
            labels = [s[1] for s in training_samples]
            unique_vals = sorted(set(feat_vals))

            for i in range(len(unique_vals) - 1):
                threshold = (unique_vals[i] + unique_vals[i+1]) / 2.0
                for polarity in [1, -1]:
                    err = sum(weights[j] for j in range(k) if (polarity * feat_vals[j] < polarity * threshold) != (labels[j] == 1))
                    if err < best_err:
                        best_err = err
                        best_params = (feat_idx, threshold, polarity)

        feat_idx, threshold, polarity = best_params
        weak_classifiers.append((feat_idx, threshold, polarity))

        err_m = sum(weights[j] for j in range(k) if (polarity * training_samples[j][0][feat_idx] < polarity * threshold) != (training_samples[j][1] == 1))
        c_m = math.log((1.0 - err_m) / err_m) if 0 < err_m < 1.0 else (float('inf') if err_m == 0 else float('-inf'))

        for j in range(k):
            pred = polarity if (polarity * training_samples[j][0][feat_idx] < polarity * threshold) else -polarity
            if pred != training_samples[j][1]:
                weights[j] *= math.exp(c_m)
        weights = [w / sum(weights) for w in weights]

    return weak_classifiers

def build_lut(all_weak_classifiers, num_features, num_dichotomizers):
    """
    Builds the Look-Up Table L for GPU parallelization.
    all_weak_classifiers: List of lists, where each inner list contains weak classifiers for one dichotomizer.
    num_features: 8
    num_dichotomizers: W_c
    Returns: 3D array L of size (3, num_features, num_dichotomizers)
    """
    L = [[[0.0] * num_dichotomizers for _ in range(num_features)] for _ in range(3)]
    for d_idx, classifiers in enumerate(all_weak_classifiers):
        for m_idx, (feat_idx, threshold, polarity) in enumerate(classifiers):
            # c_m is computed during training; stored here for LUT population
            c_m = 1.0 # [G] Placeholder for c_m returned from adaboost_train
            L[0][feat_idx][d_idx] = c_m
            L[1][feat_idx][d_idx] = polarity
            L[2][feat_idx][d_idx] = threshold
    return L

def adaboost_test_lut(voxel_features, L, num_dichotomizers, num_features):
    """
    Tests a voxel using the LUT for a single dichotomizer.
    voxel_features: 8-dim feature vector.
    L: LUT for this dichotomizer, size (3, num_features, M).
    Returns: +1 or -1.
    """
    F = 0.0
    for d_idx in range(num_dichotomizers):
        for m_idx in range(num_dichotomizers):
            # Access LUT using the source's mod indexing rule for flat rows
            # Row 0 stores weights, Row 1 polarity, Row 2 threshold
            # The source specifies: Position i corresponds to feature mod(i, |ρ|)
            # We flatten the row for direct indexing:
            row_weights = [L[0][f][d] for f in range(num_features) for d in range(num_dichotomizers)]
            row_polarity = [L[1][f][d] for f in range(num_features) for d in range(num_dichotomizers)]
            row_threshold = [L[2][f][d] for f in range(num_features) for d in range(num_dichotomizers)]
            
            c_m = row_weights[m_idx]
            P_m = row_polarity[m_idx]
            T_m = row_threshold[m_idx]
            
            # Apply decision stump: F(ρ) = F(ρ) + cm * (Pm * ρm < Pm * Tm)
            F += c_m * (P_m * voxel_features[0] < P_m * T_m)
    return 1 if F >= 0 else -1
```

## Operating characteristics
Not given in the sources.

## Background
The method was introduced by S. Grau, A. Puig, S. Escalera, and M. Salamó in a 2013 Eurographics short paper [S1, unofficial]. It is used in an interactive volume visualization interface where users paint voxels on 2D slices to label samples, which are then classified and rendered in 3D [S1, unofficial].

## Sources
[S1] Intelligent Interactive Volume Classification, https://doi.org/10.2312/pe.pg.pg2013short.023-028, fetched 2026-10-26 (unofficial)

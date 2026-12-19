# AdaBoost Volume Classification
Also called: ECOC-AdaBoost Volume Classification, GPU-Parallelized AdaBoost Volume Classification, Intelligent Interactive Volume Classification

## Overview
An interactive framework for classifying multiple regions of interest in volume data on demand without preprocessing or previous segmentation [S1, unofficial]. It differs from graph cuts or random walker methods by avoiding complex optimization procedures and segmentation dependencies among neighboring voxels, making it suitable for real-time applications and handling thinned or complex structures better [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A voxel model $V^M$ of size $dim_x \times dim_y \times dim_z$ [S1, unofficial]. A set of $k$ training samples labeled by the user on 2D slices, where each sample consists of a feature vector $\rho$ and a ground truth label $l(\rho)$ [S1, unofficial].
*   **Output:** A multi-class label for every voxel in the volume, applied during rendering [S1, unofficial].

**Data Structures**
*   **Feature Vector ($\rho$):** An 8-dimensional vector for each voxel containing: $[x, y, z, d, g_x, g_y, g_z, |g|]$ [S1, unofficial].
    *   $x, y, z$: Spatial coordinates.
    *   $d$: Density value.
    *   $g_x, g_y, g_z$: Gradient components.
    *   $|g|$: Gradient magnitude.
*   **Look Up Table (LUT) ($L$):** A matrix of size $3 \times (|\rho| \times W_c)$ used to store trained weak classifiers for GPU parallelization [S1, unofficial].
    *   $|\rho| = 8$ (feature dimensionality) [S1, unofficial].
    *   $W_c$: Number of weak classifiers per dichotomizer [S1, unofficial]. In a one-versus-one Error Correcting Output Codes (ECOC) design, the number of binary dichotomizers is $N(N-1)/2$, where $N$ is the number of distinct labels [S1, unofficial].
    *   **Row 1:** Stores weight values $c_m$ for weak classifiers [S1, unofficial]. Position $i$ stores the weight for feature $s = \text{mod}(i, |\rho|)$ [S1, unofficial]. The next weight for the same feature is at $i + |\rho|$ [S1, unofficial].
    *   **Row 2:** Stores polarity $P_m$ for each weak classifier [S1, unofficial].
    *   **Row 3:** Stores threshold $T_m$ for each weak classifier [S1, unofficial].
    *   Rows 2 and 3 correspond to the Decision Stump parameters for the feature index used by that stump [S1, unofficial].
    *   Positions for features not considered by a specific stump are set to zero [S1, unofficial].

**Algorithm Steps**
The method operates in three stages: Visualize, Training, and Testing [S1, unofficial].
1.  **Visualize:** The user paints/labels samples directly on 2D slices of the volume to create the training set $T$ [S1, unofficial].
2.  **Training:** The system trains binary classifiers using Discrete AdaBoost within an ECOC framework [S1, unofficial].
3.  **Testing:** The trained classifiers are applied to all unlabeled voxels to produce multi-class labels [S1, unofficial].

**Formulas**
*   Final prediction: $\text{sign}(F(\rho))$ where $F(\rho) = \sum_{m=1}^{M} c_m f_m(\rho)$ [S1, unofficial].
*   Classifier weight: $c_m = \log((1 - err_m) / err_m)$ [S1, unofficial].
*   Error rate: $err_m = E_w[1(l(\rho) \neq f_m(\rho))]$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def train_adaboost(stumps_count, training_data, labels):
    """
    Trains a Discrete AdaBoost binary classifier.
    training_data: list of feature vectors rho (length k)
    labels: list of binary labels (-1 or 1)
    stumps_count: M, number of weak classifiers
    Returns: list of stump dicts and the LUT matrix L
    """
    k = len(training_data)
    weights = [1.0 / k] * k
    trained_stumps = []

    for m in range(stumps_count):
        # Fit decision stump fm(rho) in {-1, 1}
        best_err = float('inf')
        best_stump = None
        for feat_idx in range(8):
            thresholds = sorted(set(rho[feat_idx] for rho in training_data))
            for threshold in thresholds:
                for polarity in [1, -1]:
                    err = 0.0
                    for i in range(k):
                        pred = polarity * (1 if training_data[i][feat_idx] < threshold else 0)
                        if pred != labels[i]:
                            err += weights[i]
                    if err < best_err:
                        best_err = err
                        best_stump = (feat_idx, threshold, polarity)

        feat_idx, threshold, polarity = best_stump
        err_m = best_err
        c_m = math.log((1.0 - err_m) / err_m) if 0 < err_m < 1 else 0.0

        trained_stumps.append({
            'feat_idx': feat_idx,
            'threshold': threshold,
            'polarity': polarity,
            'weight': c_m
        })

        # Update weights
        for i in range(k):
            pred = polarity * (1 if training_data[i][feat_idx] < threshold else 0)
            if pred != labels[i]:
                weights[i] *= math.exp(c_m)
        sum_w = sum(weights)
        weights = [w / sum_w for w in weights]

    # Construct LUT as per source: size 3 x (8 x M)
    # Row 0: weights, Row 1: polarities, Row 2: thresholds
    M = stumps_count
    L = [[0.0] * (8 * M) for _ in range(3)]
    used_slots = [0] * 8  # Tracks next available slot index per feature

    for m in range(M):
        stump = trained_stumps[m]
        feat_idx = stump['feat_idx']
        # Find slot i such that i % 8 == feat_idx
        col = used_slots[feat_idx]
        used_slots[feat_idx] += 8  # Next slot for this feature is at i + |rho|

        L[0][col] = stump['weight']
        L[1][col] = stump['polarity']
        L[2][col] = stump['threshold']

    return trained_stumps, L

def test_adaboost(stumps, L, stump_to_col, rho):
    """
    Classifies a single voxel using the trained LUT.
    stumps: list of trained stump dicts
    L: LUT matrix
    stump_to_col: list mapping stump index m to column index in L
    rho: feature vector for a voxel
    Returns: binary prediction (-1 or 1)
    """
    F = 0.0
    for m, col in enumerate(stump_to_col):
        c_m = L[0][col]
        P_m = L[1][col]
        T_m = L[2][col]
        rho_m = rho[stumps[m]['feat_idx']]
        decision = 1 if (P_m * rho_m < P_m * T_m) else 0
        F += c_m * decision
    return 1 if F > 0 else (-1 if F < 0 else 0)
```

**Parameters**
*   **$M$ (Number of weak classifiers):** Not given in the sources. [G] Typical values range from 10 to 100 depending on complexity.
*   **$N$ (Number of labels):** Determines the number of binary dichotomizers in the ECOC one-versus-one design as $N(N-1)/2$ [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Feature Indexing in LUT:** The first row of $L$ stores weights for features $s \in [1..8]$ [S1, unofficial]. Position $i$ in row 1 corresponds to feature $\text{mod}(i, |\rho|)$ [S1, unofficial]. The next weight for the same feature is at $i + |\rho|$ [S1, unofficial].
*   **Zero Positions:** Positions in the LUT corresponding to features not considered by a specific stump are set to zero [S1, unofficial].
*   **Error Handling:** If $\text{err}_m = 0$ or $1$, $\log$ is undefined [S1, unofficial]. [G] Standard practice is to stop training or assign a default weight to avoid numerical instability.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G] Standard Discrete AdaBoost training is $O(M \cdot k \cdot |\rho|)$ per dichotomizer; testing is $O(M)$ per voxel.
*   **Memory Complexity:** The LUT requires $3 \times |\rho| \times W_c$ storage [S1, unofficial]. For $N$ classes, $W_c = N(N-1)/2$ dichotomizers are trained.
*   **Performance:** Parallelized on GPU for rapid interaction [S1, unofficial].
*   **Strengths:** No preprocessing required; handles thinned/complex structures better than probabilistic segmentation; suitable for real-time applications [S1, unofficial].
*   **Limitations:** Requires user interaction to label samples; performance depends on the quality of the training samples [S1, unofficial].

## Background
Originated from the work of S. Grau, A. Puig, S. Escalera, and M. Salamó at the Universitat Politècnica de Catalunya, Universitat de Barcelona, and Centre de Visió per Computador, Universitat Autònoma de Barcelona [S1, unofficial]. Published in 2013 [S1, unofficial]. It extends previous work on probabilistic segmentation and supervised methods [S1, unofficial].

## Sources
[S1] Intelligent Interactive Volume Classification, https://doi.org/10.2312/pe.pg.pg2013short.023-028, fetched 2026-10-26 (unofficial)

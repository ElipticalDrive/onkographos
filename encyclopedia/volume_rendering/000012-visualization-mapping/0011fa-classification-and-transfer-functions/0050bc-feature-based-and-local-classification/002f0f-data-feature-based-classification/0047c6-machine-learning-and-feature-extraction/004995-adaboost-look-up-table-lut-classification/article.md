# AdaBoost Look Up Table (LUT) Classification

Also called: Discrete AdaBoost with ECOC, Voxel-based AdaBoost Classification

## Overview
A classification method for volume data that uses a Look Up Table (LUT) to store trained AdaBoost weak classifiers (decision stumps) for rapid testing [S1, unofficial]. It maps voxel features to class labels using an Error Correcting Output Codes (ECOC) framework to handle multi-class problems via binary dichotomizers [S1, unofficial]. It sets itself apart from standard AdaBoost Volume Classification by pre-computing weak classifier parameters into a static LUT structure, enabling real-time GPU inference during the testing phase [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A set of $N$ classes (volume structures/regions) and a training dataset $T$ consisting of labeled voxel samples $(\boldsymbol{\rho}, l(\boldsymbol{\rho}))$, where $\boldsymbol{\rho}$ is the feature vector and $l(\boldsymbol{\rho})$ is the user-defined label [S1, unofficial].
*   **Output:** A trained Look Up Table $L$ containing parameters for $n$ binary dichotomizers, and a classification map for the entire volume [S1, unofficial].

**Data Structures**
The core data structure is the Look Up Table $L$, which stores the parameters for the weak classifiers [S1, unofficial]. The layout is defined as follows [S1, unofficial]:
*   **Row 1:** Contains 8 values representing the sample features $\rho_s$ for $s \in [1..8]$ [S1, unofficial].
*   **Row 2:** Contains polarity values ($p_j$) for the weak classifiers [S1, unofficial].
*   **Row 3:** Contains threshold values ($t_j$) for the weak classifiers [S1, unofficial].

The feature vector $\boldsymbol{\rho}$ for each voxel consists of 8 features [S1, unofficial]:
1.  $x$ coordinate
2.  $y$ coordinate
3.  $z$ coordinate
4.  Gradient component $g_x$
5.  Gradient component $g_y$
6.  Gradient component $g_z$
7.  Gradient magnitude $|\mathbf{g}|$
8.  Density value $v$

**Algorithm Steps**
1.  **Define Classes:** Define $N$ classes representing the volume structures to be segmented [S1, unofficial].
2.  **ECOC Design:** Form $n$ different bi-partitions (groups of classes) to create $n$ binary problems (dichotomizers) using a One-Versus-One ECOC design [S1, unofficial].
3.  **Parallel Training Setup:** Initialize parallel threads, one for each dichotomizer $h_i$ [S1, unofficial]. Since the training of individual dichotomizers is data-independent and has no write-memory conflicts, they are computed in parallel [S1, unofficial].
4.  **Train Dichotomizers (Serial within Thread):** For each dichotomizer $h_i$, perform sequential AdaBoost training using Decision Stumps as weak classifiers [S1, unofficial].
    *   Let $M$ be the number of iterations/stumps (typically 30) [S1, unofficial].
    *   Let $|T|$ be the cardinality of the training dataset $T$ [S1, unofficial].
    *   The total cost of sequential training for one dichotomizer is $O(|T| \times M)$ [S1, unofficial].
    *   At each iteration, a new weak classifier $w_i$ is calculated based on previously computed weak classifiers, creating dependencies that prevent parallelization within the single dichotomizer's training loop [S1, unofficial].
5.  **Construct LUT:** For each trained weak classifier (decision stump) in each dichotomizer, store the relevant feature index, polarity, and threshold in the LUT $L$ [S1, unofficial].
    *   Row 1 of $L$ codifies the 8 sample features $\rho_s$ [S1, unofficial].
    *   Rows 2 and 3 of $L$ codify the polarity and threshold for each feature position corresponding to the trained weak classifiers [S1, unofficial].
6.  **Inference (Testing):** Apply the LUT to the entire volume [S1, unofficial]. For each voxel, extract its feature vector $\boldsymbol{\rho}$ [S1, unofficial]. Use the LUT to evaluate the $n$ binary dichotomizers [S1, unofficial]. Combine the binary outputs using the ECOC decoding scheme to determine the final class label [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants
NUM_FEATURES = 8
NUM_STUMPS = 30
FEATURE_NAMES = ['x', 'y', 'z', 'gx', 'gy', 'gz', 'mag_g', 'v']

def extract_features(voxel):
    """[G] Standard feature extraction for volume voxels."""
    return [voxel.pos.x, voxel.pos.y, voxel.pos.z,
            voxel.grad.x, voxel.grad.y, voxel.grad.z,
            voxel.grad.magnitude, voxel.density]

def decode_ecoc(binary_votes, codebook):
    """[G] Standard ECOC decoding via minimum Hamming distance."""
    best_label = None
    min_dist = float('inf')
    for label, code in codebook.items():
        dist = sum(1 for v, c in zip(binary_votes, code) if v != c)
        if dist < min_dist:
            min_dist = dist
            best_label = label
    return best_label

def train_dichotomizer(training_data, num_classes):
    """Trains a single binary dichotomizer using AdaBoost with Decision Stumps."""
    weights = [1.0 / len(training_data)] * len(training_data)
    row1 = [] # Feature indices
    row2 = [] # Polarities
    row3 = [] # Thresholds

    for m in range(NUM_STUMPS):
        best_error = float('inf')
        best_stump = None

        for f_idx in range(NUM_FEATURES):
            values = [sample.features[f_idx] for sample in training_data]
            sorted_vals = sorted(set(values))
            for i in range(len(sorted_vals) - 1):
                threshold = (sorted_vals[i] + sorted_vals[i+1]) / 2.0
                error = sum(weights[j] for j, sample in enumerate(training_data)
                            if (values[j] <= threshold) != sample.label)
                if error < best_error:
                    best_error = error
                    best_stump = {'f_idx': f_idx, 'threshold': threshold, 'polarity': 1}

        # [G] Standard AdaBoost weight update
        alpha = 0.5 * math.log((1 - best_error) / best_error) if best_error < 0.5 else 0
        for j, sample in enumerate(training_data):
            pred = 1 if sample.features[best_stump['f_idx']] <= best_stump['threshold'] else -1
            weights[j] *= math.exp(-alpha * sample.label * pred)
        total_w = sum(weights)
        weights = [w / total_w for w in weights]

        row1.append(best_stump['f_idx'])
        row2.append(best_stump['polarity'])
        row3.append(best_stump['threshold'])

    return [row1, row2, row3]

def classify_volume(volume_data, luts, codebook):
    """Classifies all voxels using trained LUTs."""
    classification_map = []
    for voxel in volume_data:
        rho = extract_features(voxel)
        binary_votes = []
        for lut in luts:
            vote = 0
            for i in range(NUM_STUMPS):
                f_idx, polarity, threshold = lut[0][i], lut[1][i], lut[2][i]
                pred = 1 if rho[f_idx] <= threshold else -1
                vote += polarity * pred
            binary_votes.append(1 if vote > 0 else -1)
        classification_map.append(decode_ecoc(binary_votes, codebook))
    return classification_map
```

**Parameters**
*   **Features per voxel:** 8 features ($x, y, z, g_x, g_y, g_z, |\mathbf{g}|, v$) [S1, unofficial].
*   **Weak Classifier Type:** Decision Stumps [S1, unofficial].
*   **Number of Stumps:** 30 decision stumps per dichotomizer [S1, unofficial].
*   **ECOC Design:** One-Versus-One [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Training Data Size:** The method relies on a small set of user-selected voxels [S1, unofficial]. The number of selected voxels ranges from 1880 in the first iteration to 14200 at the last iteration [S1, unofficial].
*   **Background Voxels:** Accuracy measurements typically remove background voxels based on value to avoid skewing results [S1, unofficial].
*   **Serial Bottleneck:** While dichotomizers are trained in parallel, the training of a single dichotomizer is serial due to dependencies between iterations [S1, unofficial]. The parallelization is specially suitable when the user deals with a high number of classes, but in the worst case, the upper bound becomes the serial cost [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training time is interactive, with a worst-case bound of 5 seconds for the entire process [S1, unofficial]. The cost for one dichotomizer is $O(|T| \times M)$ [S1, unofficial].
*   **Memory Complexity:** The LUT size is proportional to the number of dichotomizers and stumps [S1, unofficial].
*   **Measured Performance:**
    *   **Brain Dataset:** Accuracy reaches 0.960 at iteration 5 (Reference: 0.968) [S1, unofficial].
    *   **Foot Dataset:** Accuracy reaches 0.989 at iteration 5 (Reference: 1.000) [S1, unofficial].
    *   **Thorax Dataset:** Accuracy reaches 0.922 at iteration 5 (Reference: 0.922) [S1, unofficial].
*   **Data Efficiency:** Users achieve similar performance to training on the whole volume by selecting between 0.1% (Thorax) to less than 4% (Foot) of voxels [S1, unofficial].
*   **Strengths:** Real-time testing on GPU; high accuracy with minimal user input; interactive training [S1, unofficial].
*   **Limitations:** Training is serial within each dichotomizer; requires user-labeled training data; performance depends on feature quality [S1, unofficial].
*   **When to use:** When real-time interactive classification is needed and user can provide a small set of labeled examples [S1, unofficial].
*   **When not to use:** When fully automatic unsupervised segmentation is required or when training data cannot be provided [S1, unofficial].

## Background
The method was proposed by S. Grau, A. Puig, S. Escalera, and M. Salamó in the paper "Intelligent Interactive Volume Classification" [S1, unofficial]. It builds on the Discrete AdaBoost algorithm and ECOC frameworks for multi-class classification [S1, unofficial]. The implementation was done using OpenCL on the GPU to achieve real-time performance [S1, unofficial].

## Sources
[S1] Intelligent Interactive Volume Classification, https://doi.org/10.2312/pe.pg.pg2013short.023-028, fetched 2026-10-26 (unofficial)

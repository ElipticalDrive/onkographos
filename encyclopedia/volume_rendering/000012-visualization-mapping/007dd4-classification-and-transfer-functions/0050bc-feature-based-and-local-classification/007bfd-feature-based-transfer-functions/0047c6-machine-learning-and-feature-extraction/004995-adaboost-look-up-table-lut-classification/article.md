# AdaBoost Look Up Table (LUT) Classification

Also called: Discrete AdaBoost with ECOC, Voxel-based AdaBoost Classification

## Overview
AdaBoost Look Up Table (LUT) Classification is a feature-based volume rendering method that accelerates multi-class voxel classification by storing trained AdaBoost weak classifiers in a compact lookup structure [S1, unofficial]. It enables interactive, user-guided segmentation in large volumes by replacing the iterative model evaluation during testing with direct table indexing [S1, unofficial]. Unlike [AdaBoost Volume Classification](12549-adaboost-volume-classification.md), which evaluates classifiers sequentially, this method uses an Error-Correcting Output Codes (ECOC) framework to decompose multi-class problems into binary dichotomizers, enabling real-time testing after an interactive training phase [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A volume dataset $V$, a set of $N$ target classes (structures) to be segmented, and a training set $T$ of labeled voxels selected by the user [S1, unofficial]. Each training sample is a tuple $(\rho, l(\rho))$, where $\rho$ is the feature vector and $l(\rho)$ is the class label [S1, unofficial].
*   **Output:** A classification LUT $L$ and a final label map for all voxels in $V$ [S1, unofficial].

**Data Structures**
The core data structure is the AdaBoost Look Up Table $L$, which stores the parameters for all weak classifiers across all dichotomizers [S1, unofficial].
*   **Layout:** The table $L$ is organized into three rows [S1, unofficial]:
    1.  **Row 1 (Features):** Contains 8 values representing the sample features $\rho_s$ for $s \in [1..8]$ [S1, unofficial].
    2.  **Row 2 (Polarity):** Stores the polarity values ($p$) for each trained weak classifier (decision stump) [S1, unofficial].
    3.  **Row 3 (Threshold):** Stores the threshold values ($t$) for each trained weak classifier [S1, unofficial].
*   **Feature Vector:** For any voxel, the feature vector is $\rho = [x, y, z, g_x, g_y, g_z, |g|, v]$ [S1, unofficial].

**Numbered Steps**
1.  Define $N$ distinct classes (volume structures) to be learned [S1, unofficial].
2.  Construct $n$ different bi-partitions of the $N$ classes using a one-versus-one ECOC design, creating $n$ binary classification problems (dichotomizers) [S1, unofficial].
3.  Initialize $n$ threads, one for each dichotomizer, leveraging data independence to avoid write-memory conflicts [S1, unofficial].
4.  Train Dichotomizers (Per Thread): For each dichotomizer $h_i$:
    a. Initialize sample weights for the training set $T$ [G].
    b. Iterate $M$ times (default $M=30$) [S1, unofficial]:
       i. Train a weak classifier (Decision Stump) $w_i$ on the weighted training data [G].
       ii. Calculate the error and update sample weights for the next iteration [G].
       iii. Store the resulting polarity and threshold for the selected feature position into the LUT $L$ [S1, unofficial].
    c. The total cost for one dichotomizer is $O(|T| \times M)$, where $|T|$ is the number of training samples and $M$ is the number of iterations [S1, unofficial].
5.  Testing (Classification): For each voxel in the volume:
    a. Compute its feature vector $\rho$ [S1, unofficial].
    b. For each dichotomizer $i$, retrieve the polarity $p$ and threshold $t$ from $L$ corresponding to the trained weak classifier's feature position [S1, unofficial].
    c. Evaluate the stump: if $p \cdot (\rho_s - t) > 0$, output $+1$, else $-1$ [G].
    d. Aggregate the binary outputs from all $n$ dichotomizers using the ECOC decoding strategy to determine the final class label [S1, unofficial].

**Formulas**
*   Total cost of sequential training of one dichotomizer: $O(|T| \times M)$, where $|T|$ is the cardinality of the training data set $T$ and $M$ is the number of iterations/stumps [S1, unofficial].

**Parameters**
*   **Features:** 8 features per voxel ($\rho_1$ to $\rho_8$) [S1, unofficial].
*   **Weak Classifier:** Decision Stumps [S1, unofficial].
*   **Iterations (Stumps):** 30 decision stumps per dichotomizer [S1, unofficial].
*   **Training Data Size:** Small subset of voxels (e.g., 1,880 to 14,200 voxels), representing 0.1% to <4% of the total volume [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Serial Dependency:** While dichotomizers are parallelized, the training of a single dichotomizer is serial because each iteration depends on the previous one's weight updates [S1, unofficial].
*   **Background Voxels:** Accuracy measurements exclude background voxels based on value thresholds [S1, unofficial].
*   **Class Imbalance:** Some structures (e.g., toes-bone in Foot dataset) are difficult to learn and may require more training samples or iterations [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training one dichotomizer is $O(|T| \times M)$ [S1, unofficial]. Total training time is parallelized across $n$ dichotomizers, but bounded by the serial cost of the longest dichotomizer [S1, unofficial]. Worst-case training time is interactive, up to 5 seconds [S1, unofficial].
*   **Testing Performance:** Real-time classification [S1, unofficial]. The LUT allows $O(1)$ lookup per dichotomizer per voxel [G].
*   **Memory Complexity:** Depends on the number of dichotomizers $n$ and stumps $M$ [G]. The LUT size is proportional to $n \times M \times 2$ (polarity and threshold) [G].
*   **Accuracy:** High accuracy with minimal training data. Mean accuracy >90% at 5 iterations [S1, unofficial]. Brain dataset: 0.960 (vs 0.968 reference) [S1, unofficial]. Foot dataset: 0.989 (vs 1.000 reference) [S1, unofficial]. Thorax dataset: 0.922 (vs 0.922 reference) [S1, unofficial].
*   **Strengths:** Interactive speed, high accuracy with sparse labels, GPU implementation [S1, unofficial].
*   **Limitations:** Requires user-labeled training data; serial bottleneck within each dichotomizer training; performance depends on feature discriminability [S1, unofficial].

## Background
The method was introduced by S. Grau, A. Puig, S. Escalera, and M. Salamó in the paper "Intelligent Interactive Volume Classification" presented at Eurographics 2013 [S1, unofficial]. It builds upon Discrete AdaBoost and ECOC frameworks, adapting them for volume rendering classification [S1, unofficial]. The approach was implemented using OpenCL on GPUs to achieve real-time performance [S1, unofficial].

## Subtopics

## Sources
[S1] Intelligent Interactive Volume Classification, https://doi.org/10.2312/pe.pg.pg2013short.023-028, fetched 2026-10-26 (unofficial)

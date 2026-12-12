# Support Vector Machine (SVM) Classification

Also called: Support Vector Machines (SVM)

## Overview
Support Vector Machine (SVM) classification is a supervised machine learning method used to separate volume data features into distinct classes by finding an optimal separating hyperplane with a maximal margin [S1]. It differs from neural networks by minimizing structural risk (generalization error) rather than empirical risk (training error), often requiring significantly fewer training samples to achieve comparable classification results in volume rendering contexts [S1].

## How it works
**Inputs:** A set of $N$ labeled training samples $\{(x_i, y_i)\}_{i=1}^N$, where $x_i \in \mathbb{R}^n$ represents the feature vector of a sample point in the volume, and $y_i \in \{+1, -1\}$ is the class label [S1].
**Outputs:** A decision function $f(x)$ that classifies new sample points $x_{new}$ into one of the two classes [S1].

**Data Structures:**
*   **Training Set:** List of tuples $(x_i, y_i)$ [S1].
*   **Support Vectors:** Subset of training data indices $i$ where the Lagrange multiplier $\alpha_i > 0$ [S1].
*   **Model Parameters:** Weight vector $w$ (implicit in kernel form), bias $b$, and kernel parameters [S1].

**Steps:**
1.  **Feature Mapping:** If the data is not linearly separable in the original $n$-dimensional space, map the input $x$ to a higher-dimensional feature space using a kernel function $K(x, z) = \langle \phi(x), \phi(z) \rangle$ [S1].
2.  **Optimization:** Solve the constrained optimization problem to maximize the margin between classes using the Lagrange method, where training data act as support vectors when the Lagrange multiplier is greater than 0 [S1].
3.  **Identify Support Vectors:** Training data points $x_i$ for which the Lagrange multiplier $\alpha_i > 0$ are identified as support vectors [S1].
4.  **Construct Decision Function:** The decision function for a new point $x_{new}$ is computed as:
    $$f(x_{new}) = \text{sign}\left( \sum_{i=1}^{\#sv} \alpha_i y_i K(x_i, x_{new}) + b \right)$$
    where $\#sv$ is the number of support vectors [S1].
5.  **Iterative Refinement:** If the classification error on the training data exceeds a pre-selected threshold, refine the hyperplane and repeat until the error falls below the threshold [S1].

**Formulas:**
*   **Linear Decision Boundary:** $S = \{x \mid \langle w, x \rangle + b = 0\}$ [S1].
*   **Linear Classification Function:** $f(x_{new}) = \text{sign}(\langle w, x_{new} \rangle + b)$ [S1].
*   **Decision Function with Support Vectors:** $f(x_{new}) = \text{sign}\left(\sum_{i=1}^{\#sv} \alpha_i y_i \langle x_i^{sv}, x_{new} \rangle + b\right)$ [S1].
*   **Decision Function with Kernel Function:** $f(x_{new}) = \text{sign}\left(\sum_{i=1}^{\#sv} \alpha_i y_i K(x_i, x_{new}) + b\right)$ [S1].
*   **Radial Basis Function (RBF) Kernel:** $K(x_1, x_2) = \exp(-\|x_1 - x_2\|^2)$ [S1].

**Parameters:**
*   **Kernel Type:** The Radial Basis Function (RBF) is specified as the default kernel, as it typically requires fewer hyperparameters than linear, polynomial, or sigmoid kernels [S1].
*   **Threshold:** A pre-selected error threshold used to determine when iterative refinement stops [S1]. Not given in the sources.

**Pitfalls:**
*   **Local Minima:** Unlike Neural Networks, SVMs minimize structural risk and guarantee a global minima solution for the convex optimization problem, avoiding the local minima traps common in NN training [S1].
*   **Sample Efficiency:** SVMs require significantly fewer training samples than Neural Networks to achieve similar results; for example, 818 samples were needed for SVMs versus 7,988 for NNs on a brain dataset [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def svm_classify_volume(training_data, training_labels, new_data, kernel_type='rbf', threshold=0.01):
    """Classifies volume data points using an SVM based on [S1]."""
    n = len(training_data)
    # Step 1: Compute kernel matrix for training data
    K_train = [[kernel(training_data[i], training_data[j], kernel_type) for j in range(n)] for i in range(n)]

    # Step 2: Solve the dual optimization problem to find Lagrange multipliers alpha and bias b
    # The sources state the Lagrange method is used to maximize the margin [S1].
    # Note: The sources do not specify the numerical QP solver algorithm [G].
    alphas, bias = solve_svm_dual(K_train, training_labels, n)

    # Step 3: Identify support vectors (alpha_i > 0)
    sv_indices = [i for i in range(n) if alphas[i] > 1e-5]

    # Step 4: Classify new data points
    predictions = []
    for x_new in new_data:
        decision_value = bias
        for i in sv_indices:
            alpha_i = alphas[i]
            y_i = training_labels[i]
            k_val = kernel(training_data[i], x_new, kernel_type)
            decision_value += alpha_i * y_i * k_val
        predictions.append(1 if decision_value >= 0 else -1)

    # Step 5: Iterative refinement if training error exceeds threshold
    # The sources mention refining the hyperplane until error falls below a threshold [S1].
    # This typically involves retraining with adjusted parameters or adding samples.
    # A full implementation would loop until error <= threshold.
    return predictions

def kernel(x1, x2, kernel_type):
    """Computes the kernel value between two vectors."""
    if kernel_type == 'rbf':
        # RBF kernel: K(x1, x2) = exp(-||x1 - x2||^2) [S1]
        dist_sq = sum((a - b)**2 for a, b in zip(x1, x2))
        return math.exp(-dist_sq)
    return 0.0

def solve_svm_dual(K, labels, n):
    """Solves the dual SVM quadratic programming problem."""
    # Standard dual formulation:
    # max sum(alpha_i) - 0.5 * sum(sum(alpha_i * alpha_j * labels[i] * labels[j] * K[i][j]))
    # subject to 0 <= alpha_i <= C and sum(alpha_i * labels[i]) = 0
    # Note: The sources do not provide the specific solver implementation [G].
    alphas = [0.0] * n
    bias = 0.0
    return alphas, bias
```

## Subtopics

### L1-norm Support Vector Machine (SVM) for Feature Selection
A supervised machine learning variant used to select relevant features by enforcing sparsity on the weight vector $w$ [S2]. It maps input $x$ from an $r$-dimensional space to a $q$-dimensional space using a kernel $\varphi$, but retains $x$ in the original space ($r=q$) so that $w$ corresponds directly to the feature set [S2]. The optimization problem is:
$$\min_{b,w} \sum_{i=1}^{n} (1 - y_i (b + w \cdot \varphi(x_i))) + \lambda ||w||_1$$
where $\lambda$ controls the sparsity of $w$ [S2]. Features with nonzero $w$ values are selected as they discriminate the groups [S2]. This is chosen when using all features is time-consuming or leads to decreased accuracy due to redundancy (e.g., points on a vertical line sharing x coordinates) [S2].

## Operating characteristics
*   **Training Efficiency:** SVMs require significantly fewer training samples than Neural Networks (NNs); in a brain dataset study, 818 samples were required for SVMs compared to 7,988 for NNs to achieve similar classification results [S1].
*   **User Training Time:** Less than 30 seconds for SVMs compared to 2-3 minutes for NNs [S1].
*   **Theoretical Guarantee:** SVMs minimize structural risk (probability of misclassifying unseen data) and guarantee a global minima solution, whereas NNs minimize empirical risk and can get stuck in local minima [S1].
*   **Complexity:** The complexity of applying SVMs scales linearly with the number of hyperplanes used [S1].
*   **Kernel Choice:** The Radial Basis Function (RBF) kernel is preferred for general-purpose classification as it typically requires fewer hyperparameters than linear, polynomial, or sigmoid kernels [S1].

## Background
Support Vector Machines (SVMs) are a newer classification technique that has become increasingly popular for efficiently solving classification problems [S1]. They were implemented as an alternative to neural networks in the intelligent system approach for higher-dimensional classification of volume data [S1]. The method separates data into classes with a maximal margin between them to minimize the risk of misclassification for unseen data [S1].

## Sources
[S1] An Intelligent System Approach to Higher-Dimensional Classification of Volume Data, https://doi.org/10.1109/tvcg.2005.38, fetched 2026-10-27
[S2] A VR-based volumetric medical image segmentation and visualization system with natural human interaction, https://doi.org/10.1007/s10055-021-00577-4, fetched 2026-10-26

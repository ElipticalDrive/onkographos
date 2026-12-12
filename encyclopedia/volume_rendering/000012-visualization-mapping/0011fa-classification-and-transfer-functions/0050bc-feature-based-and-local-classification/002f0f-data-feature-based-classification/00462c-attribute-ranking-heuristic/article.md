# Attribute Ranking Heuristic

Also called: Attribute Selection Ranking, Ranking de Atributos

## Overview
A greedy heuristic that ranks volumetric attributes by relevance to support voxel signature classification in multidimensional transfer functions (MTFs) [S1, unofficial]. It distinguishes itself from sibling methods by sequentially selecting attributes: the first is chosen by maximum entropy, and subsequent attributes are chosen by maximum multiple correlation with the already selected set [S1, unofficial].

## How it works
**Inputs:** A dataset with $c$ candidate attributes (dimensions) and $n$ voxel instances [S1, unofficial].
**Outputs:** A ranked list of all attributes, where the user selects the top $n$ attributes to form the voxel signature [S1, unofficial].

**Data Structures:**
- $D$: Set of available (unselected) attributes. Initially $D = \{a_1, a_2, \dots, a_c\}$ [S1, unofficial].
- $R$: Set of selected (ranked) attributes. Initially $R = \emptyset$ [S1, unofficial].
- $n$: Number of instances (voxels) [S1, unofficial].
- $c$: Number of candidate attributes [S1, unofficial].
- Exact memory layouts and bit packing are not given in the sources.

**Steps:**
1. **Initialization:** Populate $D$ with all candidate attributes [S1, unofficial].
2. **First Selection (Entropy):** Compute the entropy $H(a_i)$ for each attribute $a_i \in D$ [S1, unofficial]. Select the attribute $d$ with the maximum entropy:
   $$ d = \arg\max_{a_i \in D} H(a_i) $$
   Add $d$ to $R$ and remove it from $D$:
   $$ R \leftarrow R \cup \{d\} $$
   $$ D \leftarrow D \setminus \{d\} $$
   [G] Entropy $H(a_i)$ is calculated as the Shannon entropy of the normalized histogram of attribute values, measuring information content.
3. **Iterative Selection (Multiple Correlation):** While $D$ is not empty:
   a. For each remaining attribute $a_j \in D$, compute a score based on its multiple correlation with the currently selected set $R$, implemented via linear regression where $a_j$ is the dependent variable and attributes in $R$ are independent variables [S1, unofficial].
   b. The score is the coefficient of determination ($R^2$) from this regression [S1, unofficial].
   c. Select $d = \arg\max_{a_j \in D} R^2(a_j, R)$ [S1, unofficial].
   d. Update sets: $R \leftarrow R \cup \{d\}$ and $D \leftarrow D \setminus \{d\}$ [S1, unofficial].
4. **User Selection:** The user empirically chooses the top $n$ attributes from the ranked list $R$ to compose the voxel signatures [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def attribute_ranking_heuristic(attributes):
    c = len(attributes)
    D = list(range(c))
    R = []
    
    # Step 2: First attribute by Entropy
    entropies = [compute_entropy(attributes[i]) for i in D]
    best_idx = D[entropies.index(max(entropies))]
    R.append(best_idx)
    D.remove(best_idx)
    
    # Step 3: Iterative selection by Multiple Correlation
    while D:
        scores = []
        for idx in D:
            r_squared = compute_multiple_correlation(attributes[idx], [attributes[r] for r in R])
            scores.append(r_squared)
        
        best_idx = D[scores.index(max(scores))]
        R.append(best_idx)
        D.remove(best_idx)
        
    return R

def compute_entropy(vector):
    min_val, max_val = min(vector), max(vector)
    if max_val == min_val:
        return 0.0
    normalized = [(x - min_val) / (max_val - min_val) for x in vector]
    bins = 256
    hist = [0] * bins
    for x in normalized:
        idx = int(x * bins)
        if idx == bins:
            idx = bins - 1
        hist[idx] += 1
    total = sum(hist)
    entropy = 0.0
    for h in hist:
        if h > 0:
            p = h / total
            entropy -= p * math.log2(p)
    return entropy

def compute_multiple_correlation(target, predictors):
    if not predictors:
        return 0.0
    n = len(target)
    p = len(predictors)
    X = [[1.0] + [predictors[j][i] for j in range(p)] for i in range(n)]
    y = target
    XtX = [[sum(X[i][k]*X[i][l] for i in range(n)) for l in range(p+1)] for k in range(p+1)]
    Xty = [sum(X[i][k]*y[i] for i in range(n)) for k in range(p+1)]
    beta = solve_linear_system(XtX, Xty)
    if beta is None:
        return 0.0
    y_pred = [sum(X[i][k]*beta[k] for k in range(p+1)) for i in range(n)]
    y_mean = sum(y) / n
    ss_res = sum((y[i] - y_pred[i])**2 for i in range(n))
    ss_tot = sum((y[i] - y_mean)**2 for i in range(n))
    if ss_tot == 0:
        return 0.0
    return 1.0 - (ss_res / ss_tot)

def solve_linear_system(A, b):
    n = len(A)
    M = [A[i] + [b[i]] for i in range(n)]
    for i in range(n):
        pivot = i
        for j in range(i+1, n):
            if abs(M[j][i]) > abs(M[pivot][i]):
                pivot = j
        M[i], M[pivot] = M[pivot], M[i]
        if abs(M[i][i]) < 1e-12:
            return None
        for j in range(i+1, n):
            factor = M[j][i] / M[i][i]
            for k in range(i, n+1):
                M[j][k] -= factor * M[i][k]
    x = [0.0]*n
    for i in range(n-1, -1, -1):
        x[i] = M[i][n] - sum(M[i][j]*x[j] for j in range(i+1, n))
        x[i] /= M[i][i]
    return x
```

**Parameters:**
- $n$: The number of top-ranked candidates to present to the user. This is not computed by the algorithm but chosen empirically by the user [S1, unofficial].
- Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
- Adding too many attributes causes high false-positive sensitivity and fragments clusters, making graph exploration exhaustive [S1, unofficial].
- If the number of selected attributes exceeds the number of instances, linear regression becomes singular or overfits [G].

## Subtopics

### [Attribute Selection Heuristic for Multidimensional Transfer Functions](11717-attribute-selection-heuristic-for-multidimensional-transfer-.md)
Extends the original pairwise selection by generating a full ranking using multiple correlation with all previously selected attributes, explicitly balancing information content (entropy) against redundancy for sequential attribute selection.

## Operating characteristics
- **Time Complexity:** The heuristic step is $O(c^2 \cdot n)$, where $c$ is the number of dimensions and $n$ is the number of instances. The total complexity is $O(c^3 \cdot n)$ because the heuristic executes $c$ linear regressions [S1, unofficial].
- **Strengths:** Reduces the complexity of specifying MTFs by providing a ranked list of relevant attributes [S1, unofficial].
- **Limitations:** Performance degrades with high-dimensional data due to cubic complexity. User intervention is required to select the final number of attributes [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)

# Attribute Ranking Heuristic

Also called: Attribute Selection Ranking, Ranking de Atributos

## Overview
A greedy heuristic that ranks volumetric attributes by relevance to guide the construction of voxel signatures for classification [S1, unofficial]. It selects attributes sequentially, using entropy to choose the first attribute and multiple correlation to rank subsequent ones [S1, unofficial].

## How it works
**Inputs:**
- $D$: Set of available candidate attributes (dimensions) [S1, unofficial].
- $R$: Set of already selected attributes, initially empty [S1, unofficial].
- $n$: Number of top-ranked candidates to present to the user, chosen empirically [S1, unofficial].

**Outputs:**
- A ranked list of attributes in $R$, prioritizing highest entropy first, then highest multiple correlation with previously selected attributes [S1, unofficial].

**Data Structures:**
- $D$ and $R$: Sets or lists of attribute identifiers [S1, unofficial].
- $Score$: A scalar value representing the relevance of an attribute based on entropy or multiple correlation [S1, unofficial].

**Steps:**
1. Initialize $D$ with all candidate attributes and $R = \emptyset$ [S1, unofficial].
2. Compute the entropy for each attribute in $D$ and select $d = \arg\max_{a \in D} \text{Entropy}(a)$ [S1, unofficial].
3. Remove $d$ from $D$ and add it to $R$ [S1, unofficial].
4. While $D \neq \emptyset$:
   a. For each remaining attribute $a \in D$, compute a score based on its multiple correlation with all attributes currently in $R$ [S1, unofficial].
   b. Select the attribute $d = \arg\max_{a \in D} \text{Score}(a, R)$ [S1, unofficial].
   c. Remove $d$ from $D$ and add it to $R$ [S1, unofficial].
5. Return the ordered list $R$ [S1, unofficial].

**Formulas:**
- **Entropy ($H$):** Measures the information content of an attribute's distribution [G]. Standard discrete entropy is computed as $H(a) = -\sum_{i} p_i \log_2 p_i$, where $p_i$ is the probability of bin $i$ in the attribute's histogram [G].
- **Multiple Correlation:** For subsequent attributes, the score is derived from linear regression as defined by Abdi (2007) [S1, unofficial]. The multiple correlation coefficient $R^2$ is computed as $R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$, where $y$ is the candidate attribute vector, $\hat{y}$ is the predicted vector from linear regression on $R$, and $\bar{y}$ is the mean of $y$ [G].

**Parameters:**
- $n$: The number of top-ranked candidates to present to the user; this is not computed by the algorithm but chosen empirically by the user [S1, unofficial].

**Edge Cases and Pitfalls:**
- Adding too many attributes causes high false-positive sensitivity and fragments clusters, making graph exploration exhaustive [S1, unofficial].
- The user has total freedom to choose any combination of attributes based on prior knowledge or experimentation, regardless of the ranking order [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def attribute_ranking_heuristic(attributes, data):
    """
    Rank attributes using entropy for the first selection and multiple correlation for subsequent ones.
    Args:
        attributes: List of attribute identifiers.
        data: Dictionary mapping attribute identifiers to their value arrays (lists of floats).
    Returns:
        Ranked list of attributes.
    """
    import math

    selected = []
    candidates = list(attributes)

    if not candidates:
        return selected

    def calculate_entropy(values):
        # [G] Standard discrete entropy calculation
        counts = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        total = len(values)
        entropy = 0.0
        for count in counts.values():
            p = count / total
            if p > 0:
                entropy -= p * math.log2(p)
        return entropy

    def multiple_correlation_score(candidate_values, selected_values_list):
        # [G] R^2 from linear regression of candidate against selected attributes
        n = len(candidate_values)
        if n == 0:
            return 0.0
        mean_y = sum(candidate_values) / n
        ss_tot = sum((y - mean_y) ** 2 for y in candidate_values)
        if ss_tot == 0:
            return 1.0

        k = len(selected_values_list)
        # Solve normal equations (X^T X) beta = X^T y for multiple regression
        # X is n x (k+1) matrix including bias term
        XtX = [[0.0] * (k + 1) for _ in range(k + 1)]
        Xty = [0.0] * (k + 1)
        for i in range(n):
            x_row = [1.0] + [s[i] for s in selected_values_list]
            for r in range(k + 1):
                Xty[r] += x_row[r] * candidate_values[i]
                for c in range(k + 1):
                    XtX[r][c] += x_row[r] * x_row[c]

        # Gaussian elimination to solve for beta
        aug = [XtX[i] + [Xty[i]] for i in range(k + 1)]
        for i in range(k + 1):
            pivot = aug[i][i]
            if abs(pivot) < 1e-12:
                return 0.0
            for j in range(i, k + 2):
                aug[i][j] /= pivot
            for r in range(k + 1):
                if r != i:
                    factor = aug[r][i]
                    for j in range(i, k + 2):
                        aug[r][j] -= factor * aug[i][j]

        beta = [aug[r][k + 1] for r in range(k + 1)]
        ss_res = 0.0
        for i in range(n):
            x_row = [1.0] + [s[i] for s in selected_values_list]
            y_pred = sum(b * x for b, x in zip(beta, x_row))
            ss_res += (candidate_values[i] - y_pred) ** 2

        if ss_tot == 0:
            return 1.0
        return 1.0 - (ss_res / ss_tot)

    # Step 1: Select attribute with highest entropy
    first_attr = max(candidates, key=lambda a: calculate_entropy(data[a]))
    selected.append(first_attr)
    candidates.remove(first_attr)

    # Step 2: Iteratively select based on multiple correlation
    while candidates:
        best_attr = None
        best_score = -1.0
        selected_values_list = [data[s] for s in selected]

        for attr in candidates:
            score = multiple_correlation_score(data[attr], selected_values_list)
            if score > best_score:
                best_score = score
                best_attr = attr

        selected.append(best_attr)
        candidates.remove(best_attr)

    return selected
```

## Subtopics

### [Attribute Selection Heuristic for Multidimensional Transfer Functions](11717-attribute-selection-heuristic-for-multidimensional-transfer-.md)
This method provides a greedy heuristic to rank volumetric attributes for inclusion in voxel signatures, thereby reducing the complexity of specifying multidimensional transfer functions (MTFs). It extends the original pairwise selection by generating a full ranking of candidate attributes using multiple correlation with all previously selected attributes, rather than just the initial one. It builds on [Attribute Ranking Heuristic](11691-attribute-ranking-heuristic.md) by refining the scoring mechanism to explicitly balance information content (entropy) against redundancy (correlation) for sequential attribute selection.

## Operating characteristics
- **Time Complexity:** The heuristic step is $O(c^2 \cdot n)$, where $c$ is the number of dimensions (attributes) and $n$ is the number of instances (voxels) [S1, unofficial]. The total complexity is $O(c^3 \cdot n)$ because the heuristic executes $c$ linear regressions [S1, unofficial].
- **Strengths:** Provides a systematic way to reduce the complexity of specifying multidimensional transfer functions (MTFs) by identifying the most relevant attributes [S1, unofficial].
- **Limitations:** Adding too many attributes causes high false-positive sensitivity and fragments clusters, making graph exploration exhaustive [S1, unofficial]. The user must empirically determine the number of top-ranked candidates ($n$) to use [S1, unofficial].

## Background
The method is described in a volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions [S1, unofficial].

## Sources
[S1] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)

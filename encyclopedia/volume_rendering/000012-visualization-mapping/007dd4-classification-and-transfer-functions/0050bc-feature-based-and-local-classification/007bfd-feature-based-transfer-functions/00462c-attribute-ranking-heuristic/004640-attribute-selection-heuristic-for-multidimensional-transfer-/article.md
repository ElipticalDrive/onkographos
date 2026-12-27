# Attribute Selection Heuristic for Multidimensional Transfer Functions

Also called: Heuristic for generation of ranking of candidate attributes, Zhou, Schott and Hansen heuristic (adapted)

## Overview
This method provides a greedy heuristic to rank volumetric attributes for inclusion in voxel signatures, thereby reducing the complexity of specifying multidimensional transfer functions (MTFs) [S1, unofficial]. It extends the original Zhou, Schott, and Hansen (2012) approach by generating a full ranking of candidate attributes rather than selecting only a pair [S1, unofficial]. It is chosen when the goal is to automatically identify the most informative and least redundant attributes for volume classification [S1, unofficial].

## How it works
**Inputs:**
*   $A$: A set of $K$ volumetric attributes (scalar fields) defined over the volume [S1, unofficial].
*   $\eta$: The decision factor, a user-adjustable parameter in the range $[0, 1]$ [S1, unofficial].

**Outputs:**
*   $R$: A ranked list of attributes, ordered by relevance [S1, unofficial].

**Data Structures:**
*   $R$: A list of attribute identifiers, initially empty [G].
*   $A_{\text{remaining}}$: A set of candidate attributes, initially equal to $A$ [G].
*   $Y_j$: The reference attribute used for correlation, initially the first selected attribute [G].
*   $E_{\text{max}}$: The maximum entropy value across all attributes in $A$, computed once [G].

**Step 1: Compute Entropies and Select Initial Attribute**
Calculate the discrete entropy $E(Y)$ for each attribute $Y \in A$ [S1, unofficial]:
$$E(Y) = - \frac{1}{\log b} \sum_{k=1}^{n} p_k \log_b p_k$$
where $n$ is the number of histogram bins, $p_k$ is the probability of the attribute value falling into bin $k$, and $b$ is the logarithm base (typically $b=2$ for Shannon Entropy) [S1, unofficial]. Select the attribute with the highest entropy as the initial reference $Y_j$ and add it to $R$ [S1, unofficial]. Set $E_{\text{max}} = \max_{Y \in A} E(Y)$ [S1, unofficial].

**Step 2: Iterative Selection**
While $A_{\text{remaining}}$ is not empty:
1. For each candidate $Y_i \in A_{\text{remaining}}$, compute the score $s_i$ [S1, unofficial]:
   $$s_i = -\eta |Corr(Y_j, Y_i)| + (1 - \eta) \frac{E(Y_i)}{E_{\text{max}}}$$
   where $Corr(Y_j, Y_i)$ is the Pearson correlation coefficient between $Y_j$ and $Y_i$ [G], and $E(Y_i)$ is the precomputed entropy of $Y_i$ [S1, unofficial].
2. Select the candidate $Y_{\text{best}}$ with the highest score $s_i$ [G].
3. Add $Y_{\text{best}}$ to $R$, remove it from $A_{\text{remaining}}$, and update $Y_j = Y_{\text{best}}$ [G].

**Note on Correlation:**
The source states that the adapted heuristic uses multiple correlation with all previously selected attributes in $R$ [S1, unofficial]. However, the provided scoring formula uses a single reference attribute $Y_j$ [S1, unofficial]. The implementation follows the explicit formula (correlating against the immediately preceding selected attribute), but the source description implies a true multiple correlation coefficient $R^2$ of $Y_i$ against the set $R$ may be intended [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Variance:** Attributes with zero variance (constant values) yield undefined correlation and zero entropy; they should be filtered out or guarded before scoring [G].
*   **Normalization:** Entropy normalization uses the global maximum $E_{\text{max}}$ across the entire dataset $A$, not the maximum among remaining candidates [S1, unofficial].
*   **Decision Factor $\eta$:** $\eta \to 0$ prioritizes low correlation (orthogonality), while $\eta \to 1$ prioritizes high entropy (information content) [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def attribute_selection_heuristic(attributes, eta):
    """
    attributes: dict mapping attribute_id -> numpy array of voxel values
    eta: float in [0, 1]
    Returns: list of attribute_ids in ranked order
    """
    R = []
    A_remaining = set(attributes.keys())
    
    # Precompute entropies and find max
    entropies = {}
    for aid in A_remaining:
        hist, _ = np.histogram(attributes[aid], bins=256, density=False)
        p = hist / hist.sum()
        p = p[p > 0]
        entropies[aid] = -np.sum(p * np.log2(p)) / np.log(2) # Normalized entropy
    E_max = max(entropies.values())
    
    # Step 1: Select initial attribute (highest entropy)
    Y_j = max(entropies, key=entropies.get)
    R.append(Y_j)
    A_remaining.remove(Y_j)
    
    # Step 2: Iterative selection
    while A_remaining:
        best_score = -np.inf
        Y_best = None
        for Y_i in A_remaining:
            corr = np.corrcoef(attributes[Y_j], attributes[Y_i])[0, 1]
            if np.isnan(corr): corr = 0.0 # Guard for zero variance
            score = -eta * abs(corr) + (1 - eta) * (entropies[Y_i] / E_max)
            if score > best_score:
                best_score = score
                Y_best = Y_i
        R.append(Y_best)
        A_remaining.remove(Y_best)
        Y_j = Y_best
    return R
```

## Subtopics

### Variance-based Feature Selection for Dynamic Features
This variant is used for dynamic volumetric data (e.g., time-varying facial expressions) to select features that change significantly over time [S2]. It calculates the variance of each feature coefficient $E_m$ over $N$ frames [S2]. The average $\bar{e}_m^N$ and variance $D^2(E_m)$ are computed as [S2]:
$$\bar{e}_m^N = \frac{1}{N} \sum_{t=1}^N e_m^t$$
$$D^2(E_m) = \frac{1}{N} \sum_{t=1}^N (e_m^t - \bar{e}_m^N)^2$$
where $e_m^t$ is the $m$-th feature coefficient at frame $t$ [S2]. A feature is classified as dynamic if its variance exceeds a threshold $\delta$ [S2]:
$$\Psi(E_m) = \begin{cases} 1, & \text{if } D^2(E_m) \ge \delta \\ 0, & \text{otherwise} \end{cases}$$
The number of dynamic features $M_{\text{dyn}}$ is the sum of $\Psi(E_m)$ for all $M$ features [S2]. Parameters: $\delta$ is the variance threshold, $N$ is the duration in frames [S2]. This method is used to reduce communication rate in 3D human face transmission by transmitting only dynamic features [S2].

## Operating characteristics
*   **Time Complexity:** $O(K^2 \cdot V)$, where $K$ is the number of attributes and $V$ is the number of voxels, due to computing correlations and entropies for each candidate in each iteration [G]. Entropy calculation is $O(V)$, and correlation is $O(V)$ [G]. The loop runs $K$ times, evaluating $K-i$ candidates per iteration [G].
*   **Memory Complexity:** $O(K \cdot V)$ to store the attributes and their histograms/probabilities [G].
*   **Strengths:** Reduces the dimensionality of the transfer function specification problem. Automatically identifies informative attributes [S1, unofficial].
*   **Limitations:** Greedy approach may not find the globally optimal set of attributes. Performance depends on the choice of $\eta$ [S1, unofficial].
*   **When to use:** When specifying multidimensional transfer functions is too complex for the user and an automatic ranking of attributes is needed [S1, unofficial].

## Background
The method originates from the work of Zhou, Schott, and Hansen (2012) [S1, unofficial]. The original method selected a pair of attributes [S1, unofficial]. The adaptation described in the source extends this to a full ranking using multiple correlation [S1, unofficial]. The concept of entropy is based on Shannon (1948) and Frenken et al. (2007) [S1, unofficial]. The correlation coefficient is based on Boddy and Smith (2009) [S1, unofficial].

## Sources
[S1] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)
[S2] Semantic Communications for 3D Human Face Transmission with Neural Radiance Fields, https://doi.org/10.1109/ISWCS61526.2024.10639144, fetched 2026-10-27

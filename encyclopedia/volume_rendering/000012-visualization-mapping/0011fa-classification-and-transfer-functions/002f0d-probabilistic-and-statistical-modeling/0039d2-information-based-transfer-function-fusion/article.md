# Information-based Transfer Function Fusion

Also called: IBTF, Information-based Data Fusion, Information-based Transfer Function Classification, Information-based Transfer Functions for Multimodal Visualization

## Overview
Information-based Transfer Function Fusion (IBTF) is a method for designing transfer functions in multimodal volume visualization that reduces the complexity of multi-dimensional classification by fusing values from multiple modalities into a single value using information theory, allowing the use of a standard 2D transfer function (value vs. gradient magnitude) [S1]. It solves the problem of combining complementary information from different modalities (e.g., CT and MR) into a single coherent visualization where both inputs are represented at each voxel, rather than discarding one [S1]. It automates transfer function design by fusing multimodal data into a single value space, avoiding the complexity of manual multi-dimensional classification [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two registered volume datasets with scalar values $f_1$ and $f_2$ and their gradients $\nabla f_1$ and $\nabla f_2$ [S1].
*   **Outputs:** Optical properties (color $c$, modified opacity $\alpha_{mod}$) for each sample point [S1].

**Data Structures:**
The method relies on pre-computed Lookup Tables (LUTs) generated from static histograms [S1].
1.  **$\gamma$ LUT:** 2D table mapping $(f_1, f_2)$ pairs to $\gamma$ values [S1].
2.  **$\delta$ LUT:** 2D table mapping $(f_1, f_2)$ pairs to $\delta$ values [S1].
3.  **Transfer Function LUT:** 2D table mapping $(f_{fused}, \|\nabla f_{fused}\|)$ to $(color\ c, opacity\ \alpha)$ [S1].
4.  **Windowing Parameters LUT:** 2D table mapping $(f_{fused}, \|\nabla f_{fused}\|)$ to $(\delta_{pos}, \delta_{width})$ [S1].

**Pre-processing Steps:**
1.  **Histogram Generation:** Generate individual histograms for both modalities and a dual (joint) histogram [S1].
    *   Estimate marginal probability $P(f)$ for each modality by dividing the counted numbers for all bins in the histogram by the total number of points in the volume [S1].
    *   Estimate joint probability $P(f_1, f_2)$ for tuples of values from two modalities using a 2D histogram (dual histogram) [S1].
2.  **Probability Calculation:** For each value $f$ in the volume data, estimate probabilities $P(f)$ by generating a histogram: count occurrences of each value bin and divide by the total number of points in the volume [S1].
3.  **Information Content Calculation:** Calculate information content $I(f)$ for each value using:
    $$I(f) = -\log_2(P(f))$$
    where $I(f)$ is the information content of value $f$, and $P(f)$ is the probability of occurrence for value $f$. Values with low probability have high information [S1].
4.  **Weighting Factor ($\gamma$) Calculation:** For each pair $(f_1, f_2)$, calculate the weighting factor:
    $$\gamma(f_1, f_2) = \frac{I(f_2)}{I(f_1) + I(f_2)}$$
    $\gamma=0$ if modality 2 has no information, $\gamma=1$ if modality 1 has no information, and $\gamma=0.5$ if both have equal information [S1]. Store in $\gamma$ LUT.
5.  **Pointwise Mutual Information (PMI) Calculation:** Calculate PMI for each pair:
    $$PMI(f_1, f_2) = \log_2\left(\frac{P(f_1, f_2)}{P(f_1) \cdot P(f_2)}\right)$$
    $PMI=0$ if $f_1$ and $f_2$ are statistically independent. $PMI>0$ if they occur together more frequently than chance. $PMI<0$ if they occur less frequently than chance. If joint probability $P(f_1, f_2)$ is 0, $PMI$ is defined as 0 [S1].
6.  **Normalized PMI ($PMI_{norm}$) Calculation:** Normalize PMI to $[0,1]$:
    $$PMI_{norm}(f_1, f_2) = \frac{PMI(f_1, f_2) - \log_2(P(f_1, f_2))}{\log_2(P(f_1)) - \log_2(P(f_1, f_2))}$$
    The source text contains a likely typo in the denominator bounds description vs formula, but the formula provided is as above [S1].
7.  **Opposite Information ($\delta$) Calculation:** Calculate $\delta$ as an inversion of $PMI_{norm}$:
    $$\delta(f_1, f_2) = 1 - PMI_{norm}(f_1, f_2)$$
    $\delta$ approaches 0 for high information (correlated) pairs, and close to 1 for low information (complementary/noise) pairs. High $\delta$ indicates regions where one modality complements the other [S1]. Store in $\delta$ LUT.

**Rendering Loop (per sample point):**
1.  Lookup $\gamma$ and $\delta$ from pre-computed LUTs using input values $f_1, f_2$ [S1].
2.  Calculate $f_{fused}$ and $\nabla f_{fused}$ using $\gamma$:
    $$f_{fused} = (1 - \gamma) \cdot f_1 + \gamma \cdot f_2$$
    $$\nabla f_{fused} = (1 - \gamma) \cdot \nabla f_1 + \gamma \cdot \nabla f_2$$
    This weights the value with higher information content more heavily [S1].
3.  Lookup color $c$ and base opacity $\alpha$ from Transfer Function LUT using $(f_{fused}, \|\nabla f_{fused}\|)$ [S1].
4.  Lookup $\delta_{pos}$ and $\delta_{width}$ from Windowing Parameters LUT using $(f_{fused}, \|\nabla f_{fused}\|)$ [S1].
5.  Calculate windowing function $\omega(\delta)$:
    $$\omega(\delta) = \max\left(\left| 1 - \frac{|\delta - \delta_{pos}|}{0.5 \cdot \delta_{width}} \right|, 0\right)$$
    The parameters $\delta_{pos}$ and $\delta_{width}$ define the position and shape of the windowing function $\omega(\delta) \in [0, 1]$ [S1].
6.  Calculate modified opacity $\alpha_{mod} = \alpha \cdot \omega(\delta)$ [S1].
7.  Use $c$ and $\alpha_{mod}$ for shading and compositing [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def precompute_luts(vol1, vol2, num_bins):
    # 1. Histograms & Probabilities
    hist1 = histogram(vol1, num_bins)
    hist2 = histogram(vol2, num_bins)
    hist_joint = joint_histogram(vol1, vol2, num_bins)
    
    P_f1 = hist1 / sum(hist1)
    P_f2 = hist2 / sum(hist2)
    P_f1_f2 = hist_joint / sum(hist_joint)
    
    # 2. Information Content
    I_f1 = -log2(P_f1)
    I_f2 = -log2(P_f2)
    
    # 3. Gamma LUT
    gamma_lut = zeros((num_bins, num_bins))
    for i in range(num_bins):
        for j in range(num_bins):
            denom = I_f1[i] + I_f2[j]
            gamma_lut[i, j] = I_f2[j] / denom if denom > 0 else 0.5
            
    # 4. Delta LUT
    delta_lut = zeros((num_bins, num_bins))
    for i in range(num_bins):
        for j in range(num_bins):
            p_joint = P_f1_f2[i, j]
            if p_joint == 0:
                pmi = 0.0
            else:
                pmi = log2(p_joint / (P_f1[i] * P_f2[j]))
            
            lower_bound = log2(p_joint)
            upper_bound = log2(P_f1[i])
            denom_norm = upper_bound - lower_bound
            pmi_norm = (pmi - lower_bound) / denom_norm if denom_norm != 0 else 0.0
            delta_lut[i, j] = 1.0 - pmi_norm
            
    return gamma_lut, delta_lut

def render_sample(f1, f2, grad1, grad2, gamma_lut, delta_lut, tf_lut, win_lut):
    gamma = gamma_lut[f1, f2]
    delta = delta_lut[f1, f2]
    
    f_fused = (1 - gamma) * f1 + gamma * f2
    grad_fused = (1 - gamma) * grad1 + gamma * grad2
    grad_mag = norm(grad_fused)
    
    c, alpha = tf_lut[f_fused, grad_mag]
    delta_pos, delta_width = win_lut[f_fused, grad_mag]
    
    omega = max(abs(1 - abs(delta - delta_pos) / (0.5 * delta_width)), 0.0)
    alpha_mod = alpha * omega
    return c, alpha_mod
```

**Parameters:**
*   $\delta_{pos}$: The center position parameter for the $\delta$ windowing function. Defines the target $\delta$ value range for tissue selection [S1].
*   $\delta_{width}$: The width parameter for the $\delta$ windowing function. Defines the spread of the $\delta$ value range accepted for a tissue [S1].

**Edge Cases and Pitfalls:**
*   If joint probability $P(f_1, f_2)$ is 0, $PMI$ is defined as 0. The normalization formula handles this via the bounds, but the text explicitly states: 'For a joint probability $P(f_1, f_2)$ of 0 the PMI is by definition 0' [S1].
*   Noise in data sets flattens the probability distribution function but does not change the relation between probabilities, so the $\delta$ value is not affected by noise [S1].

## Subtopics

### [Information Theory-Based Multimodal Transfer Function Design](9731-information-theory-based-multimodal-transfer-function-design.md)
An automated method for designing multimodal transfer functions for two registered volume datasets $X$ and $Y$, using mutual information decomposition to guide color fusion and opacity optimization. It solves the problem of combining complementary information from different modalities (e.g., CT and MR) into a single coherent visualization where both inputs are represented at each voxel, rather than discarding one. It sets itself apart from manual methods by automating the design and from single-modality optimization methods by defining an information channel between two input data sets.

#### Information Maps
Information maps represent the informativeness associated with intensity values of input data sets by establishing an information channel between two registered input data sets [S2]. The relationship between two multimodal data sets is represented by a communication channel $X \to Y$ between random variables $X$ (input) and $Y$ (output) [S2]. The three basic components are the input distribution $p(X) = \{p(x)\} = \{n(x)/N\}$, where $n(x)$ is the number of voxels corresponding to bin $x$ and $N$ is the total number of voxels; the conditional probability matrix $p(Y|X) = \{p(y|x)\} = \{n(x,y)/n(x)\}$, where $n(x,y)$ is the number of voxels with intensity $x$ such that the corresponding voxel in the data set $Y$ has intensity $y$; and the output distribution $p(Y) = \{p(y)\} = \{n(y)/N\}$, where $n(y)$ is the number of voxels corresponding to bin $y$ [S2]. Mutual information $I(X;Y)$ is defined as $I(X;Y) = H(Y) - H(Y|X)$, where $H(Y)$ is the entropy of $Y$ and $H(Y|X)$ is the conditional entropy of $Y$ when $X$ is known [S2]. Mutual information provides the amount of information that is transferred or shared between $X$ and $Y$ [S2].

## Operating characteristics
*   **Time Complexity:** Pre-processing complexity is dominated by histogram generation ($O(N)$ for $N$ points). Rendering complexity per sample point is $O(1)$ due to LUT lookups and simple arithmetic [S1].
*   **Memory Complexity:** Requires storage for four 2D LUTs ($\gamma$, $\delta$, Transfer Function, Windowing Parameters). The size depends on the number of bins in the histograms [S1].
*   **Measured Performance:** Enables real-time frame rates on graphics hardware because all processing steps can be executed quite fast [S1].
*   **Strengths:** Reduces the complexity of multi-dimensional classification by fusing values into a single value, allowing the use of a well-known 2D transfer function. Provides a better separation of different tissues compared to other techniques. The usability of the new approach is a transfer function space which is easy to understand. Noise does not affect the $\delta$ value [S1].
*   **Limitations:** Requires two registered volume datasets. The method assumes static histograms for the given data sets [S1].
*   **When to use:** Multimodal volume visualization where complementary information from different modalities needs to be combined into a single coherent visualization [S1].
*   **When not to use:** Single-modality visualization where standard transfer functions suffice, or when user interaction is preferred for defining importance regions (as this method uses quantity/frequency-based information measurement) [S1].

## Background
Origin: The method was introduced by M. Haidacher et al. in the paper "Information-based Transfer Functions for Multimodal Visualization" published in 2008 [S1]. It is part of the family of probabilistic and statistical modeling methods for volume rendering, specifically focusing on information theory applications for transfer function design. The concept of information maps was previously introduced by Bramon et al. [S2].

## Sources
[S1] Information-based Transfer Functions for Multimodal Visualization, https://doi.org/10.2312/vcbm/vcbm08/101-108, fetched 2026-10-26
[S2] Information Theory-Based Automatic Multimodal Transfer Function Design, https://doi.org/10.1109/jbhi.2013.2263227, fetched 2026-10-27

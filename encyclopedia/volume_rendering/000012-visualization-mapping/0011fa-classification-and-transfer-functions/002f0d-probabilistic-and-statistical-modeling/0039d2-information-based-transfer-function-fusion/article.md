# Information-based Transfer Function Fusion

Also called: IBTF, Information-based Data Fusion, Information-based Transfer Function Classification, Information-based Transfer Functions for Multimodal Visualization

## Overview
Information-based Transfer Function Fusion (IBTF) is a method for designing transfer functions in multimodal volume visualization that reduces the complexity of multi-dimensional classification by fusing values from multiple registered modalities into a single scalar value using information theory [S1]. It solves the problem of combining complementary information from different modalities (e.g., CT and MR) into a single coherent visualization where both inputs are represented at each voxel, rather than discarding one [S1]. It sets itself apart from manual methods by automating the design process, removing the need for user interaction to select important regions [S1]. It builds on [Probabilistic and Statistical Modeling](5932-probabilistic-and-statistical-modeling.md) by evaluating classification functions per sample point [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two registered volume datasets $X$ and $Y$ with scalar values $f_1$ and $f_2$ per voxel, and their respective gradient vectors $\nabla f_1$ and $\nabla f_2$ [S1].
*   **Outputs:** A fused scalar value $f_{fused}$, a fused gradient magnitude $\|\nabla f_{fused}\|$, and an "opposite information" metric $\delta$ [S1]. These drive a standard 2D transfer function to produce color $c$ and modified opacity $\alpha_{mod}$ [S1].

**Data Structures:**
Four 2D Lookup Tables (LUTs) are pre-computed and stored in GPU memory or CPU cache:
1.  **$\gamma$ LUT:** Maps pairs $(f_1, f_2)$ to the weighting factor $\gamma \in [0, 1]$ [S1].
2.  **$\delta$ LUT:** Maps pairs $(f_1, f_2)$ to the opposite information metric $\delta \in [0, 1]$ [S1].
3.  **Transfer Function LUT:** Maps fused coordinates $(f_{fused}, \|\nabla f_{fused}\|)$ to optical properties $(c, \alpha)$ [S1].
4.  **Windowing Parameters LUT:** Maps fused coordinates $(f_{fused}, \|\nabla f_{fused}\|)$ to windowing parameters $(\delta_{pos}, \delta_{width})$ [S1].

**Pre-processing Steps:**
1.  **Histogram Generation:** Generate individual histograms for $f_1$ and $f_2$, and a 2D "dual" histogram for the joint distribution of $(f_1, f_2)$ [S1].
2.  **Probability Estimation:**
    *   Estimate marginal probability $P(f)$ for each value bin by dividing the bin count by the total number of points $N$ in the volume [S1].
    *   Estimate joint probability $P(f_1, f_2)$ from the dual histogram [S1].
3.  **LUT Population:** Calculate $\gamma(f_1, f_2)$ and $\delta(f_1, f_2)$ for all bin pairs and store them in the respective LUTs [S1].

**Rendering Loop (per sample point):**
1.  **Lookup Weights:** Retrieve $\gamma$ and $\delta$ from the pre-computed LUTs using the input values $f_1, f_2$ [S1].
2.  **Fuse Values:** Calculate the fused value $f_{fused}$ and fused gradient $\nabla f_{fused}$ using $\gamma$ [S1].
3.  **Lookup Optical Properties:** Retrieve base color $c$ and base opacity $\alpha$ from the Transfer Function LUT using $(f_{fused}, \|\nabla f_{fused}\|)$ [S1].
4.  **Lookup Windowing Params:** Retrieve $\delta_{pos}$ and $\delta_{width}$ from the Windowing Parameters LUT using $(f_{fused}, \|\nabla f_{fused}\|)$ [S1].
5.  **Calculate Modulation:** Compute the windowing function $\omega(\delta)$ using $\delta, \delta_{pos}, \delta_{width}$ [S1].
6.  **Modify Opacity:** Calculate modified opacity $\alpha_{mod} = \alpha \cdot \omega(\delta)$ [S1].
7.  **Composite:** Use $c$ and $\alpha_{mod}$ for shading and compositing [S1].

**Pseudocode (Rendering Loop):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pre-computed 2D Lookup Tables (LUTs) stored as 2D arrays
# gamma_lut: 2D array mapping (f1_bin, f2_bin) -> gamma
# delta_lut: 2D array mapping (f1_bin, f2_bin) -> delta
# tf_lut: 2D array mapping (f_fused_bin, grad_mag_bin) -> (color, opacity)
# window_lut: 2D array mapping (f_fused_bin, grad_mag_bin) -> (delta_pos, delta_width)

def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))

def sample_lut(lut, x_idx, y_idx):
    # Standard 2D lookup with clamping to valid array indices
    x = clamp(round(x_idx), 0, len(lut) - 1)
    y = clamp(round(y_idx), 0, len(lut[0]) - 1)
    return lut[x][y]

def length(vec):
    # Standard vector magnitude operation
    return (vec[0]**2 + vec[1]**2 + vec[2]**2)**0.5

def render_sample(f1, f2, grad1, grad2, gamma_lut, delta_lut, tf_lut, window_lut):
    # 1. Lookup weights
    gamma = sample_lut(gamma_lut, f1, f2)
    delta = sample_lut(delta_lut, f1, f2)

    # 2. Fuse values
    f_fused = (1.0 - gamma) * f1 + gamma * f2
    grad_fused = (1.0 - gamma) * grad1 + gamma * grad2
    grad_mag = length(grad_fused)

    # 3. Lookup optical properties
    c, alpha = sample_lut(tf_lut, f_fused, grad_mag)
    delta_pos, delta_width = sample_lut(window_lut, f_fused, grad_mag)

    # 4. Calculate modulation
    omega = max(abs(1.0 - (delta - delta_pos) / (0.5 * delta_width)), 0.0)
    alpha_mod = alpha * omega

    return c, alpha_mod
```

**Formulas:**
*   **Information Content:** The information content of a value $f$ is defined as [S1]:
    $$I(f) = -\log_2(P(f))$$
    Values with low probability (rare occurrences) have high information content [S1].

*   **Weighting Factor ($\gamma$):** The weight for modality 2 is determined by the relative information content of the two modalities [S1]:
    $$\gamma(f_1, f_2) = \frac{I(f_2)}{I(f_1) + I(f_2)}$$
    If modality 2 has no information ($I(f_2)=0$), $\gamma=0$ [S1]. If modality 1 has no information, $\gamma=1$ [S1]. If both have equal information, $\gamma=0.5$ [S1].

*   **Fused Value:** The scalar value is a weighted average [S1]:
    $$f_{fused} = (1 - \gamma) \cdot f_1 + \gamma \cdot f_2$$
    This weights the value with higher information content more heavily [S1].

*   **Fused Gradient:** The gradient vector is fused using the same weight to ensure consistent shading and classification [S1]:
    $$\nabla f_{fused} = (1 - \gamma) \cdot \nabla f_1 + \gamma \cdot \nabla f_2$$

*   **Pointwise Mutual Information (PMI):** Measures the statistical dependence between $f_1$ and $f_2$ [S1]:
    $$PMI(f_1, f_2) = \log_2\left(\frac{P(f_1, f_2)}{P(f_1) \cdot P(f_2)}\right)$$
    $PMI=0$ if independent [S1]. $PMI>0$ if they occur together more frequently than chance [S1]. $PMI<0$ if less frequently [S1].
    *Edge Case:* If $P(f_1, f_2) = 0$, $PMI$ is defined as 0 [S1].

*   **Normalized PMI ($PMI_{norm}$):** Normalized to $[0, 1]$ to handle the bounds of mutual information [S1]:
    $$PMI_{norm}(f_1, f_2) = \frac{PMI(f_1, f_2) - \log_2(P(f_1, f_2))}{\log_2(P(f_1)) - \log_2(P(f_1, f_2))}$$
    The source text contains a likely typo in the denominator bounds description versus the formula, but provides the formula above [S1]. The text states it is normalized by subtracting the lower bound and dividing by the difference between upper and lower bounds [S1].

*   **Opposite Information ($\delta$):** An inversion of normalized PMI to indicate complementary information [S1]:
    $$\delta(f_1, f_2) = 1 - PMI_{norm}(f_1, f_2)$$
    $\delta \approx 0$ for high information (correlated) pairs [S1]. $\delta \approx 1$ for low information (complementary/noise) pairs [S1]. High $\delta$ indicates regions where one modality complements the other [S1].

*   **Windowing Function ($\omega$):** Modulates opacity based on $\delta$ [S1]:
    $$\omega(\delta) = \max\left(\left|1 - \frac{\delta - \delta_{pos}}{0.5 \cdot \delta_{width}}\right|, 0\right)$$
    $\delta_{pos}$ defines the center position, and $\delta_{width}$ defines the spread of the accepted $\delta$ range [S1].

*   **Modified Opacity:**
    $$\alpha_{mod} = \alpha \cdot \omega(\delta)$$

**Parameters:**
*   $\delta_{pos}$: Center position for the $\delta$ windowing function. Defines the target $\delta$ value range for tissue selection [S1].
*   $\delta_{width}$: Width of the $\delta$ windowing function. Defines the spread of the $\delta$ value range accepted for a tissue [S1].

**Pitfalls:**
*   **Zero Joint Probability:** If $P(f_1, f_2) = 0$, PMI is defined as 0. The normalization formula handles this via the bounds, but explicit definition is required [S1].
*   **Noise:** Noise flattens the probability distribution but does not change the relation between probabilities, so $\delta$ is not affected by noise [S1].

## Subtopics

### [Information Theory-Based Multimodal Transfer Function Design](9731-information-theory-based-multimodal-transfer-function-design.md)
An automated method for designing multimodal transfer functions for two registered volume datasets $X$ and $Y$, using mutual information decomposition to guide color fusion and opacity optimization. It solves the problem of combining complementary information from different modalities (e.g., CT and MR) into a single coherent visualization where both inputs are represented at each voxel, rather than discarding one. It sets itself apart from manual methods by automating the design and from single-modality optimization methods by defining an information channel between two input data sets.

#### Information Maps
Information maps represent the informativeness associated with intensity values of input data sets by establishing an information channel between two registered input data sets [S2]. The relationship between two multimodal data sets is represented by a communication channel $X \to Y$ between random variables $X$ (input) and $Y$ (output) [S2]. The three basic components are the input distribution $p(X)$, the conditional probability matrix $p(Y|X)$, and the output distribution $p(Y)$ [S2]. Mutual information $I(X;Y)$ quantifies the amount of information transferred or shared between $X$ and $Y$ [S2].

## Operating characteristics
*   **Time Complexity:** Pre-processing complexity is dominated by histogram generation, which is $O(N)$ for $N$ points [S1]. Rendering complexity per sample point is $O(1)$ due to LUT lookups and simple arithmetic [S1].
*   **Memory Complexity:** Requires storage for four 2D LUTs. The exact memory footprint depends on the discretization resolution of the input and fused spaces, which is not given in the sources.
*   **Performance:** Enables real-time frame rates on graphics hardware because all processing steps (histogram generation, LUT population) can be executed efficiently, and the rendering loop consists only of fast lookups and arithmetic [S1].
*   **Strengths:** Reduces complex multi-dimensional transfer function design to an easy-to-understand 2D space [S1]. Provides better separation of different tissues by utilizing complementary information ($\delta$) [S1]. Automated design removes user interaction burden [S1]. Robust to noise in data sets [S1].
*   **Limitations:** Requires registered volume datasets [S1]. The normalization formula for PMI contains potential ambiguities in boundary conditions as noted in the source [S1].
*   **When to use:** Multimodal visualization where complementary information from different modalities (e.g., anatomical and functional) needs to be fused into a single coherent view [S1].

## Background
Originated in 2008 by M. Haidacher et al. in the paper "Information-based Transfer Functions for Multimodal Visualization" [S1]. The method builds on information theory concepts, specifically Shannon entropy and mutual information, to automate the design of transfer functions for multimodal data [S1]. It addresses the challenge of visualizing multiple registered datasets (such as CT and MRI) by fusing their values and gradients into a single representation while preserving complementary information through the $\delta$ metric [S1].

## Sources
[S1] Information-based Transfer Functions for Multimodal Visualization, https://doi.org/10.2312/vcbm/vcbm08/101-108, fetched 2026-10-26
[S2] Information Theory-Based Automatic Multimodal Transfer Function Design, https://doi.org/10.1109/jbhi.2013.2263227, fetched 2026-10-27

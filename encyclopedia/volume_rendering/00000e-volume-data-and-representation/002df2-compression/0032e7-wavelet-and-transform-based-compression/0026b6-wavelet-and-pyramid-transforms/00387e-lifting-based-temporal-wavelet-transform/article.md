# Lifting-Based Temporal Wavelet Transform

Also called: Memory-Constrained Lifting-Based Temporal Transform

## Overview
The Lifting-Based Temporal Wavelet Transform is a method for compressing volumetric data by applying a 1-D wavelet transform along the temporal axis of a volume dataset [S1]. It solves the problem of boundary artifacts and severe quality degradation that occur when independent Groups of Pictures (GOPs) are encoded separately in lossy decoding modes [S1]. Unlike standard block-based temporal transforms that require buffering entire GOPs, this method uses a memory-constrained lifting scheme to process long sequences continuously, avoiding artificial GOP boundaries [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of volume slices $S_0, S_1, \dots, S_{N-1}$, where each slice is a 2D array of voxel values [S1].
*   **Output:** Temporal wavelet coefficients (approximation and detail subbands) for the sequence [S1].

**Data Structures:**
*   **Buffer:** A finite buffer storing intermediate lifting coefficients [S1].
*   **Coefficients:** Arrays storing the low-pass (approximation) and high-pass (detail) coefficients generated at each lifting step [S1].

**Parameters:**
*   **Filter:** Daubechies 9/7 biorthogonal filters are specified [S1]. Shorter filters may be used to reduce memory, but 9/7 is the standard reference [S1].
*   **Decomposition Level ($L$):** The number of recursive decomposition levels [S1].
*   **Scaling Factors:** Scaling factors are applied to make the integer transform approximately unitary [S1]. A very simple approach to achieve this is to apply scaling by bit shifts, which requires each scaling factor to be some power of two [S1].

**Algorithm Steps:**
The transform is implemented using a standard five-step lifting process derived from the dual polyphase matrix factorization of the Daubechies 9/7 filters [S1].

1.  **Initialization:** Initialize the buffer with the current sample and prepare to receive future samples [S1].
2.  **Lifting Steps:** For each sample in the sequence, perform the five lifting steps [S1]. Each output coefficient depends on at most the current sample and the next four future samples, requiring a minimum buffer of five samples for a one-level decomposition [S1].
    *   The factorization is given by:
        $$
        \begin{bmatrix} H_0(z) & H_1(z) \end{bmatrix} = \begin{bmatrix} 1 & 0 \end{bmatrix} \begin{bmatrix} 1 & L_1(z) \end{bmatrix} \begin{bmatrix} 1 & 0 \end{bmatrix} \begin{bmatrix} 1 & L_2(z) \end{bmatrix} \begin{bmatrix} 1 & 0 \end{bmatrix} \begin{bmatrix} 1 & L_3(z) \end{bmatrix} \begin{bmatrix} 1 & 0 \end{bmatrix} \begin{bmatrix} 1 & L_4(z) \end{bmatrix} \begin{bmatrix} s_0 & 0 \end{bmatrix}
        $$
        where $L_1(z)$ through $L_4(z)$ are the lifting factors and $s_0$ is the final scaling factor [S1].
3.  **Buffer Management:** Maintain a buffer of intermediate coefficients [S1]. When approaching the end of a logical grouping (e.g., a GOP), buffer the intermediate coefficients from the lifting steps [S1]. Continue processing into the next GOP by fetching the necessary future samples from the beginning of the next GOP to complete the lifting steps for the tail of the previous GOP [S1]. This overlap-save approach ensures seamless continuity [S1].
4.  **Scaling:** Apply the scaling factor $s_0$ to the coefficients [S1]. The scaling factors are chosen as powers of two to allow efficient integer implementation via bit shifts [S1].
5.  **Output:** Emit the final low-pass and high-pass coefficients [S1].

**Buffer Size Calculation:**
The minimal number of images $N_L$ required to buffer for an $L$-level wavelet decomposition is calculated recursively [S1]:
$$
N_L = \lceil N_{L-1}/2 \rceil + 1
$$
with base case $N_0 = 1$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lifting_temporal_transform(slices, level=1):
    """
    Applies memory-constrained lifting-based temporal wavelet transform.
    slices: list of 2D arrays (volume slices)
    level: number of decomposition levels
    """
    # Calculate minimal buffer size for L-level decomposition [S1]
    n_buf = 1
    for _ in range(1, level + 1):
        n_buf = (n_buf + 1) // 2 + 1

    low_pass = []
    high_pass = []
    buffer = []

    for i, slice_data in enumerate(slices):
        # Buffer current slice data for temporal processing [S1]
        buffer.append(slice_data)

        # Process temporal sequence when buffer has enough samples for one-level decomposition [S1]
        if len(buffer) >= 5:
            # Extract temporal samples for one spatial coordinate
            # Apply 5-step lifting scheme [S1]
            # Step 1-4: Lifting operations L1(z) to L4(z)
            # Step 5: Scaling s0
            # Coefficients for Daubechies 9/7 lifting steps are standard [G].
            # Not given in the sources.
            lp, hp = apply_5_step_lifting(buffer)
            low_pass.append(lp)
            high_pass.append(hp)
            # Remove processed sample from buffer
            buffer.pop(0)

        # Buffer management for GOP boundaries [S1]
        # If approaching end of a logical group, store intermediate coefficients
        # to finish processing until coefficients from the next group are available.
        # This overlap-save approach ensures seamless continuity [S1].

    return low_pass, high_pass

def apply_5_step_lifting(temporal_samples):
    # Standard 5-step lifting structure for Daubechies 9/7 [S1]
    # L1: Predict odd from even
    # L2: Update even from odd
    # L3: Predict odd from even
    # L4: Update even from odd
    # Scale: s0
    # Returns low-pass and high-pass coefficients
    pass # Implementation details omitted as coefficients are not in sources [G]
```

**Edge Cases and Pitfalls:**
*   **Boundary Effects:** Independent coding of GOPs causes severe quality degradation at boundaries [S1]. The lifting scheme avoids this by overlapping processing across GOP boundaries [S1].
*   **Precision:** A very simple approach to make these transforms approximately unitary is to apply scaling by bit shifts, which requires each scaling factor to be some power of two [S1].
*   **Memory:** The buffer size grows with the decomposition level [S1]. For high levels, the buffer requirement $N_L$ must be carefully managed [S1].

## Subtopics

## Operating characteristics
*   **Memory Complexity:** The memory requirement is determined by the buffer size $N_L$, which grows logarithmically with the sequence length but is fixed for a given level $L$ [S1]. $N_L = \lceil N_{L-1}/2 \rceil + 1$ [S1].
*   **Time Complexity:** Linear with respect to the number of samples, as each sample is processed in a constant number of lifting steps (5 steps per level) [S1].
*   **Strengths:** Avoids boundary artifacts between GOPs; low memory footprint compared to full-sequence transforms; supports lossless and lossy compression [S1].
*   **Limitations:** Requires buffering future samples (look-ahead); complexity increases with decomposition level [S1].
*   **When to Use:** When compressing temporal sequences of volumes (e.g., 4D medical imaging) where boundary artifacts are unacceptable and memory is constrained [S1].

## Background
The method was proposed by Xiong et al. in 2003 as part of a lossy-to-lossless compression scheme for medical volumetric data [S1]. The specific application to temporal sequences in volumetric data addresses the limitations of independent GOP coding in video-like compression of volumes [S1].

## Sources
[S1] Lossy-to-lossless compression of medical volumetric data using three-dimensional integer wavelet transforms, https://doi.org/10.1109/tmi.2003.809585, fetched 2026-11-01

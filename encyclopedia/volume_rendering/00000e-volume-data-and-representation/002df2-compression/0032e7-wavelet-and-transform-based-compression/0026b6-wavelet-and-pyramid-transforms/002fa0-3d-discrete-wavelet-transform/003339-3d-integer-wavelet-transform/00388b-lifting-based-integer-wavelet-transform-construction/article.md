# Lifting-Based Integer Wavelet Transform Construction

Also called: 5/3 Integer Wavelet Transform, Integer Lifting Scheme, Integer Wavelet Transform via Lifting, Lifting-Based Integer Wavelet Transform, Rounding Lifting

## Overview
The Lifting-Based Integer Wavelet Transform (IWT) constructs a reversible, integer-to-integer wavelet transform by approximating traditional non-integer wavelet filters (such as the Daubechies 9/7) using the lifting scheme with rounding operations [S1, S2]. It solves the problem of perfect reconstruction in lossless compression by ensuring that input integers map to output integers, avoiding the precision loss and rounding errors inherent in floating-point transforms [S1, S2]. Unlike standard floating-point wavelet transforms, this method guarantees exact invertibility using finite-precision arithmetic, which is critical for medical image compression where diagnostic integrity must be preserved [S1, S2]. It sets itself apart from its parent, the general 3D Integer Wavelet Transform, by providing the specific constructive algorithm (split, predict, update, scale) that enables this integer property [S1].

## How it works
The method constructs the transform by decomposing the wavelet filter bank into a sequence of simple lifting steps. Each step involves a prediction (updating high-pass coefficients based on low-pass) and an update (updating low-pass coefficients based on high-pass), with rounding applied to ensure integer arithmetic [S1, S2].

### Inputs and Outputs
- **Input**: A 1D signal $x[n]$ (or a 2D/3D block of samples treated as 1D streams along axes).
- **Output**: Low-frequency coefficients $L[n]$ and high-frequency coefficients $H[n]$, both integers.

### Data Structures
The transform operates in-place or with minimal temporary storage. The lifting scheme interleaves low-pass and high-pass coefficients, allowing them to be available simultaneously [S1]. No complex data structures are required beyond the input array and temporary variables for the current sample and its neighbors.

### Steps
1.  **Split**: Divide the input signal $x[n]$ into even-indexed samples $x[2n]$ and odd-indexed samples $x[2n+1]$ [S2].
2.  **Predict**: Calculate the high-frequency coefficients $H[2n+1]$ by predicting the odd samples from their even neighbors and subtracting the prediction [S2].
3.  **Update**: Calculate the low-frequency coefficients $L[2n]$ by updating the even samples using the newly computed high-frequency coefficients [S2].
4.  **Scale (Optional/Variant)**: If unitary energy preservation is required, apply scaling. In integer implementations, this is often approximated via bit shifts or additional lifting steps to avoid real-number multiplication [S1].

### Formulas
The core 5/3 integer wavelet transform (often used as the standard for medical imaging) is defined by the following equations [S2]:

**Predict Step:**
$$H[2n+1] = x[2n+1] - \left\lfloor \frac{x[2n] + x[2n+2]}{2} \right\rfloor$$

**Update Step:**
$$L[2n] = x[2n] + \left\lfloor \frac{H[2n-1] + H[2n+1]}{4} \right\rfloor$$

Where:
- $\lfloor \cdot \rfloor$ denotes the rounding operator (round to nearest integer) [S2].
- $x[2n]$ and $x[2n+2]$ are the even neighbors of the odd sample $x[2n+1]$.
- $H[2n-1]$ and $H[2n+1]$ are the high-pass coefficients surrounding the even sample $x[2n]$.

For more complex filters like the Daubechies 9/7, the transform is approximated by applying the first four lifting steps of the 9/7 filter in integer form, followed by scaling steps [S1]. The scaling step, which traditionally involves multiplying low-pass coefficients by $s_0$ and high-pass by $s_1$ (where $s_0 s_1 = 2$), is replaced by integer-friendly operations such as bit shifts or additional lifting steps to maintain the integer property [S1].

### Parameters
- **Rounding**: Applied to every division in the predict and update steps to ensure integer results [S1, S2].
- **Decomposition Level**: The process is repeated recursively on the low-frequency sub-band $L[n]$ for subsequent levels until the desired decomposition depth is reached [S2].

### Pseudocode
The following Python-like pseudocode implements the 5/3 integer wavelet transform for a 1D signal. It assumes boundary handling is managed by extending the signal or ignoring boundary samples (edge cases are noted below).

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lifting_iwt_5_3(signal):
    """
    Performs a single level of 5/3 Lifting-Based Integer Wavelet Transform.
    
    Args:
        signal (list[int]): Input 1D signal of integers.
        
    Returns:
        tuple(list[int], list[int]): (low_freq_coeffs, high_freq_coeffs)
    """
    n = len(signal)
    # Ensure even length for simplicity; odd length handling is an edge case
    if n % 2 != 0:
        # [G] Pad with last element or truncate to handle odd lengths
        signal = signal[:-1] 
        n = len(signal)
        
    # Step 1: Split into even and odd indices
    # We will compute H and L in-place or using temporary arrays
    # H corresponds to odd indices: 1, 3, 5...
    # L corresponds to even indices: 0, 2, 4...
    
    high_freq = [0] * (n // 2)
    low_freq = [0] * (n // 2)
    
    # Step 2: Predict Step
    # H[2n+1] = x[2n+1] - floor((x[2n] + x[2n+2]) / 2)
    # Iterate over odd indices i = 1, 3, ..., n-1
    # Note: Boundary conditions for x[2n+2] when 2n+2 >= n need handling.
    # Standard approach: assume x[n] = x[n-1] or similar extension, or skip last odd sample.
    # Here we assume valid indices exist for neighbors.
    
    for i in range(1, n, 2):
        # Left neighbor (even)
        left = signal[i - 1]
        # Right neighbor (even)
        if i + 1 < n:
            right = signal[i + 1]
        else:
            # [G] Boundary handling: reflect or pad. 
            # Common simple approach: use left neighbor if right is out of bounds
            right = left 
            
        prediction = (left + right) // 2 # Integer division acts as floor for positive, but rounding is needed.
        # The source specifies floor of the average. In Python, // is floor division.
        # For negative numbers, floor(-1.5) is -2, while int(-1.5) is -1.
        # The source formula uses floor.
        
        high_freq[i // 2] = signal[i] - prediction
        
    # Step 3: Update Step
    # L[2n] = x[2n] + floor((H[2n-1] + H[2n+1]) / 4)
    # Iterate over even indices i = 0, 2, ..., n-2
    
    for i in range(0, n, 2):
        # Left high-pass neighbor
        if i - 1 >= 0:
            h_left = high_freq[(i - 1) // 2]
        else:
            # [G] Boundary handling: assume 0 or duplicate
            h_left = 0
            
        # Right high-pass neighbor
        if i + 1 < n:
            h_right = high_freq[(i + 1) // 2]
        else:
            # [G] Boundary handling: assume 0 or duplicate
            h_right = 0
            
        update_val = (h_left + h_right) // 4
        
        low_freq[i // 2] = signal[i] + update_val
        
    return low_freq, high_freq
```

### Edge Cases and Pitfalls
- **Boundary Conditions**: The formulas require neighbors outside the signal range (e.g., $x[-1]$ or $x[n]$). The sources do not specify the exact boundary extension method (e.g., symmetric, periodic, zero-padding). Implementers must choose a consistent method [G].
- **Rounding Direction**: The source specifies $\lfloor \cdot \rfloor$ (floor). In integer arithmetic, division truncates towards zero in many languages, which differs from floor for negative numbers. Correct implementation must use floor division [S2].
- **Scaling**: The standard 5/3 transform does not include scaling in the basic definition provided in [S2]. If unitary energy is required, scaling steps must be added, which complicates the integer property unless handled via bit shifts or additional lifting [S1].

## Subtopics

### [Reversible Denoising Lifting Scheme DWT](11260-reversible-denoising-lifting-scheme-dwt.md)
Reversible Denoising Lifting Scheme DWT (RDLS-DWT) replaces standard prediction and update lifting steps with denoising-aware steps to prevent noise propagation between subbands while maintaining perfect reversibility. It sets itself apart from standard Lifting-Based Integer Wavelet Transforms by integrating irreversible denoising filters into the lifting process, allowing the transform to adapt to signal characteristics without losing invertibility.

### Scaling by Lifting
Scaling by Lifting decomposes the scaling matrix into specific matrices and replaces the scaling process with four lifting steps, avoiding real-number multiplication [S1]. A key advantage is that it does not require more memory than a floating-point implementation because low-pass and high-pass samples are available simultaneously due to interleaving in lifting [S1].

### Truncated 5/3 Lifting Filter with Motion Compensation
This variant is an inter-slice filter based on motion compensation and the 5/3 truncated lifting filtering, used to reduce data energy efficiently in the z-direction [S2]. It applies different prediction techniques to reduce energy of obtained sub-bands. Each inter-slice block is either unfiltered or filtered by one of two prediction techniques: truncated 5/3 lifting (prediction step only) or motion compensation [S2].
- **Steps**: Perform motion compensation in the inter-slice (z) direction. Apply the 5/3 truncated lifting filter (realizing only the prediction step). Choose the minimum among three prediction errors ($E_1, E_2, E_3$) to determine the prediction error of the block $B[m, n]$ and its prediction method [S2].
- **Formulas**:
  - Unfiltered block prediction error: $E_1[m, n] = B[m, n]$ [S2].
  - Truncated 5/3 lifting transform prediction error: $E_2[m, n] = B[m, n] - \lfloor \frac{A[m, n] + C[m, n]}{2} \rfloor$, where $A, C$ are reference slices [S2].
  - Motion compensated prediction error: $E_3[m, n] = B[m, n] - A[m - d_m, n - d_n]$, where $(d_m, d_n)$ is the motion vector [S2].
- **Parameters**: Block size for motion compensation is $16 \times 16$ pixels. Search window size is variable, increasing in the next level of decomposition [S2].

## Operating characteristics
- **Time Complexity**: The lifting scheme is linear in time, $O(N)$, for a signal of length $N$, as each sample is processed a constant number of times per level [S1, S2].
- **Memory Complexity**: The method requires minimal additional memory. Because low-pass and high-pass coefficients are interleaved during the lifting process, they are available simultaneously, allowing in-place computation or minimal temporary storage [S1].
- **Performance**: The integer nature of the transform ensures lossless compression with no precision loss, making it suitable for medical imaging where exact reconstruction is mandatory [S1, S2]. The 5/3 variant is particularly efficient due to its simple integer arithmetic (shifts and adds) [S1].
- **Strengths**: Perfect reversibility, integer-to-integer mapping, low computational complexity, and suitability for lossless compression [S1, S2].
- **Limitations**: The approximation of non-integer filters (like 9/7) may result in slightly less optimal frequency localization compared to their floating-point counterparts [S1]. Boundary handling requires careful implementation to avoid artifacts [G].

## Background
The lifting-based integer wavelet transform was developed to address the difficulty of constructing integer wavelet transforms for lossless compression [S1]. Traditionally, integer wavelet transforms were not easy to construct, but the lifting scheme simplified this by allowing non-integer transforms to be approximated by integer versions through the addition of rounding to each lifting step [S1]. The 5/3 integer wavelet transform, derived from the lifting scheme, is widely used in medical image compression standards and research due to its simplicity and reversibility [S2]. The method has been extended to 3D and combined with motion compensation for volumetric medical data compression [S2].

## Sources
[S1] Lossy-to-lossless compression of medical volumetric data using three-dimensional integer wavelet transforms, https://doi.org/10.1109/tmi.2003.809585, fetched 2026-11-01
[S2] Multiplicative Multiresolution Decomposition for Lossless Volumetric Medical Images Compression, https://doi.org/10.3311/ppee.20256, fetched 2026-10-30

# WaveRange Compression

Also called: TYMIP-G7 compression workflow, WaveRange Compression for Global Weather Simulations, concatenated wavelet compression

## Overview
WaveRange Compression is a data compression workflow for 3D atmospheric simulation restart files that maximizes compression ratio by concatenating decomposed sub-domains into a single 3D array per field before applying a wavelet transform and range coding [S1]. It differs from independent sub-domain processing by leveraging global statistical properties to achieve higher compression, at the cost of increased memory usage and sequential execution requirements [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of binary files containing hydrodynamic fields from a domain-decomposed simulation. Specifically, $n_f = 12$ fields per file, stored in $N_{files}$ files (e.g., 1024 files for Yin/Yang grids) [S1]. Each file contains a sub-domain of size $254 \times 43 \times 55$ grid points in double precision [S1].
*   **Output:** A single binary file containing the encoded wavelet coefficients for each field [S1].

**Data Structures:**
1.  **Concatenated Array:** For each hydrodynamic field, all sub-domain subsets are merged into a single 3D array. For the reference dataset, this results in an array of size $4064 \times 2752 \times 55$ [S1].
2.  **Temporary Storage:** Working arrays for the wavelet transform and encoding require up to 6.4 GB of RAM in addition to the 4.6 GB input array storage [S1].

**Steps:**
1.  **Concatenation:** For each of the $n_f$ hydrodynamic fields, read the data from all sub-domain binary files and concatenate them into a single contiguous 3D array $V_{field}$ [S1].
2.  **Wavelet Transform:** Apply a separable 3D wavelet transform to $V_{field}$ to generate a set of coefficients $C$ [S1]. This decomposes the volume into approximation and detail subbands [G].
3.  **Quantization/Thresholding:** Quantize the coefficients based on a tolerance parameter $\varepsilon$. The maximum relative error $e_\infty$ is calculated as the maximum relative error over all data points [S1]. Note that $e_\infty$ saturates at $10^{-14}$ due to round-off errors, regardless of the threshold $\varepsilon$ [S1].
4.  **Range Coding:** Encode the quantized coefficients using range coding to produce the compressed bitstream [S1].
5.  **Serialization:** Write the encoded data for all fields into a single output binary file [S1].

**Formulas:**
The compressed file size $\Sigma_T$ (as a percentage of the original size) for global weather data is approximated by the linear fit:
$$ \Sigma_T = (-9.5 - 2.7 \log_{10} e_\infty) \times 100\% $$
where $e_\infty$ is the maximum relative error over all data points [S1].

**Parameters:**
*   **Tolerance ($\varepsilon$):** Controls the trade-off between compression ratio and numerical accuracy [S1].
    *   Critical threshold: $\varepsilon \ge 10^{-3}$ causes numerical instability during simulation restart [S1].
    *   Onset of instability: Noticeable deviations in wind speed begin at $\varepsilon = 10^{-4}$ [S1].

**Edge Cases and Pitfalls:**
*   **Numerical Instability:** Using a tolerance $\varepsilon \ge 10^{-3}$ makes it impossible to restart the simulation due to numerical instability [S1]. Even at $\varepsilon = 10^{-4}$, slight deviations in wind speed occur at the beginning of the simulation [S1].
*   **Memory Limits:** The concatenated approach requires significant RAM (4.6 GB for input + 6.4 GB for temporary/output arrays in the reference case) [S1].
*   **Round-off Saturation:** The relative error $e_\infty$ cannot be reduced below $10^{-14}$ due to floating-point round-off limits [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def wave_range_compress(input_files, num_fields, sub_dims, full_dims):
    # Initialize storage for concatenated fields
    full_volumes = [zeros(full_dims) for _ in range(num_fields)]
    
    # Step 1: Concatenation
    for file_path in input_files:
        sub_data = read_binary_file(file_path) # Returns array of shape (254, 43, 55, 12)
        # Determine placement coordinates based on grid decomposition layout
        x_off, y_off, z_off = get_subdomain_coords(file_path, input_files)
        for f in range(num_fields):
            full_volumes[f][x_off:x_off+sub_dims[0], 
                            y_off:y_off+sub_dims[1], 
                            z_off:z_off+sub_dims[2]] = sub_data[:, :, :, f]
            
    compressed_chunks = []
    # Step 2-4: Process each field sequentially
    for f in range(num_fields):
        coefficients = wavelet_transform_3d(full_volumes[f])
        quantized = quantize(coefficients, epsilon=1e-5)
        e_inf = calculate_max_relative_error(full_volumes[f], quantized)
        encoded = range_encode(quantized)
        compressed_chunks.append(encoded)
        
    return concatenate(compressed_chunks)

def zeros(shape):
    return [[[0.0 for _ in range(shape[2])] for _ in range(shape[1])] for _ in range(shape[0])]

def read_binary_file(path):
    import struct
    with open(path, 'rb') as f:
        data = f.read()
    # Parse 254*43*55*12 double-precision floats
    values = struct.unpack('d' * (254*43*55*12), data)
    # Reshape to 4D list
    return [[[[values[i*43*55*12 + j*55*12 + k*12 + l] 
              for l in range(12)] for k in range(55)] for j in range(43)] for i in range(254)]

def get_subdomain_coords(file_path, all_files):
    # Placeholder for grid-specific coordinate mapping logic
    # Returns (x_offset, y_offset, z_offset) based on file index
    return (0, 0, 0)

def wavelet_transform_3d(volume):
    # Apply separable 1D filter bank along each axis [G]
    # Returns approximation and detail subbands
    return volume

def quantize(coefficients, epsilon):
    # Threshold coefficients based on tolerance [G]
    return [[[[c if abs(c) > epsilon else 0.0 for c in row] for row in slice] for slice in band] for band in coefficients]

def range_encode(data):
    # Standard arithmetic/range coding step [G]
    return bytes()

def calculate_max_relative_error(original, quantized):
    # Reconstruct and compute L-infinity relative error
    reconstructed = inverse_wavelet_transform_3d(quantized)
    max_err = 0.0
    for i in range(len(original)):
        for j in range(len(original[0])):
            for k in range(len(original[0][0])):
                if abs(original[i][j][k]) > 1e-15:
                    err = abs(original[i][j][k] - reconstructed[i][j][k]) / abs(original[i][j][k])
                    if err > max_err:
                        max_err = err
    return max_err

def inverse_wavelet_transform_3d(coefficients):
    # Inverse separable filter bank [G]
    return coefficients

def concatenate(chunks):
    return b''.join(chunks)
```

## Subtopics

### Independent Sub-domain Processing
Processes each sub-domain file separately, allowing ideal parallel speedup but increasing compressed file size by ~2% due to lower compression ratios and local normalization [S1].

### Concatenated (United) Processing
Merges all sub-domains before transformation, yielding higher compression ratios but requiring sequential execution and high memory [S1].

## Operating characteristics
*   **Time Complexity:** Sequential processing of fields limits parallelization for the concatenated approach; independent processing allows ideal parallel speedup [S1].
*   **Memory Complexity:** High; requires storing the full concatenated 3D array in memory (4.6 GB input + 6.4 GB temporary/output for reference dataset) [S1].
*   **Compression Ratio:** Follows $\Sigma_T = (-9.5 - 2.7 \log_{10} e_\infty) \times 100\%$ [S1]. Heterogeneous fields with sparser wavelet transforms compress more efficiently than incompressible Navier-Stokes data [S1].
*   **Strengths:** High compression ratio for large-scale atmospheric simulations; handles heterogeneous fields efficiently [S1].
*   **Limitations:** High memory requirement; sequential processing bottleneck; numerical instability if tolerance is too high [S1].
*   **When to use:** When storage space is critical, memory is sufficient, and sequential processing overhead is acceptable [S1].
*   **When not to use:** When parallel processing speed is the primary constraint, memory is limited, or $\varepsilon \ge 10^{-3}$ is required [S1].

## Background
The method is also known as the TYMIP-G7 compression workflow [S1]. It addresses the need to store large 3D atmospheric datasets efficiently while maintaining numerical stability for simulation restarts [S1].

## Sources
[S1] WaveRange: wavelet-based data compression for three-dimensional numerical simulations on regular grids, https://doi.org/10.1007/s12650-021-00813-8, fetched 2026-10-29

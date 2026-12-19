# GPU-based FFT Convolution

Also called: CUDA FFT Convolution

## Overview
GPU-based FFT Convolution is a method for computing the matrix-vector product $Hx$ (convolution) efficiently on graphics hardware by leveraging CUDA's FFT library [S1, unofficial]. It solves the problem of high computational cost in large-kernel spatial convolutions by transforming inputs to the frequency domain, multiplying transforms, and inverse transforming, which is computationally economical for large kernels [S1, unofficial]. Unlike direct spatial convolution, it leverages the Convolution Theorem to reduce computational cost [G]. It builds on [GPU-based 2D FFT](841-gpu-based-2d-fft.md) by applying the FFT operations to both the input data and the filter [G].

## How it works
**Inputs and Outputs:**
- Input: Image data $x$ (size $N \times M$) and filter kernel $h$ (size $K \times K$, where $K \ll N$) [S1, unofficial].
- Output: Convolved result $y = Hx$ (same dimensions as $x$) [S1, unofficial].

**Data Structures:**
- Complex arrays store FFT buffers with real and imaginary parts interleaved or separate depending on library specifics [G].
- Plans manage forward and inverse FFT operations [S1, unofficial].

**Steps:**
1. Create and initialize plans for both forward and inverse FFT using CUDA's FFT library [S1, unofficial].
2. Pad the filter $h$ with zeros to match the dimensions of the input image $x$ [S1, unofficial]. Let the padded filter be $h_{\text{pad}}$.
3. Apply the forward FFT to the input data $x$ to obtain $X = \text{FFT}(x)$, and apply the forward FFT to the padded filter $h_{\text{pad}}$ to obtain $H_{\text{pad}} = \text{FFT}(h_{\text{pad}})$ [S1, unofficial].
4. Perform point-wise multiplication of the FFT of the input data and the FFT of the padded filter data: $Y = X \cdot H_{\text{pad}}$ [S1, unofficial].
5. Apply the inverse FFT on the result of the multiplication to obtain the scaled result $\lambda Hx$ [S1, unofficial]. The scaling factor $\lambda$ depends on the FFT implementation's normalization convention [G].
6. Write the result into global memory and eliminate the FFT plan [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gpu_fft_convolution(image, filter_kernel):
    N, M = image.shape
    # 1. Initialize FFT plans (library-specific setup)
    fwd_plan = allocate_plan((N, M))
    inv_plan = allocate_plan((N, M))
    # 2. Zero-pad filter to image dimensions
    padded_filter = np.zeros((N, M), dtype=complex)
    padded_filter[:filter_kernel.shape[0], :filter_kernel.shape[1]] = filter_kernel
    # 3. Forward FFT
    fft_image = np.fft.fft2(image, plan=fwd_plan)
    fft_filter = np.fft.fft2(padded_filter, plan=fwd_plan)
    # 4. Point-wise multiplication
    fft_product = fft_image * fft_filter
    # 5. Inverse FFT
    result_scaled = np.fft.ifft2(fft_product, plan=inv_plan)
    # 6. Write to global memory and destroy plans
    global_memory = result_scaled.real.copy()
    free_plan(fwd_plan)
    free_plan(inv_plan)
    return global_memory
```

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point precision errors may accumulate during FFT and inverse FFT operations [G].
- **Boundaries:** Zero-padding assumes periodic boundary conditions; artifacts may occur if the filter is not sufficiently small or if the image has sharp edges [G].
- **Degenerate Input:** Empty or zero-sized images/filters should be handled explicitly [G].

## Subtopics

### [Frequency Domain Convolution](6341-frequency-domain-convolution.md)
Frequency Domain Convolution is a blurring technique that applies energy-specific point-spread functions (PSFs) to monoenergetic sub-images via convolution before summing, assuming normally-incident, isoplanatic, and isotropic detector response. It is chosen when energy-specific blurring is required for monoenergetic sub-images [G]. It differs from siblings by focusing on energy-specific PSF application before summation rather than direct spatial filtering [G].

## Operating characteristics
- **Time Complexity:** $O(N \log N)$ for an $N \times N$ image, significantly faster than $O(N^2 K^2)$ for direct convolution when $K$ is large [G].
- **Memory Complexity:** $O(N^2)$ for storing the image and padded filter [G].
- **Measured Performance:** Performance depends on the CUDA FFT library implementation and hardware capabilities [G]. Large kernels benefit more from FFT-based approaches [G].
- **Scaling:** Scales well with image size due to the logarithmic complexity of FFT [G].
- **Strengths:** Efficient for large kernels; leverages GPU parallelism [G].
- **Limitations:** Overhead for small kernels; boundary artifacts from zero-padding [G].
- **When to Use:** Large-kernel convolutions in volume rendering or image processing [G].
- **When Not to Use:** Small kernels where direct convolution is faster; real-time applications with strict latency constraints [G].

## Background
The method originated from the use of CUDA's FFT library developed by V Podlozhnyuk [S1, unofficial]. It is used in compressive volume rendering and other image processing applications where convolution is a bottleneck [S1, unofficial].

## Sources
[S1] GPU-based Compressive Volume Rendering, https://doi.org/10.11575/prism/5366, fetched 2026-10-26 (unofficial)

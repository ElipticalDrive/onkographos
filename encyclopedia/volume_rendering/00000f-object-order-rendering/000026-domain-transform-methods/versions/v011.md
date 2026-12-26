# Domain-transform methods
## Overview
Domain-transform methods solve the high computational complexity of spatial-domain ray casting by transforming volumetric data into an alternative domain (typically the frequency domain), extracting a projection slice from that transformed representation, and transforming the result back to the spatial domain to generate the final image [S1, S2, unofficial][S3]. They are distinguished from direct and indirect volume rendering by operating in an alternative domain from which a projection is directly generated [S3].

## Shared principles
All methods in this family follow a three-stage pipeline: Global Transformation, Slice Extraction, and Inverse Transformation [S1, unofficial][S3].

1.  **Global Transformation:** The input 3D scalar volume $f(x, y, z)$ is transformed from the spatial domain into an alternative domain, most commonly the frequency domain, using a global transform such as the Discrete Fourier Transform (DFT) or Discrete Hartley Transform (DHT) [S1, unofficial][S3]. This step is performed once as a pre-processing operation [S1, unofficial].
2.  **Slice Extraction:** A 2D slice is extracted from the transformed 3D data corresponding to the desired viewing direction [S1, unofficial][S3]. In the frequency domain, this corresponds to the Projection-Slice Theorem, where a projection of the volume along a direction $V$ is equivalent to a central slice of the 3D spectrum perpendicular to $V$ [S1, S2, unofficial]. Not given in the sources.
3.  **Inverse Transformation:** The extracted 2D slice is transformed back into the spatial domain using the inverse of the global transform (e.g., 2D Inverse Fourier Transform) to produce the final 2D projection image [S1, unofficial][S3].

**Complexity:** Computational complexity is $O(N^2)$ for the projection, disregarding the one-time 3D Fourier transformation pre-processing step [S1, unofficial].

**Limitations:** These methods do not allow an interactive modification of any display parameter other than the viewing direction [S1, unofficial].

## Subtopics

### [Fourier Projection-Slice Volume Rendering](824-fourier-projection-slice-volume-rendering.md)
An indirect volume rendering technique that generates attenuation-only projections of a 3D scalar volume by exploiting the Fourier projection-slice theorem. It sets itself apart from [Frequency Domain Volume Rendering](952-frequency-domain-volume-rendering.md) by focusing on the theoretical basis of the projection-slice theorem for fast attenuation-only projection rather than a practical rendering pipeline. It is chosen when high-speed, attenuation-only X-ray-like projections are required.

### [GPU-based 2D FFT](841-gpu-based-2d-fft.md)
A hardware-accelerated method for computing the discrete Fourier transform of a 2D array by exploiting transform separability and GPU parallel processing. It sets itself apart from CPU-based implementations by mapping iterative butterfly operations directly to fragment shaders using ping-pong buffer swapping. It is chosen to accelerate the inverse transformation stage of domain-transform methods on modern graphics hardware.

### [Hartley Transform for Memory Reduction](895-hartley-transform-for-memory-reduction.md)
A frequency-domain technique that replaces the standard DFT with the Discrete Hartley Transform (DHT) to map real-valued spatial data directly to real-valued spectra. It sets itself apart from Fourier-based methods by eliminating complex number arithmetic and avoiding Hermitian symmetry handling during slice extraction. It is chosen when memory bandwidth and storage are critical constraints.

### [Frequency Domain Volume Rendering](952-frequency-domain-volume-rendering.md)
A method that transforms scalar data into the frequency domain, extracts a 2D projection slice, and inverse-transforms it to produce the final image. It sets itself apart from standard spatial projection methods by decoupling rendering performance from dataset resolution, relying instead on the projection slice resolution. It is chosen for large volumetric datasets where interactive view changes are needed without reprocessing the entire volume.

### [Domain Repetition](1218-domain-repetition.md)
A technique to create infinite repetitions of an object in space by wrapping coordinates using modulo arithmetic. It sets itself apart from primitive blending by creating hard, periodic boundaries via modulo arithmetic. It is chosen for rendering infinite tiling or periodic structures without increasing geometric complexity.

### [Fourier Transform](2288-fourier-transform.md)
A classical multiresolution decomposition method that maps a signal from the spatial domain to the frequency domain. It sets itself apart from real-valued alternatives like the Hartley Transform by using complex exponentials, which necessitates specific handling for boundary artifacts and aliasing. It is chosen as the foundational mathematical tool for frequency-domain volume rendering.

### [Translation-invariant Fluorescence Rendering via Fourier Convolution](5085-translation-invariant-fluorescence-rendering-via-fourier-con.md)
A method that renders 3D fluorescence microscopy images by convolving a parameterized fluorophore density with a translation-invariant Point Spread Function (PSF) in the Fourier domain. It sets itself apart from standard volume rendering by modeling physical optical blurring and enabling gradient-based inference of shape and optical properties. It is chosen for differentiable 3D image synthesis and microscope parameter optimization.

### [DCT-based Volume Rendering](5396-dct-based-volume-rendering.md)
A technique for rendering large volumetric datasets that exceed main memory capacity by compressing data using the Discrete Cosine Transform (DCT) and decoding it during rendering. It sets itself apart from Hartley Transform for Memory Reduction by requiring on-demand decompression of data blocks before rendering. It is chosen for out-of-core rendering of massive time-series data.

### [Hartley Transform](6324-hartley-transform.md)
A real-valued integral transform that maps a real input function to a real spectrum, serving as an alternative to the complex DFT. It sets itself apart from Fourier-based methods by using the $\cos + \sin$ kernel instead of the complex exponential, avoiding complex arithmetic for real-valued signals. It is chosen when real-valued spectral representations are preferred for simplicity and memory efficiency.

### [Frequency-Domain Methods](9801-frequency-domain-methods.md)
A method that represents 4D spacetime volumetric data as a superposition of Fourier basis functions, using CANDECOMP/PARAFAC (CP) tensor decomposition to factorize the frequency representation. It sets itself apart from spatial decomposition approaches by operating orthogonally in the frequency domain. It is noted as a failed design due to visual artifacts and computational inefficiency, but serves as a theoretical exploration of 4D frequency representation.

### Projection-Slice Inverse FFT Reconstruction
A CUDA-based implementation detail for the inverse transformation step in domain-transform methods [S4, unofficial].
* **Step:** Bind the input spectral projection-slice (cudaArray) to a 2D texture object `inTex`. Create a 2D CUFFT plan: `cufftPlan2d(&fftPlan, imgWidth, imgHeight, CUFFT_C2C)`. Execute inverse 2D FFT: `cufftExecC2C(fftPlan, fftInput, fftOutput, CUFFT_INVERSE)`. Launch `fftShift2D_Kernel` on `outputTextureImage` to center frequencies [S4, unofficial].
* **Parameter:** `fScaleFactor`: normalization divisor for FFT output magnitude (typically 1 or W*H) [S4, unofficial].
* **Code:**
  ```cpp
  cutilSafeCall(cudaBindTextureToArray(inTex, inputSpectSlice)); // [S4, unofficial]
  ProcessCUDA <<< fGrid, fBlock >>> (imgWidth, imgHeight, fftInput); // [S4, unofficial]
  cufftPlan2d(&fftPlan, imgWidth, imgHeight, CUFFT_C2C); // [S4, unofficial]
  cufftExecC2C(fftPlan, fftInput, fftOutput, CUFFT_INVERSE); // [S4, unofficial]
  TransferData <<< fGrid, fBlock >>> (fftOutput, outputImage, TempArray, imgWidth, imgHeight, ScaleFactor); // [S4, unofficial]
  fftShift2D_Kernel <<< dimGrid, dimBlock >>> (outputImage, TempArray, imgWidth); // [S4, unofficial]
  ```
  [S4, unofficial]

## Background
A third category, fourier-space techniques, has been introduced to also include algorithms which work in the frequency domain [S1, unofficial]. The basic idea is to compute the 3D Fourier transformation of the entire volume in a pre-processing step, extract a slice image in frequency domain, and transform it back into the spatial domain by the use of the 2D inverse fourier transformation [S1, unofficial]. The main advantage of fourier-space techniques is their computational complexity $O(N^2)$, disregarding the 3D fourier transformation which is computed once in a pre-processing step [S1, unofficial]. The major drawback of fourier-space techniques however is that they do not allow an interactive modification of any display parameter other than the viewing direction [S1, unofficial]. The technique is also known as "domain volume rendering" in broader classifications, encompassing compression and wavelet domains as well [S3].

## Sources
[S1] Volume rendering techniques for general purpose graphics hardware, https://opus4.kobv.de/opus4-fau/files/9/Dissertation.pdf, fetched 2026-10-26 (unofficial)
[S2] Medical Visualization & Volume Rendering, https://sbme-tutorials.github.io/2019/CG/notes/7-week7.html, fetched 2026-10-27 (unofficial)
[S3] Volume visualization, https://dl.acm.org/doi/pdf/10.1145/234313.234383, fetched 2026-11-01
[S4] marwan-abdellah/cuFVR, https://github.com/marwan-abdellah/cuFVR, fetched 2026-10-26 (unofficial)

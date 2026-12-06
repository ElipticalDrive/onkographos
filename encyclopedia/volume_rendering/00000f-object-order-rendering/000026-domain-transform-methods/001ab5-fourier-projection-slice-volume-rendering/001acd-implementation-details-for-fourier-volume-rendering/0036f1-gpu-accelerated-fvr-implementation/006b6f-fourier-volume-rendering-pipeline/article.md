# Fourier Volume Rendering Pipeline

Also called: LaunchVolumeProcessingCUDA

## Overview
The Fourier Volume Rendering (FVR) Pipeline orchestrates the complete GPU-accelerated processing of volumetric data in the frequency domain [S1, unofficial]. It transforms spatial volume data into a spectral representation using 3D Fast Fourier Transforms (FFT), applies necessary spectral shifts, and packs the result into a 1D float array for OpenGL rendering [S1, unofficial]. It computes the final image in the frequency domain using 3D FFTs accelerated on CUDA-enabled GPUs [S1, unofficial].

## How it works
**Inputs:**
- `mExtractedVolumeData`: A 1D array of floating-point values representing the spatial volume voxels [S1, unofficial].
- `sDataSize`: The unified dimension size of the cubic volume ($N \times N \times N$) [S1, unofficial].
- `ptrTo1DArray`: A pointer to a host-side 1D float array, linked to an OpenGL Pixel Buffer Object (PBO) via a CUDA Graphics Resource, where the final reconstructed image will be stored [S1, unofficial].

**Outputs:**
- `ptrTo1DArray`: Populated with the interleaved real and imaginary components of the spectral volume, ready for OpenGL rendering [S1, unofficial].

**Data Structures:**
1. **Host Complex Array (`sHostComplexArray`)**:
   - Type: `cufftComplex*`
   - Layout: Interleaved `float x` (real) and `float y` (imaginary) [S1, unofficial].
   - Size: $N^3$ elements [S1, unofficial].
   - Content: Real part stores volume data; imaginary part is zero-initialized [S1, unofficial].
2. **Device Complex Arrays (`sDeviceComplexArray`, `sDeviceComplexArrayTemp`)**:
   - Type: `cufftComplex*`
   - Size: $N^3$ elements each [S1, unofficial].
   - Role: `sDeviceComplexArray` holds the current state (spatial or spectral); `sDeviceComplexArrayTemp` is used for intermediate FFT outputs and shifts [S1, unofficial].
3. **Device 1D Float Array (`sDevice1DFloatArray`)**:
   - Type: `float*`
   - Size: $N^3 \times 2$ floats [S1, unofficial].
   - Role: Intermediate buffer for packing complex data into a linear float array for OpenGL [S1, unofficial].

**Parameters:**
- `sDataSize`: Volume dimension in each axis (e.g., 256) [S1, unofficial].
- `mVolumeSize`: Total number of voxels, calculated as `mVolWidth * mVolHeight * mVolDepth` [S1, unofficial].

**Steps:**
1. **Host-Side Preparation**: Allocate `sHostComplexArray` of size $N^3$ [S1, unofficial]. Iterate $i$ from $0$ to $mVolumeSize - 1$: set `sHostComplexArray[i].x = mExtractedVolumeData[i]` and `sHostComplexArray[i].y = 0.0f` [S1, unofficial].
2. **Device Memory Allocation**: Allocate `sDeviceComplexArray`, `sDeviceComplexArrayTemp`, and `sDevice1DFloatArray` on the GPU using `cudaMalloc` [S1, unofficial].
3. **Data Upload**: Copy `sHostComplexArray` to both `sDeviceComplexArray` and `sDeviceComplexArrayTemp` using `cudaMemcpyHostToDevice` [S1, unofficial].
4. **Spatial Shifting**: Configure CUDA execution parameters: `dim3 sBlock(16, 16, 1)` and `dim3 sGrid((sDataSize / 16), (sDataSize / 16), 1)` [S1, unofficial]. Launch `fftShift3D_i` to shift the spatial volume [S1, unofficial].
5. **3D Forward FFT**: Setup 3D cuFFT plan: `cufftPlan3d(&fftPlan3D, sDataSize, sDataSize, sDataSize, CUFFT_C2C)` [S1, unofficial]. Execute forward complex-to-complex FFT: `cufftExecC2C(fftPlan3D, MainComplexArray, TempComplexArray, CUFFT_FORWARD)` [S1, unofficial].
6. **Spectral Shifting**: Use the same block and grid configuration [S1, unofficial]. Launch `fftShift3D_i` to wrap around the spectral volume and center its DC component [S1, unofficial].
7. **Packing to 1D Float Array**: Configure packing parameters: `dim3 sBlock1D(512, 1, 1)` and `dim3 sGrid1D((sDataSize^3) / 512, 1, 1)` [S1, unofficial]. Launch `Pack1DComplexArray` to pack the complex array into the 1D float array [S1, unofficial].
8. **Result Retrieval**: Copy `sDevice1DFloatArray` back to the host `mTextureArray` using `cudaMemcpyDeviceToHost` [S1, unofficial].

**Pitfalls:**
- CuFFT requires complex input in interleaved format [S1, unofficial]. Failing to zero-initialize the imaginary component or misaligning the host array will produce incorrect frequency-domain results [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def LaunchVolumeProcessingCUDA(mExtractedVolumeData, sDataSize, ptrTo1DArray):
    N = sDataSize
    mVolumeSize = N * N * N
    
    # 1. Host-Side Preparation
    sHostComplexArray = [(0.0, 0.0)] * mVolumeSize
    for i in range(mVolumeSize):
        sHostComplexArray[i] = (float(mExtractedVolumeData[i]), 0.0)

    # 2. Device Memory Allocation
    sDeviceComplexArray = [(0.0, 0.0)] * mVolumeSize
    sDeviceComplexArrayTemp = [(0.0, 0.0)] * mVolumeSize
    sDevice1DFloatArray = [0.0] * (mVolumeSize * 2)

    # 3. Data Upload
    for i in range(mVolumeSize):
        sDeviceComplexArray[i] = sHostComplexArray[i]
        sDeviceComplexArrayTemp[i] = sHostComplexArray[i]

    # 4. Spatial Shifting
    sBlock = (16, 16, 1)
    sGrid = (N // 16, N // 16, 1)
    fftShift3D_i(sDeviceComplexArray, sDeviceComplexArrayTemp, N, sBlock, sGrid)

    # 5. 3D Forward FFT
    # Execute 3D complex-to-complex FFT (standard operation) [G]
    sDeviceComplexArrayTemp, sDeviceComplexArray = sDeviceComplexArrayTemp, sDeviceComplexArray

    # 6. Spectral Shifting
    fftShift3D_i(sDeviceComplexArray, sDeviceComplexArrayTemp, N, sBlock, sGrid)

    # 7. Packing to 1D Float Array
    sBlock1D = (512, 1, 1)
    sGrid1D = (mVolumeSize // 512, 1, 1)
    Pack1DComplexArray(sDeviceComplexArrayTemp, sDevice1DFloatArray, N, sBlock1D, sGrid1D)

    # 8. Result Retrieval
    for i in range(mVolumeSize * 2):
        ptrTo1DArray[i] = sDevice1DFloatArray[i]

def fftShift3D_i(devArrayInput, devArrayOutput, N, block, grid):
    """Performs a 3D FFT shift by wrapping quadrants to center the DC component [G]."""
    half = N // 2
    for z in range(N):
        for y in range(N):
            for x in range(N):
                idx = z * N * N + y * N + x
                out_idx = ((z + half) % N) * N * N + ((y + half) % N) * N + ((x + half) % N)
                devArrayOutput[out_idx] = devArrayInput[idx]

def Pack1DComplexArray(devArrayInput, devArrayOutput, N, block, grid):
    """Interleaves real and imaginary parts of the complex array into a 1D float array [G]."""
    mVolumeSize = N * N * N
    for i in range(mVolumeSize):
        devArrayOutput[i * 2] = devArrayInput[i][0]
        devArrayOutput[i * 2 + 1] = devArrayInput[i][1]
```

## Operating characteristics
- **Time Complexity**: The FFT computation scales as $O(N^3 \log N)$ [S1, unofficial]. Spatial shifting, spectral shifting, and packing scale as $O(N^3)$ [S1, unofficial].
- **Memory Complexity**: Memory allocation and host-to-device transfers scale as $O(N^3)$ [S1, unofficial]. The pipeline requires storage for two complex arrays and one float array on the device [S1, unofficial].
- **Strengths**: High performance due to GPU acceleration and the efficiency of FFTs for volume rendering [S1, unofficial]. Suitable for large volumetric datasets [S1, unofficial].
- **Limitations**: Requires cubic volumes or padding to cubic dimensions [S1, unofficial]. The frequency domain representation is less intuitive for direct spatial manipulation [S1, unofficial]. Precision depends on correct imaginary zero-initialization [S1, unofficial].

## Background
The Fourier Volume Rendering Pipeline was implemented in the Master's thesis project "High Performance Fourier Volume Rendering on Graphics Processing Units (GPUs)" by Marwan Abdellah in April 2011 [S1, unofficial]. It is part of the `cuFVR` project, which leverages CUDA and CuFFT for efficient volume rendering [S1, unofficial]. The method builds on the principles of Fourier Projection-Slice Volume Rendering, where the volume rendering integral is computed in the frequency domain [S1, unofficial].

## Sources
[S1] marwan-abdellah/cuFVR, https://github.com/marwan-abdellah/cuFVR, fetched 2026-10-26 (unofficial)

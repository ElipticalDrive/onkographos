# 3D Pyramid Compressor

Also called: 3D pyramid coder, 3D pyramid compressor project

## Overview
The 3D Pyramid Compressor is a lossy compression technique for confocal microscopic image sequences that treats a stack of 2D slices as a 3D volume, exploiting multi-dimensional redundancy using a 3D differential image pyramid structure combined with vector quantization (VQ) [S1, unofficial]. Unlike video coders that use motion compensation for planar motion, this method exploits static 3D spatial correlation in microscopy data where planar motion is not the generating physical process [S1, unofficial]. It builds on [3D Volume Data Compression](8638-3d-volume-data-compression.md) by generalizing 2D pyramid schemes to 3D, extracting vectors from the differential pyramid to reduce entropy [S1, unofficial].

## How it works
**Inputs:** A stack of 2D images (e.g., confocal microscopy slices) of size $W \times H$ with $D$ depth slices [S1, unofficial].
**Outputs:** Compressed bitstream containing VQ indices for the differential pyramid levels [S1, unofficial].

**Data Structures:**
1. **Image Pyramid (IP):** A list of $N$ levels [S1, unofficial]. Level $i$ has dimensions $W_i \times H_i \times D_i$, where $W_0=W, H_0=H, D_0=D$ [S1, unofficial]. Each subsequent level is shrunk by scale factor $s=8$ in 3D (dimensions divided by 2 in each axis) [S1, unofficial].
2. **Differential Pyramid (DP):** A list of $N$ levels [S1, unofficial]. $DP_i$ has the same dimensions as $IP_i$ [S1, unofficial].
3. **Vector Quantizer:** A codebook mapping $k$-dimensional vectors to indices [S1, unofficial]. Typical vector shapes are $2 \times 2 \times 2$ or $4 \times 4 \times 2$ (width $\times$ height $\times$ depth), though the choice is programmable [S1, unofficial].

**Parameters:**
* $N$: Number of pyramid levels [S1, unofficial].
* $s$: Scale factor [S1, unofficial]. $s=8$ for 3D (shrinking by factor 2 in x, y, z) [S1, unofficial].
* $L$: Pyramid level index, $0$ (top/coarsest) to $N-1$ (bottom/finest) [S1, unofficial].

**Steps:**
1. **Read Input:** Read the stack of 2D images sequentially into a 3D array $V$ of size $W \times H \times D$ [S1, unofficial].
2. **Construct Image Pyramid (IP):** Set $IP_{N-1} = V$ [S1, unofficial]. For $i = N-2$ down to $0$, compute $IP_i = Fshrink(IP_{i+1})$ [S1, unofficial]. $Fshrink$ maps each voxel at level $i+1$ to 8 voxels at level $i$ (inverse of expansion), typically using nearest neighbor, bilinear, or bi-cubic interpolation [S1, unofficial].
3. **Compute Differential Pyramid (DP):** For the bottom level ($i = N-1$), set $DP_{N-1} = IP_{N-1}$ [S1, unofficial]. For upper levels ($i = N-2$ down to $0$), compute $DP_i = IP_i - Fexpand(IP_{i-1})$ [S1, unofficial]. $Fexpand$ enlarges the image size by factor 8 in 3D (upsampling by factor 2 in each axis) [S1, unofficial].
4. **Vector Quantization:** For each level $i$ from $N-1$ down to $0$, partition $DP_i$ into non-overlapping vectors of shape $w \times h \times d$ (e.g., $2 \times 2 \times 2$) [S1, unofficial]. For each vector, find the closest codeword in the VQ codebook and store the index [S1, unofficial]. The sources mention introducing VQ with quantization noise feedback to mitigate error magnification, but do not provide the specific feedback algorithm details [S1, unofficial].
5. **Reconstruction (Decoder):** For the top level ($i=0$), set $IP'_0 = DP'_0$ [S1, unofficial]. For upper levels ($i=1$ to $N-1$), compute $DP'_i = VQ^{-1}(Indices_i)$ and $IP'_i = DP'_i + Fexpand(IP'_{i-1})$ [S1, unofficial]. The final reconstructed volume is $IP'_{N-1}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compress_3d_pyramid(volume, N, s=8, vector_shape=(2, 2, 2)):
    ip = [None] * N
    ip[N - 1] = volume
    for i in range(N - 2, -1, -1):
        ip[i] = downsample_3d(ip[i + 1], factor=2)
    dp = [None] * N
    dp[N - 1] = ip[N - 1]
    for i in range(N - 2, -1, -1):
        dp[i] = ip[i] - upsample_3d(ip[i - 1], factor=2)
    indices = [None] * N
    for i in range(N - 1, -1, -1):
        vectors = extract_vectors(dp[i], vector_shape)
        indices[i] = [find_closest(v, codebook) for v in vectors]
    return indices

def reconstruct_3d_pyramid(indices, N, s=8, vector_shape=(2, 2, 2)):
    ip = [None] * N
    dp = [None] * N
    dp[0] = decode_vq(indices[0], codebook, vector_shape)
    ip[0] = dp[0]
    for i in range(1, N):
        dp[i] = decode_vq(indices[i], codebook, vector_shape)
        ip[i] = dp[i] + upsample_3d(ip[i - 1], factor=2)
    return ip[N - 1]

# Helper definitions [G]
def downsample_3d(arr, factor):
    return arr[::factor, ::factor, ::factor]
def upsample_3d(arr, factor):
    out = np.empty((arr.shape[0]*factor, arr.shape[1]*factor, arr.shape[2]*factor), dtype=arr.dtype)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            for k in range(arr.shape[2]):
                out[i*factor:(i+1)*factor, j*factor:(j+1)*factor, k*factor:(k+1)*factor] = arr[i, j, k]
    return out
def extract_vectors(arr, shape):
    return [arr[x:x+shape[0], y:y+shape[1], z:z+shape[2]]
            for x in range(0, arr.shape[0], shape[0])
            for y in range(0, arr.shape[1], shape[1])
            for z in range(0, arr.shape[2], shape[2])]
def find_closest(vector, codebook):
    return min(range(len(codebook)), key=lambda idx: np.linalg.norm(vector - codebook[idx]))
def decode_vq(indices, codebook, shape):
    vectors = [codebook[idx] for idx in indices]
    out = np.zeros((len(vectors) * shape[0], len(vectors) * shape[1], len(vectors) * shape[2]))
    for idx, v in enumerate(vectors):
        x, y, z = divmod(idx, len(vectors) * shape[1])
        y, z = divmod(y, shape[1])
        out[x*shape[0]:(x+1)*shape[0], y*shape[1]:(y+1)*shape[1], z*shape[2]:(z+1)*shape[2]] = v
    return out
```

**Formula:**
The number of pixels (voxels) in the pyramid is given by the geometric series:
$$ NumOfPixels_{pyramid} = \left(1 + \frac{1}{s} + \frac{1}{s^2} + \dots + \frac{1}{s^{L-1}}\right) NumOfPixels_{original} $$
where $L$ is the pyramid level and $s$ is the scale factor ($s=8$ for 3D) [S1, unofficial].

**Pitfalls:**
* Quantization errors in upper pyramid levels are magnified during reconstruction because $Fexpand$ enlarges the image size [S1, unofficial]. An error at the top corrupts 8 pixels in 3D per expansion step (or 16 in 2D) [S1, unofficial].
* The histogram of the DP is highly peaked around zero, allowing advanced entropy coding to take advantage [S1, unofficial].

## Operating characteristics
* **Redundancy:** The 3D pyramid structure is redundant [S1, unofficial]. For scale factor $s=8$, the redundancy is $1/7$ of the original data size [S1, unofficial].
* **Performance:** The method is designed for confocal microscopic image sequences where 3D spatial correlation is high [S1, unofficial].
* **Strengths:** Exploits static 3D spatial correlation better than video coders that rely on planar motion compensation, which is not the generating physical process in microscopy [S1, unofficial].
* **Limitations:** Quantization errors propagate and magnify from top to bottom levels, potentially degrading quality at high compression ratios [S1, unofficial].
* **When to use:** Confocal microscopy data with high 3D correlation [S1, unofficial].
* **When not to use:** Video or data with significant planar motion [S1, unofficial].

## Background
The 3D Pyramid Compressor was developed for confocal laser scanning microscopy (CLSM) data, which generates large (>100Mb) 3D volumetric image data [S1, unofficial]. The basic concept was presented in a project funded by Scottish Enterprise [S1, unofficial]. It extends Burt and Adelson's 1983 pyramid coder, which introduced quantization into the image pyramid structure for multi-resolution lossy compression [S1, unofficial]. The 3D version generalizes the $Fshrink$ and $Fexpand$ operations to 3D voxel data, where each voxel maps to 8 voxels, reducing redundancy compared to 2D [S1, unofficial].

## Sources
[S1] Confocal microscopic image sequence compression using vector quantization and 3D pyramids, http://eprints.gla.ac.uk/3795/1/confocal_image_sequence.pdf, fetched 2026-10-30 (unofficial)

# Optimal Linear Volumetric Predictor with Truncated Huffman Coding

Also called: DPCM with Huffman Coding, DPCM-Huffman, Predictive Huffman Coding for Volumes, Volume DPCM with Huffman Coding, compvox algorithm, volumetric DPCM with optimal coefficients, 差值编码与霍夫曼编码结合

## Overview
This method is a lossless compression algorithm for 3D volume data that exploits spatial coherence by predicting voxel values from previously encoded neighbors and encoding the difference (residual) using a truncated Huffman code [S1, unofficial]. It sets itself apart from generic compressors (like gzip or zip) by explicitly removing spatial redundancy through a causal linear predictor derived from the data's global statistics, rather than relying solely on statistical redundancy removal [S1, unofficial]. It builds on [DPCM with Huffman Coding](16225-dpcm-with-huffman-coding.md) by specifying the optimal calculation of predictor coefficients via the Yule-Walker equations and the use of truncated Huffman coding to manage codebook size for large alphabets [S1, unofficial].

## How it works
The algorithm operates in two phases: coefficient estimation and encoding/decoding. It assumes the volume data is wide-sense stationary to derive optimal predictor coefficients [S1, unofficial].

### Inputs and Outputs
- **Input**: A 3D volume array $v(x, y, z)$ of size $X \times Y \times Z$. The source specifies 16-bit voxels, implying difference values $d(x, y, z)$ range from $-66535$ to $65536$, resulting in an alphabet size $L = 131,071$ [S1, unofficial].
- **Output**: A compressed bitstream containing the Huffman-encoded difference values, preceded by a header storing the mean, predictor coefficients, and the Huffman code table [S1, unofficial].

### Data Structures
1. **Volume Data**: Stored in raster-scan order (x, then y, then z) to ensure causality [S1, unofficial].
2. **Covariance Matrix**: A $3 \times 3$ symmetric matrix $A$ and vector $b$ used to solve for predictor coefficients. Elements are derived from covariance estimates $r(x, y, z)$ for lags in $\{-1, 0, 1\}$ [S1, unofficial].
3. **Huffman Table**: A mapping from source symbols (difference values $s_i$) to codewords. It handles the top $L_1$ most frequent symbols with variable-length Huffman codes and the remaining $L - L_1$ symbols with fixed-length codes [S1, unofficial].

### Parameters
- **Predictor Order**: 3 coefficients ($a_1, a_2, a_3$) using the 6-neighborhood (face-sharing neighbors only) [S1, unofficial].
- **Truncated Huffman Parameter ($L_1$)**: The number of most frequent symbols Huffman coded. Default value: $L_1 = 256$ [S1, unofficial].
- **Scan Order**: Raster-scan order [S1, unofficial].

### Step-by-Step Method

#### 1. Estimate Mean
Scan the entire volume to calculate the mean $\bar{v}$:
$$ \bar{v} = \frac{1}{XYZ} \sum_{x=0}^{X-1} \sum_{y=0}^{Y-1} \sum_{z=0}^{Z-1} v(x, y, z) $$
[S1, unofficial]

#### 2. Estimate Covariance
Scan the volume to estimate the covariance $r(x, y, z)$ for lags $x, y, z \in \{-1, 0, 1\}$:
$$ r(x, y, z) = \frac{1}{(X-2)(Y-2)(Z-2)} \sum_{x'=1}^{X-2} \sum_{y'=1}^{Y-2} \sum_{z'=1}^{Z-2} [v(x', y', z') - \bar{v}] [v(x'+x, y'+y, z'+z) - \bar{v}] $$
[S1, unofficial]

#### 3. Calculate Predictor Coefficients
Solve the linear system $A \mathbf{a} = \mathbf{b}$ for coefficients $\mathbf{a} = [a_1, a_2, a_3]^T$. The matrix $A$ and vector $\mathbf{b}$ are defined by the estimated covariance values:
$$
\begin{bmatrix}
r(0,0,0) & r(1,-1,0) & r(1,0,-1) \\
r(-1,1,0) & r(0,0,0) & r(0,1,-1) \\
r(-1,0,1) & r(0,-1,1) & r(0,0,0)
\end{bmatrix}
\begin{bmatrix}
a_1 \\
a_2 \\
a_3
\end{bmatrix}
=
\begin{bmatrix}
r(1,0,0) \\
r(0,1,0) \\
r(0,0,1)
\end{bmatrix}
$$
Note: The source provides this specific matrix layout in Eq (8), which may contain index typos compared to standard Yule-Walker formulations, but this is the implementation instruction [S1, unofficial].

#### 4. Calculate Difference Values (First Pass)
Scan the volume to calculate difference values $d(x, y, z)$. For each voxel, calculate the predicted value $\tilde{v}(x, y, z)$:
$$ \tilde{v}(x, y, z) = a_1 v_1(x, y, z) + a_2 v_2(x, y, z) + a_3 v_3(x, y, z) $$
The neighbor values are mean-subtracted and zeroed at boundaries to ensure orthogonality:
$$
v_1(x, y, z) = \begin{cases} 
0 & \text{if } x = 0 \\
v(x-1, y, z) - \bar{v} & \text{else}
\end{cases}
$$
$$
v_2(x, y, z) = \begin{cases} 
0 & \text{if } y = 0 \\
v(x, y-1, z) - \bar{v} & \text{else}
\end{cases}
$$
$$
v_3(x, y, z) = \begin{cases} 
0 & \text{if } z = 0 \\
v(x, y, z-1) - \bar{v} & \text{else}
\end{cases}
$$
Then compute the difference:
$$ d(x, y, z) = v(x, y, z) - \tilde{v}(x, y, z) $$
[S1, unofficial]

#### 5. Count Symbol Frequencies
Count the occurrences of each difference value $d(x, y, z) = s_i$ across the volume. These counts estimate the symbol probabilities $p_i$ [S1, unofficial].

#### 6. Build Huffman Table
Determine a truncated Huffman code table using probabilities $p_i$. The first $L_1=256$ most frequent symbols are Huffman coded. The remaining $L - L_1$ symbols are assigned fixed-length codes. The maximum code length is restricted to a manageable length [S1, unofficial].

#### 7. Encode
Scan the volume again. Calculate $d(x, y, z)$ using the predictor (same as Step 4) and encode each $d(x, y, z)$ using the Huffman table. Do not store the difference values, only the encoded bits [S1, unofficial].

#### Decompression
1. Read the estimated mean $\bar{v}$, predictor coefficients $a_1, a_2, a_3$, and the Huffman code table from the compressed file header [S1, unofficial].
2. For each voxel in raster-scan order:
   a. Read the next Huffman code from the compressed file and look up the difference value $d(x, y, z)$ in the Huffman table [S1, unofficial].
   b. Calculate the predicted value $\tilde{v}(x, y, z)$ using the same predictor logic (Step 4) and the *reconstructed* previous voxel values [S1, unofficial].
   c. Reconstruct the current voxel: $v(x, y, z) = \tilde{v}(x, y, z) + d(x, y, z)$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct
import heapq

def compress_volume(volume, L1=256):
    X, Y, Z = volume.shape
    # Step 1: Estimate Mean
    mean_v = sum(volume[x, y, z] for x in range(X) for y in range(Y) for z in range(Z)) / (X * Y * Z)
    
    # Step 2: Estimate Covariance
    norm = 1.0 / ((X - 2) * (Y - 2) * (Z - 2))
    def get_cov(lx, ly, lz):
        s = 0.0
        for xp in range(1, X - 1):
            for yp in range(1, Y - 1):
                for zp in range(1, Z - 1):
                    s += (volume[xp, yp, zp] - mean_v) * (volume[xp + lx, yp + ly, zp + lz] - mean_v)
        return norm * s

    r000 = get_cov(0, 0, 0)
    r100 = get_cov(1, 0, 0)
    r010 = get_cov(0, 1, 0)
    r001 = get_cov(0, 0, 1)
    r1_10 = get_cov(1, -1, 0)
    r10_1 = get_cov(1, 0, -1)
    r_110 = get_cov(-1, 1, 0)
    r01_1 = get_cov(0, 1, -1)
    r_101 = get_cov(-1, 0, 1)
    r0_11 = get_cov(0, -1, 1)

    # Step 3: Solve linear system A * a = b
    A = [[r000, r1_10, r10_1], [r_110, r000, r01_1], [r_101, r0_11, r000]]
    b = [r100, r010, r001]
    a1, a2, a3 = solve_3x3(A, b)

    # Step 4 & 5: Calculate Differences and Count Frequencies
    freq = {}
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                v1 = 0 if x == 0 else volume[x-1, y, z] - mean_v
                v2 = 0 if y == 0 else volume[x, y-1, z] - mean_v
                v3 = 0 if z == 0 else volume[x, y, z-1] - mean_v
                pred = a1 * v1 + a2 * v2 + a3 * v3
                diff = volume[x, y, z] - pred
                freq[diff] = freq.get(diff, 0) + 1

    # Step 6: Build Huffman Table
    sorted_syms = sorted(freq.keys(), key=lambda s: freq[s], reverse=True)
    huff_syms = sorted_syms[:L1]
    rem_syms = sorted_syms[L1:]
    
    huff_codes = build_huffman(huff_syms, [freq[s] for s in huff_syms])
    
    rem_len = max(1, (len(rem_syms) - 1).bit_length())
    rem_codes = {s: format(i, f'0{rem_len}b') for i, s in enumerate(rem_syms)}
    
    table = {**huff_codes, **rem_codes}
    
    # Step 7: Encode
    bits = []
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                v1 = 0 if x == 0 else volume[x-1, y, z] - mean_v
                v2 = 0 if y == 0 else volume[x, y-1, z] - mean_v
                v3 = 0 if z == 0 else volume[x, y, z-1] - mean_v
                pred = a1 * v1 + a2 * v2 + a3 * v3
                diff = volume[x, y, z] - pred
                bits.append(table[diff])
                
    header = {'mean': mean_v, 'coeffs': (a1, a2, a3), 'table': table}
    return pack_header(header), bits

def decompress_volume(header_bytes, bits, X, Y, Z):
    header, _ = unpack_header(header_bytes)
    mean_v = header['mean']
    a1, a2, a3 = header['coeffs']
    table = header['table']
    inv_table = {code: sym for sym, code in table.items()}
    
    volume = [[[0]*Z for _ in range(Y)] for _ in range(X)]
    bitstream = Bitstream(bits)
    
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                code = bitstream.read_code(inv_table)
                diff = inv_table[code]
                
                v1 = 0 if x == 0 else volume[x-1][y][z] - mean_v
                v2 = 0 if y == 0 else volume[x][y-1][z] - mean_v
                v3 = 0 if z == 0 else volume[x][y][z-1] - mean_v
                pred = a1 * v1 + a2 * v2 + a3 * v3
                volume[x][y][z] = pred + diff
    return volume

def solve_3x3(A, b):
    M = [A[i] + [b[i]] for i in range(3)]
    for i in range(3):
        pivot = M[i][i]
        for j in range(i, 4): M[i][j] /= pivot
        for k in range(3):
            if k != i:
                factor = M[k][i]
                for j in range(i, 4): M[k][j] -= factor * M[i][j]
    return [M[i][3] for i in range(3)]

def build_huffman(symbols, counts):
    heap = [[c, [s, '']] for s, c in zip(symbols, counts)]
    heapq.heapify(heap)
    while len(heap) > 1:
        lo = heapq.heappop(heap)
        hi = heapq.heappop(heap)
        for pair in lo[1:]: pair[1] = '0' + pair[1]
        for pair in hi[1:]: pair[1] = '1' + pair[1]
        heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
    return {s: code for s, code in heapq.heappop(heap)[1:]}

def pack_header(header):
    data = struct.pack('d', header['mean'])
    data += struct.pack('ddd', *header['coeffs'])
    data += struct.pack('I', len(header['table']))
    for sym, code in header['table'].items():
        data += struct.pack('i', sym)
        data += struct.pack('I', len(code))
        data += code.encode('ascii')
    return data

def unpack_header(data):
    offset = 0
    mean_v = struct.unpack_from('d', data, offset)[0]; offset += 8
    coeffs = struct.unpack_from('ddd', data, offset); offset += 24
    n = struct.unpack_from('I', data, offset)[0]; offset += 4
    table = {}
    for _ in range(n):
        sym = struct.unpack_from('i', data, offset)[0]; offset += 4
        clen = struct.unpack_from('I', data, offset)[0]; offset += 4
        code = data[offset:offset+clen].decode('ascii'); offset += clen
        table[sym] = code
    return {'mean': mean_v, 'coeffs': coeffs, 'table': table}

class Bitstream:
    def __init__(self, bits):
        self.bits = bits
        self.pos = 0
    def read_code(self, inv_table):
        current_code = ''
        while True:
            if self.pos < len(self.bits):
                current_code += self.bits[self.pos]
                self.pos += 1
                if current_code in inv_table:
                    return current_code
```

### Edge Cases and Pitfalls
- **Causality**: The predictor must only use previously processed voxels ($x-1, y, z$), ($x, y-1, z$), and ($x, y, z-1$) so the decoder can generate identical predictions [S1, unofficial].
- **Non-stationarity**: The optimal predictor assumes wide-sense stationarity. Real volume data is not stationary, making global statistics suboptimal [S1, unofficial].
- **Memory vs Speed**: The algorithm scans the volume 4 times. Difference values are not saved to prevent excessive memory costs, necessitating the fourth scan for encoding [S1, unofficial].
- **Boundary Handling**: Neighbors at boundaries ($x=0, y=0, z=0$) are treated as 0 in the mean-subtracted space. This ensures the prediction error is orthogonal to the input variables [S1, unofficial].

## Operating characteristics
- **Time Complexity**: The algorithm scans the volume four times. Two scans for statistics (mean and covariance), one for calculating differences (not stored), and one for encoding. The calculation of optimal predictor coefficients takes approximately 6% of the total compression time [S1, unofficial].
- **Memory Complexity**: Low, as difference values are not stored in memory during the encoding pass [S1, unofficial].
- **Performance**: Achieves approximately 50% lossless compression for volume data [S1, S2, unofficial]. On the `3dhead.vox` dataset (256x256x109, 13.6 Mb), it achieved 48.5% compression compared to 36.1% for gzip and 33.8% for zip on an HP 9000 Series 735 [S1, unofficial]. Compression time was 4.7 minutes, decompression 1.4 minutes [S1, unofficial].
- **Entropy**: Voxel entropies for test datasets ranged from 3.28 bits/voxel (`sod.30.vox`) to 10.29 bits/voxel (`hipiph.vox`) [S1, unofficial].
- **Strengths**: Removes spatial redundancy effectively, outperforming generic compressors that only remove statistical redundancy [S1, unofficial]. The optimal predictor automatically compensates for non-isotropic sampling [S1, unofficial].
- **Limitations**: Assumes wide-sense stationarity, which may not hold for real data. The 6-neighborhood predictor may be less effective than 18- or 26-neighborhood predictors, though the latter were not implemented in the core algorithm [S1, unofficial].

## Background
- **Origin**: Introduced by James Edwin Fowler and Roni Yagel in January 1995 at the Proceedings of the 1994 symposium on Volume visualization [S1, unofficial].
- **History**: The algorithm was developed to address the high storage costs of volumetric data in biomedical and scientific applications where lossless compression is required. It was compared against generic algorithms (gzip, zip, compress, pack) and found to achieve greater compression by removing spatial redundancy [S1, unofficial].
- **Usage**: Used for archiving CT-image volumes and other scientific volume data [S1, unofficial].

## Sources
[S1] Lossless Compression of Volume Data, https://www.researchgate.net/publication/221252510_Lossless_Compression_of_Volume_Data, fetched 2026-11-03 (unofficial)
[S2] 体数据压缩技术综述, https://www.jcad.cn/article/id/9d3ce9cd-c97c-4fab-9291-a72fbe7ba37e, fetched 2026-10-30 (unofficial)

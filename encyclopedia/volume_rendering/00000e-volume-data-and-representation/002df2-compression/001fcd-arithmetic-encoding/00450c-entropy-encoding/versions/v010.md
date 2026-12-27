# Entropy Encoding

Also called: 熵编码

## Overview
Entropy encoding is a lossless compression method that minimizes storage or transmission costs for a discrete dataset by mapping each data point to a variable-length bit string, which a receiver inverts to recover the exact original data [S2]. It solves the problem of data redundancy by assigning shorter codewords to more frequent symbols and longer codewords to less frequent symbols [S3, S4, S5]. It approaches the Shannon entropy limit by exploiting symbol frequency distributions [S2, S7], whereas [Arithmetic Encoding](2127-arithmetic-encoding.md) implements this via interval narrowing, and [Variable-Length Coding](7012-variable-length-coding.md) encompasses broader schemes like brick-base difference encoding [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A discrete dataset $X = (x_1, ..., x_N)$ or a stream of symbols such as voxel values or quantized bit planes $Q_i^{\langle j \rangle}$ [S2, S7].
*   **Output:** A compressed binary bitstream [S2].

**Data Structures:**
*   **Frequency Table:** An array mapping each unique symbol value to its count in the input block [S7]. For 8-bit symbols (0-255), this is an array of size 256 [S7].
*   **Codebook:** A mapping from symbol values to variable-length bit strings (codewords) [S4]. In Huffman coding, this is derived from a tree structure [S3]. In arithmetic coding, the codebook is implicit in the probability model [S2].
*   **Bitstream:** The output sequence of bits [S2].

**Numbered Steps:**
1.  **Frequency Analysis:** Count the frequency of each symbol in the input block [S7].
2.  **Probability Estimation:** Calculate the probability of each symbol based on its frequency [S3].
3.  **Codeword Assignment:**
    *   *Huffman Variant:* Arrange probabilities in decreasing order, iteratively merge the lowest probabilities until two remain, generate a Huffman tree, and allocate bits based on tree depth [S3].
    *   *Arithmetic Variant:* Use the probabilities to define subranges within the interval $[0, 1)$ [S3].
4.  **Encoding:**
    *   *Huffman Variant:* Encode each symbol using its assigned variable-length codeword [S4].
    *   *Arithmetic Variant:* Narrow the current interval based on the symbol's subrange for each input symbol [S3].
5.  **Output:** Write the resulting bitstream to a file, appended with necessary metadata (e.g., frequency tables or codebook indices) for decoding [S7]. Codebook indices are stored as 32-bit unsigned integers [S1].

**Formulas:**
*   **Shannon Entropy Lower Bound:** The minimum expected number of bits per element is given by:
    $$ H = - \sum_{x} p_x(x) \log p_x(x) $$
    where $p_x(x)$ is the underlying distribution of $x$ [S2].
*   **Bit Rate:** The number of bits needed to code the entire dataset $X$ is:
    $$ R(X) = -\frac{1}{N} \sum_{i=1}^{N} \log p_x(x_i) $$
    [S2].

**Parameters:**
*   **Block Size:** Input data arrays are divided into blocks for encoding, with a typical size of 60,000 elements [S7].
*   **Probability Model:** The estimated probability $p_x(x)$ for each symbol $x$ [S2].

**Edge Cases and Pitfalls:**
*   **Random Noise:** If the input resembles white noise, the output file size can exceed 80% of the original due to overhead [S7].
*   **Sparse Data:** If only a few elements are nonzero, the file size can drop below 1% of the original [S7].
*   **Random Access:** Variable-length encoding hinders quick random access reconstruction, which is critical in massively parallel GPU settings [S4, S5].
*   **Decoding Cost:** Entropy encoding implies significantly more computational work during decoding compared to fixed-length encoding [S4, S5].

## Subtopics

### [Variable-Length Coding](7012-variable-length-coding.md)
Variable-Length Coding (VLC) is a lossless compression technique for volume data that reduces storage by storing the minimum value of a brick as a base and encoding the difference between each voxel and this base using a variable number of bits. It solves the inefficiency of fixed-width storage for data with localized low variance by allocating bit depth proportional to the local value range.

### [Entropy Coding Implementation](12628-entropy-coding-implementation.md)
Entropy Coding Implementation refers to the concrete algorithmic procedures used to map compressed syntax elements into a bitstream using lossless entropy coding schemes. It solves the problem of efficiently representing the output of predictive or quantization stages by assigning shorter codes to more probable symbols [G]. This method is distinct from the abstract concept of Entropy Encoding by focusing on the specific data structures and state management required for arithmetic or Huffman coding [G]. The implementation typically involves one of two primary paradigms: Arithmetic Coding or Huffman Coding [G]. The choice depends on the statistical properties of the input data and the computational constraints [G].

### Golomb-Rice Encoding
Golomb-Rice Encoding is an entropy encoder favored over arithmetic and Huffman coding for volume rendering because it has better random access capabilities due to lower computational complexity [S4, S5].

## Operating characteristics
*   **Compression Ratio:** The size of encoded files is typically within a fraction of a percent from the theoretical Shannon bound [S7]. It can achieve less than 1% of the original size for sparse data, but may exceed 80% for white-noise-like data [S7].
*   **Speed:** Operation speed is faster compared to other similar methods such as arithmetic coding in some implementations (e.g., range coding) [S7]. However, decoding implies more work than fixed-length methods [S4, S5].
*   **Random Access:** Variable-length encoding hinders quick random access reconstruction [S4, S5]. This is a significant limitation in massively parallel GPU settings compared to fixed-length schemes or Golomb-Rice [S4].
*   **Computational Complexity:** Decoding requires significantly more computational work than decoding fixed-length codes [S4, S5].

## Background
Entropy encoding is a standard lossless encoding method rooted in information theory [S3]. It assigns shorter codewords to more frequent symbols and longer codewords to less frequent symbols to remove data redundancy [S3]. The theoretical limit is defined by Shannon's entropy [S2, S7]. It is frequently used in compressed volume rendering, often combined with Run-Length Encoding (RLE) or used in conjunction with DPCM and prediction methods [S5][S8, unofficial]. Common implementations include Huffman coding and arithmetic coding [S4][S8, unofficial].

## Sources
[S1] Compressed 3D Gaussian Splatting for Accelerated Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.00985, fetched 2026-10-26
[S2] Deep Implicit Volume Compression, https://doi.org/10.1109/cvpr42600.2020.00137, fetched 2026-10-26
[S3] On a hybrid lossless compression technique for three‐dimensional medical images, https://doi.org/10.1002/acm2.12960, fetched 2026-11-08
[S4] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S5] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S6] Method to compress chunks for voxel engine?, https://www.reddit.com/r/VoxelGameDev/comments/15bycu3/method_to_compress_chunks_for_voxel_engine/, fetched 2026-10-27 (unofficial)
[S7] WaveRange: wavelet-based data compression for three-dimensional numerical simulations on regular grids, https://doi.org/10.1007/s12650-021-00813-8, fetched 2026-10-29
[S8] 体数据压缩技术综述, https://www.jcad.cn/article/id/9d3ce9cd-c97c-4fab-9291-a72fbe7ba37e, fetched 2026-10-30 (unofficial)

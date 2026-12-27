# RSVD-Based Image Compression

An implementation and experimental study of **Randomized Singular Value Decomposition (RSVD)** for efficient low-rank image approximation and compression.

This project explores how randomized matrix factorization can reduce storage requirements while maintaining reconstruction quality. It includes grayscale and RGB image-compression experiments, along with numerical studies of oversampling, power iterations, and singular-value decay.

## Key Features

- Implementation of Gaussian Randomized SVD.
- Low-rank approximation using QR-based orthogonalization.
- Power iterations for improving subspace approximation.
- Grayscale and channel-wise RGB image compression.
- Evaluation using reconstruction error, MSE, PSNR, and theoretical compression ratio.
- Experimental comparison with classical SVD-based optimal low-rank approximation.
- Analysis of oversampling and different singular-value decay patterns.

## Mathematical Methodology

For a matrix \(A\in\mathbb{R}^{m\times n}\), RSVD approximates its dominant singular subspace using a random test matrix.

Given target rank \(k\) and oversampling parameter \(p\), the sketch dimension is

\[
\ell=k+p.
\]

The main computational steps are:

1. Generate a Gaussian random matrix \(\Omega\in\mathbb{R}^{n\times\ell}\).
2. Compute the sketch \(Y=A\Omega\).
3. Obtain an orthonormal basis using QR factorization: \(Y=QR\).
4. Apply optional power iterations with QR-based orthogonalization.
5. Form the compressed matrix \(B=Q^TA\).
6. Compute the SVD of \(B\) and reconstruct the rank-\(k\) approximation:

\[
A_k\approx U_k\Sigma_kV_k^T.
\]

## RGB Image Compression

For RGB images, the input is separated into three color channels: Red, Green, and Blue.

RSVD is independently applied to each channel:

\[
A_R\approx\widehat A_R,\qquad
A_G\approx\widehat A_G,\qquad
A_B\approx\widehat A_B.
\]

The reconstructed channels are combined to obtain the final RGB image.

**RGB experiment configuration:**

| Parameter | Values |
|---|---|
| Target rank (\(k\)) | 10, 20, 50, 100, 500 |
| Oversampling (\(p\)) | 10 |
| Power iterations (\(q\)) | 1 |
| Sketch dimension (\(\ell\)) | \(k+p\) |
| Random seed | 123 |
| Orthogonalization | QR factorization |

## Evaluation Metrics

The reconstructed images are evaluated using:

**Relative Frobenius Error**

\[
E_{\mathrm{rel}}=
\frac{\|A-\widehat A\|_F}{\|A\|_F}
\]

**Mean Squared Error**

\[
MSE=\frac{1}{N}\sum_{i=1}^{N}(A_i-\widehat A_i)^2
\]

**Peak Signal-to-Noise Ratio**

\[
PSNR=10\log_{10}\left(\frac{MAX^2}{MSE}\right)
\]

**Theoretical Compression Ratio**

For RGB images, the ratio of original matrix storage to low-rank factor storage is

\[
CR=\frac{mn}{k(m+n+1)}.
\]

*Note: This is a theoretical storage ratio based on low-rank factors, not the actual compressed image-file size.*

## Experimental Studies

The project investigates three important aspects of randomized low-rank approximation:

**1. Oversampling**

Studies the effect of increasing the oversampling parameter:

\[
p\in\{0,5,10,20,30\}.
\]

The objective is to examine its influence on approximation accuracy and numerical orthogonality.

**2. Power Iterations**

Investigates how increasing the number of power iterations improves the approximation of dominant singular directions. QR factorization is used during the iterations for numerical stability.

**3. Singular-Value Decay**

Studies RSVD performance under three synthetic spectral models:

- Exponential decay: \(\sigma_i=e^{-0.15(i-1)}\)
- Polynomial decay: \(\sigma_i=i^{-1}\)
- Slow decay: \(\sigma_i=i^{-0.1}\)

The approximation errors are compared with the optimal rank-\(k\) approximation obtained using classical SVD.

## Technologies Used

- Python
- NumPy
- Matplotlib
- PIL (Pillow)

## Installation and Usage

**1. Clone the repository**

```bash
git clone https://github.com/Rajeev-cpu/RSVD-Based-Image-Compression.git
```

**2. Navigate to the project directory**

```bash
cd RSVD-Based-Image-Compression
```

**3. Install dependencies**

```bash
pip install numpy matplotlib pillow
```

**4. Run the RGB compression experiment**

```bash
python RGB_compression_rsvd.py
```

Update the image path in the script before execution.

## Limitations and Future Work

- Investigate alternative randomized sampling strategies.
- Explore adaptive rank selection based on retained singular-value energy.
- Study independent random sketches for RGB channels.
- Evaluate actual compressed file sizes using quantization and entropy coding.
- Further investigate the trade-off between reconstruction quality, runtime, and memory consumption.

## References

1. N. Halko, P.-G. Martinsson, and J. A. Tropp, “Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions,” *SIAM Review*, 53(2), 217–288, 2011.
2. G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th Edition, Johns Hopkins University Press, 2013.

---

## Author

**Rajeev Kumar**  
B.Tech. Mathematics and Computing  
Indian Institute of Technology Indore

GitHub: [Rajeev-cpu](https://github.com/Rajeev-cpu)

Repository: [RSVD-Based-Image-Compression](https://github.com/Rajeev-cpu/RSVD-Based-Image-Compression)

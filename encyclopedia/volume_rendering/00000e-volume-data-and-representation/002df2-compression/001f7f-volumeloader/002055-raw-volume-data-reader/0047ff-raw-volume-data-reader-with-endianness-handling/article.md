# Raw Volume Data Reader with Endianness Handling

Also called: Raw Binary Volume Data Loading with Endianness Handling

## Overview
This method extends the [Raw Volume Data Reader](2259-raw-volume-data-reader.md) by explicitly handling byte-order mismatches between the source file and the host system [S1, unofficial]. It solves the problem of corrupted voxel values when reading 16-bit signed integer (`short`) data from machines with different endianness (e.g., big-endian files on little-endian x86 hardware) [S2]. It sets itself apart from generic readers by enforcing a specific byte-combination logic for 16-bit values and guarding against sign-extension errors during byte masking [S1, unofficial].

## How it works
**Inputs:** Raw binary file stream containing 16-bit signed integers, dimensions `CT_z_axis`, `CT_y_axis`, `CT_x_axis`, and `isCorrectEndian` [S1, unofficial].
**Outputs:** 3D array `volume` of type `short` with layout `[CT_z_axis][CT_y_axis][CT_x_axis]`, and `min` and `max` values of the loaded data [S1, unofficial].
**Data Structures:** `volume` is a 3D array of `short` (16-bit signed integers) with dimensions `[CT_z_axis][CT_y_axis][CT_x_axis]` [S1, unofficial]. `min` and `max` are 16-bit signed integers initialized to `Short.MAX_VALUE` and `Short.MIN_VALUE` respectively [S1, unofficial].
**Numbered Steps:**
1. Initialize `min = Short.MAX_VALUE` and `max = Short.MIN_VALUE` [S1, unofficial].
2. Iterate `k` from `0` to `CT_z_axis-1`, `j` from `0` to `CT_y_axis-1`, `i` from `0` to `CT_x_axis-1` [S1, unofficial].
3. Read two bytes from the input stream: `b1 = in.readByte() & 0xff` and `b2 = in.readByte() & 0xff` [S1, unofficial].
4. Combine the bytes into a 16-bit value based on `isCorrectEndian`: if `!isCorrectEndian`, `value = (b2 << 8) | b1`; else `value = (b1 << 8) | b2` [S1, unofficial].
5. Cast the result to `short` and assign to `volume[k][j][i]` [S1, unofficial].
6. Update `min` and `max` if the new `value` is smaller or larger, respectively [S1, unofficial].
**Formulas:**
- Byte extraction: $b_1 = \text{in.readByte()} \ \& \ 0\text{xFF}$, $b_2 = \text{in.readByte()} \ \& \ 0\text{xFF}$ [S1, unofficial].
- Value reconstruction: $\text{value} = (b_2 \ll 8) \ | \ b_1$ if $\neg \text{isCorrectEndian}$, else $\text{value} = (b_1 \ll 8) \ | \ b_2$ [S1, unofficial].
- Bounds update: $\text{min} = \min(\text{min}, \text{value})$, $\text{max} = \max(\text{max}, \text{value})$ [S1, unofficial].
**Parameters:** `isCorrectEndian` is a Boolean flag indicating if the file's byte order matches the system's native order; typical usage sets it to `false` for swapped data [S1, unofficial].
**Edge cases and pitfalls:** Reading raw bytes without masking with `0xff` will sign-extend negative bytes (e.g., `0xFF` becomes `0xFFFF` or `-1` in 16-bit) to 16-bit integers, corrupting the value; the code explicitly masks with `& 0xff` to prevent this [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def load_raw_volume_with_endianness(file_stream, CT_z_axis, CT_y_axis, CT_x_axis, is_correct_endian):
    min_val = 32767  # Short.MAX_VALUE
    max_val = -32768 # Short.MIN_VALUE
    volume = [[[0 for _ in range(CT_x_axis)] for _ in range(CT_y_axis)] for _ in range(CT_z_axis)]
    
    for k in range(CT_z_axis):
        for j in range(CT_y_axis):
            for i in range(CT_x_axis):
                b1 = int.from_bytes(file_stream.read(1), byteorder='big')
                b2 = int.from_bytes(file_stream.read(1), byteorder='big')
                
                if not is_correct_endian:
                    raw_value = (b2 << 8) | b1
                else:
                    raw_value = (b1 << 8) | b2
                
                if raw_value > 32767:
                    raw_value -= 65536
                value = raw_value
                
                volume[k][j][i] = value
                
                if value < min_val:
                    min_val = value
                if value > max_val:
                    max_val = value
                    
    return volume, min_val, max_val
```

## Subtopics

### Byte Order Detection and Swapping
Handles endianness differences when reading binary data files across different processor architectures [S2]. It is a procedure to handle binary data files created on machines with different byte orders (big-endian vs. little-endian) by detecting the file's byte order and the machine's byte order, then performing byte-swapping if necessary [S2]. A key pitfall is that DSN6 file readers assume big-endian byte order; if read on little-endian machines (Intel/AMD x86), byte-swapping is required to get correct values [S2]. DSN6 file readers assume the file was written in big-endian byte order. If read on a little-endian machine without correction, values will be incorrect, though the reader handles reading on both types [S2]. In comparison, DSN6 readers assume big-endian, whereas other file readers automatically detect and swap byte order as needed [S2].

## Operating characteristics
Not given in the sources.

## Background
The concept of handling endianness in binary volume data is established in scientific visualization tools that process cross-platform binary formats [S2]. The specific pitfall regarding sign-extension of bytes during low-level binary parsing is documented in Java-based volume rendering implementations [S1, unofficial].

## Sources
[S1] joshcodd/volume-rendering, https://github.com/joshcodd/volume-rendering, fetched 2026-10-26 (unofficial)
[S2] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27

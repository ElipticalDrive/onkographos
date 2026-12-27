# VirtualCamera

Stream video files to virtual camera devices.

## Overview

VirtualCamera accepts video files and streams frames to virtual camera applications. Supports multiple platforms and camera sources.

## Platforms

- **MacCamera**: Stream to OBS Virtual Camera on macOS
- **LinuxCamera**: Linux camera support
- **IPCamera**: IP camera support

## Build

```bash
mkdir build
cd build
cmake ..
make
```

## Usage

```bash
vircam filename.mp4
```

Streams video frames to the configured virtual camera. Works with any video format supported by OpenCV.

## Requirements

- CMake 3.18+
- OBS (for MacCamera, version >= 26.2)
- OpenCV

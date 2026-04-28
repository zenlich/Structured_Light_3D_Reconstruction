# Structured Light 3D Reconstruction

This project is designed for the existing dataset under `数据/`, performing:
- camera calibration using chessboard images
- structured light phase computation
- 3D reconstruction from stripe pattern images

## Requirements
- C++17
- OpenCV 4.x
- CMake 3.10+
- WSL / Linux environment

## Build

```bash
cd /home/zenl1ch/pcl_prog/exp6_codex
mkdir -p build && cd build
cmake ..
make -j
```

## Usage

### 1. Camera calibration

```bash
./reconstruct_app calibrate ../数据/相机标定数据 calibration.yml
```

If the chessboard size is not detected automatically, pass it explicitly:

```bash
./reconstruct_app calibrate ../数据/相机标定数据 calibration.yml 9 6
```

### 2. Compute phase map

```bash
./reconstruct_app phase ../数据/条纹数据 L left_phase.png
./reconstruct_app phase ../数据/条纹数据 R right_phase.png
```

### 3. Reconstruct 3D point cloud

```bash
./reconstruct_app reconstruct ../数据/条纹数据 calibration.yml output.ply
```

The program also writes intermediate images:
- `left_unwrapped_phase.png`
- `right_unwrapped_phase.png`
- `disparity.png`

## Notes
- The source reads `条纹参数.txt` from the stripe dataset and uses `N`, `B_min`, and `T1..Tn` during phase reconstruction.
- Stripe images may live directly under the stripe directory or under `实际相位/`.
- The program expects `N * number_of_periods` phase-shift images per side.
- `output.ply` can be opened with MeshLab, CloudCompare, or other point cloud viewers.

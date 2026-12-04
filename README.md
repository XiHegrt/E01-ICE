# E01-ICE

CUDA-enabled implementation of incremental cell enumeration (ICE) for exact 0–1 loss linear classification, associated with the paper [An efficient, provably optimal algorithm for the 0-1 loss linear classification problem](https://arxiv.org/abs/2306.12344) by Xi He and Max A. Little (ICLR 2026).

## Requirements

- Python, NumPy, scikit-learn, and a CUDA-enabled PyTorch installation
- NVIDIA GPU with CUDA support
- CUDA toolkit and `nvcc` to build the optional scoring kernel

## Run

Optionally compile the CUDA scoring kernel:

```sh
make
```

Set `CUDA_ARCH` if the default `native` architecture is not suitable. When the compiled library is absent, scoring uses PyTorch operations instead. Run the included synthetic-data example with:

```sh
python E01_ICE.py
```

The `E01_ICE` function in `E01_ICE.py` is the main entry point; `ICE_coreset.py` contains the coreset implementation. The compiled `_ice_score.so` is generated locally and is not included in the repository.

## Citation

Xi He and Max A. Little. *An efficient, provably optimal algorithm for the 0-1 loss linear classification problem.* ICLR 2026. [arXiv:2306.12344](https://arxiv.org/abs/2306.12344).

# FFTBIC — core reproducibility package

Seven topology families: AC, AD, CSR, DAN, PX, SR, TY. The current dataset has 2015 samples after excluding DAN231. The fixed train/validation/test counts are 1556/238/221. Spectral targets are complete 2001-point BIC-window spectra, including narrow resonances.

## Contents

- `01_Data_and_Processed`: strict real-space and raw Fourier inputs, split indices/manifest/audit, canonical spectrum and channel data.
- `02_Kspace_Channels`: ExtraTrees discovery for peak position and lnQ; C_D/C_Gamma branch OLS analysis and source tables.
- `03_DeepLearning/code`: four-model forward training entry point.
- `03_DeepLearning/01_BIC_Window`: five-seed metrics, predictions and apparent lnQ extraction.
- `03_DeepLearning/03_Inverse_Design`: three inverse reconstruction routes, metrics and predictions.
- `shared/code`: four required modules containing the existing network, loss and plotting implementations. These are support modules, not standalone training entry points for this package.
- `FILE_MANIFEST.csv`: file sizes, SHA-256 hashes and local source provenance.
- `PACKAGE_CHECK.json`: packaging checks; these do not claim retraining reproduced the published metrics.

## Install and verify

The selected environment is **Ta** (Python 3.11 / PyTorch 2.5 on the author's machine). Activate it and install requirements:

```sh
conda activate Ta
python -m pip install -r requirements.txt
python verify_package.py
```

Dependency requirements are not a locked historical environment. `ENVIRONMENT_REFERENCE.json` records versions from the Ta validation environment. On another machine create an environment named Ta and install an appropriate PyTorch build for its CPU/CUDA system.

## Run

From the package root, train all four forward variants over five seeds:

```sh
python 03_DeepLearning/code/run_four_model_strict_current2015.py --seeds 20260717 20260718 20260719 20260720 20260721 --output runs/forward
```

For ExtraTrees discovery use:

```sh
python 02_Kspace_Channels/code/extratrees_againbic_pixel_to_low_order_channels_lnq_20260916.py --help
```

The OLS and inverse entry points are listed in `UPLOAD_LIST_CN.md`. Their original output directory conventions are retained; rerunning them writes into their corresponding result directories. Keep a separate working copy when preserving packaged results.

## Data interpretation

Real inputs are proportional sampling of 529×529 geometry to 67×67; raw Fourier inputs are a 67×67 center crop with five channels, including DC. C_D/C_Gamma are separate scalar descriptor data. Normalization is train-fitted. Legacy names containing `background` in the forward implementation refer to the full spectral target in this experiment; narrow peaks are retained.

The split prevents original 529×529 geometry/parameter-block overlap. Reduced 67×67 masks can repeat across the split. Inverse metrics report the full test set and the subset without training-mask repeats. Inverse reconstruction is not a unique inversion to fabrication parameters. Apparent Q extracted from sampled spectra is distinct from a validated complex-frequency pole Q.

## GitHub data handling

NPZ arrays are configured for Git LFS in `.gitattributes`, including the approximately 210 MiB K-space training file. Use a Git LFS capable workflow (`git lfs install`, followed by normal Git add/commit/push). The local folder contains full data bytes. After cloning, run `git lfs pull` to retrieve arrays if they were not fetched automatically.

Repository: https://github.com/leishuangteng/FFTBIC-Core — private, under the author account `leishuangteng`.

Historical experiments, random splits, smoke runs, intermediate checkpoints, PPT/Word documents and trained model weights are omitted. No open-source license was selected automatically.

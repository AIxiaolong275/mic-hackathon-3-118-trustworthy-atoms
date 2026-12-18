# Google Colab

[Open the starter-harness notebook](https://colab.research.google.com/github/AIxiaolong275/mic-hackathon-3-118-trustworthy-atoms/blob/main/notebooks/01_getting_started.ipynb) and choose **Runtime → Run all**. Setup installs this repository and runs the procedural example with the official evaluation harness. Save a copy in Drive to keep your notebook changes. The frozen v3 method and its verification run locally on CPU; see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Public data

Set `RUN_PUBLIC_DATA = True` and run that cell to download the **1.33 MB ParticleLocSeg experimental dataset**, verify it and evaluate the baseline on ten images. Freeze your method before evaluating these images; follow the [evaluation rules](evaluation.md).

The optional 1.05 GB noise ladder and 5.98 GB training archive use the [data guide commands](../data/README.md#use-the-controlled-noise-ladder). Their preparation requires several GB of system RAM, including when selecting a subset.

## GPU extensions

The starter uses NumPy/SciPy on the CPU. For a neural-network extension, choose **Runtime → Change runtime type → GPU**, then rerun setup. The hardware cell reports the accelerator and PyTorch CUDA availability when PyTorch is installed. Your model and tensors must use the GPU explicitly. GPU availability and usage limits vary; see the [official Colab FAQ](https://research.google.com/colaboratory/faq.html).

## Save results and code

Set `DOWNLOAD_RESULTS = True` in the final cell to download plots, reports, prediction CSVs and `environment.txt`. The environment record includes Python and package versions and the Git commit.

Colab runtime files are temporary. Save the notebook to Drive and download any edited Python files from the Files sidebar before ending your session; the results archive contains generated outputs only. After a runtime reset, run setup and the data cells again. Rerunning setup in the same runtime preserves your checkout and source edits.

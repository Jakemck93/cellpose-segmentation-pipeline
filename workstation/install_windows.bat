@echo off
rem One-time install into the at2at1 conda environment. Run in the Miniforge Prompt, from this
rem workstation folder, after:  conda env create -f environment.yml
rem 1. PyTorch first and ONLY from PyTorch's cu128 index: the RTX 5070 Ti needs CUDA 12.8+, and PyPI's
rem    Windows torch is CPU-only. Everything after it then sees torch as already installed.
rem 2. The segmentation pipeline (the folder above: organoid_pipeline, Cellpose).
rem 3. This folder: the at2at1 command and the napari GUI.
rem "python -m pip", not pip.exe, which Smart App Control / Device Guard may block.
pushd "%~dp0"
call conda activate at2at1 || goto :fail
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto :fail
python -m pip install -e ".." || goto :fail
python -m pip install -e ".[gui,test]" || goto :fail
python -c "import torch; ok=torch.cuda.is_available(); print('torch', torch.__version__, '| CUDA available:', ok, '|', torch.cuda.get_device_name(0) if ok else 'NO GPU - see WORKSTATION_SETUP.md step 7')"
popd
exit /b 0

:fail
popd
exit /b 1

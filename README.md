# ROGII Wellbore curves recognition: 7th place solution

Code of my solution for the Kaggle competition [ROGII Wellbore curves recognition](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing). It traces the curves of scanned and rendered well logs as polylines. Score: 0.9198 on the private leaderboard, 0.9153 on the public one.

[SOLUTION.md](SOLUTION.md) explains the method. This page explains how to run it.

## Requirements

- Linux x86-64 and an NVIDIA GPU with a driver for CUDA 13.
- For the prediction: 26 GB of GPU memory (the widest images; most need less than 16 GB), 64 GB of RAM, 12 CPU cores, 600 GB of disk.
- For the training: 48 GB of GPU memory, 100 GB of RAM, 2 TB of disk.

I used one server with an AMD Threadripper PRO 9975WX (32 cores), 250 GB of RAM and two NVIDIA RTX PRO 6000 (96 GB each).

## Set-up

Two folders are needed besides the code: the unpacked competition download, which is only read, and a work folder for everything that the code writes.

```bash
kaggle competitions download -c rogii-2-wellbore-curve-tracing -p data
unzip -q data/rogii-2-wellbore-curve-tracing.zip -d data
```

With Docker:

```bash
docker build -t rogii7 .
docker run --rm -it --gpus all --ipc host -v "$PWD":/code -v /path/to/data:/rogii/data:ro -v /path/to/work:/rogii/work rogii7 bash
```

Without Docker: Python 3.13, `pip install -r requirements.txt`, and

```bash
export ROGII_DATA=/path/to/data ROGII_WORK=/path/to/work
```

## Prediction with the trained models

Put the trained models into `work/models`, then:

```bash
bash run/1_prepare.sh
bash run/5_test.sh      # writes work/submission.csv.zip
```

## Training from the raw data

```bash
bash run/1_prepare.sh                    # tables about the images, annotations
GPUS="0 1" bash run/2_networks.sh        # 46 networks
bash run/3_held_out.sh                   # predictions for the training wells by networks that did not see them
bash run/4_models.sh                     # gradient boosting models and an image network, trained on these predictions
bash run/5_test.sh                       # prediction for the test wells
```

- Every script can be stopped and started again. Finished steps are skipped, a stopped network training continues from its last saved state.
- `DRY=1` in front of a script prints its commands (`run/2_networks.sh --dry` for the networks). Logs are in `work/logs`.
- `GPU=1` selects the GPU, `JOBS=24` the number of worker processes (default 12).
- The settings of all networks are in one table, [src/networks/train_all.py](src/networks/train_all.py).

| Script | Time on my server |
|---|---|
| `1_prepare.sh` | 15 minutes |
| `2_networks.sh` | 153 GPU hours |
| `3_held_out.sh` | 36 GPU hours |
| `4_models.sh` | about 70 hours, 13 of them on the GPU |
| `5_test.sh` | 14 hours |

I measured these times with the original code, with other jobs on the server. The whole training took five and a half days.

## Pretrained weights

The encoders start from two public sets of ImageNet weights. The code downloads them at the first training. The prediction does not need them.

| Encoder | File |
|---|---|
| ResNet-34 | [smp-hub/resnet34.imagenet](https://huggingface.co/smp-hub/resnet34.imagenet/blob/7a57b34f723329ff020b3f8bc41771163c519d0c/model.safetensors) |
| ConvNeXt-Tiny | [timm/convnext_tiny.in12k_ft_in1k](https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k/blob/aa096f03029c7f0ec052013f64c819b34f8ad790/model.safetensors) |

No other external data or models are used.

## What to expect

This repository is a shorter version of the code that I used during the competition. I compared every step with the original code. From the same outputs of the neural networks it writes my submission again, byte for byte.

Trainings on a GPU are not repeatable bit by bit, so a new training gives slightly different networks. These are the scores of files that I made again with the original code after the competition and sent to Kaggle as late submissions:

| File | Private | Public |
|---|---|---|
| my submission | 0.9198 | 0.9153 |
| predicted again from the images with the trained models | 0.9197 | 0.9154 |
| everything trained again from the raw data | 0.9206 | 0.9126 |

## Code

| Folder | Content |
|---|---|
| `run/` | the steps in their order |
| `src/wells` | tables about the images, the annotations, gaps between scanned pages |
| `src/networks` | U-Nets, curve decoder, tracer: training and prediction |
| `src/pieces` | curves from the ink maps, and the classifier that selects them |
| `src/router` | which of the three sources draws a curve |
| `src/dedup`, `src/identity` | repeated curves, curves that change onto another line |
| `src/chain` | sections of the log, missing pieces, second copies, fast swings |
| `src/redraw` | quality of every segment, how often it is drawn, connectors |
| `src/judge` | the last edits: removals, swaps, additions |
| `src/matching.py` | the matching rule of the competition |

The licence is [MIT](LICENSE).

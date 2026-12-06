# Scene Truth

[![Kaggle public ROC-AUC](https://img.shields.io/badge/Kaggle_public_ROC--AUC-0.97783-286983)](https://www.kaggle.com/competitions/assessment-of-logical-statements-in-an-image-text-problem)
[![Validation report](https://img.shields.io/badge/validation_report-JSON-476b4b)](results/experiment-011.json)

Can a model tell whether *exactly two small cubes are in front of the green cylinder*? Scene Truth learns to verify English statements about rendered 3D scenes using image-level statement labels. A ConvNeXt ensemble estimates which objects are present, and a probabilistic executor checks the relations and counts in the statement.

**The submitted model scored 0.97783 public ROC-AUC on Kaggle.** On the official validation set it reached 0.995598 ROC-AUC and 97.15% accuracy. The original experiment took 38 min 22 s on one Kaggle Tesla T4. [Run report](results/experiment-011.json)

## Task

Each input is an RGB image and one caption. The output is the probability that the caption is true. Consider two statements about the same scene:

```text
"There is a blue cube."             P(N ≥ 1)
"There are exactly two blue cubes." P(N = 2)
```

Both ask about the same count N. An image with one blue cube makes the first statement true and the second false. Estimating a count distribution lets the model answer both questions from the same visual evidence.

## Results

All rows below use the same 6,000 validation statements across 1,000 scenes. The original experiment used 4,600 training scenes to fit parameters and 400 separate training scenes to select checkpoints, specialist weights and calibration. All captions for an image stayed together.

| Configuration | ROC-AUC ↑ | Log loss ↓ |
|---|---:|---:|
| Two resolutions, spatial count specialist and binding crop CNN | 0.995674 | 0.08937 |
| + mirrored 160 px view | 0.995887 | 0.08635 |
| + selected grouped counter for spatial counts | **0.995892** | 0.08637 |
| + calibration by statement family (submitted configuration) | 0.995598 | **0.08143** |

The mirrored view improved both metrics. Calibration reduced log loss and slightly lowered global ROC-AUC. Spatial counting remained the hardest category (0.980391 ROC-AUC), while position statements reached 0.999931. Per-category results and training histories are in the [experiment log](results/experiment-011.json).

## Method

1. **Locate objects.** Colour and foreground components initialise up to 20 candidate slots. Four additional slots can capture missed objects. Three rounds of attention update their appearance and geometry from ConvNeXt feature maps. The two backbones start from ImageNet weights and fine-tune the last three blocks of stage three at 160 and 224 px.
2. **Read the statement.** A bidirectional GRU encodes the wording. A grammar extracts the operation, target attributes and any reference object. For the opening example, the executor estimates a count for each possible green cylinder before averaging over the possible references. This keeps both cubes bound to the same cylinder.
3. **Combine evidence.** Each backbone adds a learned fraction of the executor logit to a direct neural prediction. The original and mirrored 160 px views each contribute 25% of the base logit. The 224 px view contributes 50%. Mirroring also swaps directional terms in the caption.
4. **Apply specialists.** For spatial counts, the final logit uses 26.25% base, 48.75% original count specialist and 25% grouped counter. The grouped counter learns from the intersection of count constraints for the same scene and predicate. For attribute binding, a separate CNN reads 32×32 RGB crops with silhouette masks and contributes half the logit. A family-specific scale and sigmoid produce the final probability.

## Local quickstart

Use Python 3.10+ and a matching PyTorch / torchvision pair. A CUDA-capable NVIDIA GPU is recommended for the full training run. The code selects CUDA when available and falls back to CPU. The measured runtime above comes from the original Kaggle run. Its exact library versions are recorded in [the report](results/experiment-011.json).

Create a virtual environment in the repository root:

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in bash. Install the package and its [runtime requirements](requirements.txt):

```sh
python -m pip install -e .
python -m unittest discover -s tests
```

Download the [competition data](https://www.kaggle.com/competitions/assessment-of-logical-statements-in-an-image-text-problem/data) and extract it under `data/`. Keep the supplied image directories alongside `train.csv`, `val.csv` (or `validation.csv`) and `test.csv`. To use another location, set `SCENE_DATA_ROOT` to the directory containing the CSVs.

```sh
python -m scene_truth
```

The first run downloads the official ConvNeXt-Tiny ImageNet weights and verifies their SHA-256 digest. For offline use, provide the full path to `convnext_tiny-983f1562.pth` in `SCENE_CONVNEXT_WEIGHTS`. Training uses all 6,000 labelled scenes from train and validation, then writes `submission.csv` in the current directory. The leaderboard score above belongs to the train-only experiment. A separate leaderboard score for this refit has not been recorded here.

## Repository layout

```text
src/scene_truth/              Scene features, model, training and inference
notebooks/final_011.ipynb     Self-contained notebook version
results/experiment-011.json   Training history and validation ablations
tests/                        Parser, count distribution and notebook parity tests
requirements.txt              Runtime dependencies
pyproject.toml                Package metadata
```

The [notebook](notebooks/final_011.ipynb) can also run locally in Jupyter. Set `DATA_ROOT` in its first cell to the dataset directory when the kernel starts outside the repository root.

## Limitations

The initial object proposals use colour separation and a background estimate from the image borders. Touching objects of the same colour can merge into one proposal, which directly affects exact counts. Front/behind relations use projected object geometry as a depth cue. Evaluation covers synthetic scenes and the competition's English statement families. Performance on photographs and open-ended captions is unmeasured.

## Competition history

The [competition notes](COMPETITION.md) document earlier architectures, training runs and their validation results.

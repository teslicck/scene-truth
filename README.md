# Scene Truth

[![Kaggle public ROC-AUC](https://img.shields.io/badge/Kaggle_public_ROC--AUC-0.97783-286983)](https://www.kaggle.com/competitions/assessment-of-logical-statements-in-an-image-text-problem)
[![Experiments](https://img.shields.io/badge/experiment_history-001%E2%80%93012-476b4b)](EXPERIMENTS.md)

Can a model tell whether *exactly two small cubes are in front of the green cylinder*? Scene Truth learns to verify English statements about rendered 3D scenes using image-level statement labels. A ConvNeXt ensemble estimates which objects are present, and a probabilistic executor checks the relations and counts in the statement.

**The submitted model scored 0.97783 public ROC-AUC on Kaggle.** On the official validation set it reached 0.995598 ROC-AUC and 97.15% accuracy. The original experiment took 38 min 22 s on one Kaggle Tesla T4. [Experiment history](EXPERIMENTS.md)

## Task

Each input is an RGB image and one caption. The output is the probability that the caption is true. Consider two statements about the same scene:

```text
"There is a blue cube."             P(N ≥ 1)
"There are exactly two blue cubes." P(N = 2)
```

Both ask about the same count N. An image with one blue cube makes the first statement true and the second false. Estimating a count distribution lets the model answer both questions from the same visual evidence.


The competition provides 29,986 labelled image–caption pairs across 5,000 training scenes, 6,000 pairs across 1,000 validation scenes and 35,992 unlabelled test pairs. Each image can have several captions, so validation splits keep whole scenes together. Labels apply to statements. The model learns object representations from the images and statement labels.

| Statement type | Example | Evidence needed |
|---|---|---|
| Attribute and negation | “There are no blue cubes.” | Whether any object matches both the colour and shape. |
| Binding | “There is a red cube and a blue sphere.” | Whether two distinct objects satisfy the two descriptions. |
| Comparison | “There are more cubes than spheres.” | The distribution of the difference between the two counts. |
| Position and spatial relation | “The leftmost object is red.” | Which object is leftmost and whether it is red. |
| Counting and spatial counting | “Exactly two small cubes are in front of the green cylinder.” | The reference object and the number of matching objects in the specified relation. |

The prediction file contains an `id` and a probability in `label` for each test statement. The competition evaluates global ROC-AUC, so the ordering of scores across scenes and statement families matters. Accuracy in this README uses a probability threshold of 0.5.

## Results

All rows below use the same 6,000 validation statements across 1,000 scenes. The original experiment used 4,600 training scenes to fit parameters and 400 separate training scenes to select checkpoints, specialist weights and calibration. All captions for an image stayed together.

| Configuration | ROC-AUC ↑ | Log loss ↓ |
|---|---:|---:|
| Two resolutions, spatial count specialist and binding crop CNN | 0.995674 | 0.08937 |
| + mirrored 160 px view | 0.995887 | 0.08635 |
| + selected grouped counter for spatial counts | **0.995892** | 0.08637 |
| + calibration by statement family (submitted configuration) | 0.995598 | **0.08143** |

The mirrored view improved both metrics. Calibration reduced log loss and slightly lowered global ROC-AUC. Spatial counting remained the hardest category (0.980391 ROC-AUC), while position statements reached 0.999931. The [experiment history](EXPERIMENTS.md) covers the other model families and training runs.

## Architecture

### Visual encoder and object slots

Two independent ConvNeXt-Tiny backbones process square views at 160 and 224 px. Both start from ImageNet weights, freeze the early blocks and fine-tune the final three blocks of stage three. Intermediate features, RGB information and coordinates form spatial grids of 20×20 and 28×28. Colour and foreground components supply initial geometry for up to 20 candidate slots. Four free slots can capture objects missed by these proposals, and a separate slot models the background. Three rounds of attention update the slots and their soft masks. The resulting representations estimate each object's presence, colour, shape, size, material and geometry. During training, the slots also reconstruct a coarse view of the input image. [Slot encoder](src/scene_truth/slots.py)

### Caption encoding and probabilistic execution

A BiGRU encodes the wording for a neural head that attends to reference and target objects and reads the image grid. In parallel, a grammar extracts an operation, target attributes and any reference object or positional condition. For the opening example, the program asks for the probability of exactly two small cubes in front of one green cylinder.

The executor assigns each slot a probability of meeting the predicate. Adding a slot with probability q updates the count distribution by mixing the previous distribution with a one-count shift, weighted by 1−q and q respectively. The same distribution answers exact counts, lower and upper bounds, and absence. For a definite reference such as “the green cylinder”, the executor computes the count distribution for each plausible reference and averages them. All counted objects then share the same reference within each hypothesis. The model adds the executor's logit to the direct neural logit with a learned gate. For an unparsed caption, the direct head supplies the prediction. [Parser](src/scene_truth/semantics.py) · [Executor and neural head](src/scene_truth/grounder.py)

### Specialist heads and ensemble

The original count specialist uses slot geometry, overlap between masks and the executor's count distribution. The grouped counter uses multiple captions about one scene and predicate to constrain the same count. For example, “at least two” true and “exactly two” false together imply a count of at least three. The model maximises the probability assigned to counts that satisfy the observed constraints. The binding specialist uses a separate CNN over 32×32 RGB crops with silhouette masks. [Count specialists](src/scene_truth/counters.py) · [Crop model](src/scene_truth/data.py)

| Prediction route | Logit weights |
|---|---|
| Base | 25% original 160 px, 25% mirrored 160 px, 50% original 224 px |
| Supported spatial counting | 26.25% base, 48.75% original count specialist, 25% grouped counter |
| Attribute binding | 50% base, 50% crop CNN |

The mirrored view swaps left and right terms in the caption along with the image and geometry. The final logit is scaled by statement family, then passed through a sigmoid. [Ensemble](src/scene_truth/ensemble.py)

### Training

The objective combines binary cross-entropy for the fused answer, auxiliary supervision of the logic and direct heads, ranking of true captions above false captions for the same scene and category, and coarse image reconstruction for the slot branches. Training augments images and captions with consistent horizontal flips, and derives new count statements from labelled exact counts. The local refit uses the selected experiment's epoch counts, ensemble weights and calibration. [Training objective](src/scene_truth/training.py) · [Training pipeline](src/scene_truth/pipeline.py)

## Local quickstart

Use Python 3.10+ and a matching PyTorch / torchvision pair. A CUDA-capable NVIDIA GPU is recommended for the full training run. The code selects CUDA when available and falls back to CPU. The measured runtime above comes from the original Kaggle run. Its exact library versions are recorded in [the report](EXPERIMENTS.md).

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
EXPERIMENTS.md               Experiment history, results and observations
tests/                        Parser, count distribution and notebook parity tests
requirements.txt              Runtime dependencies
pyproject.toml                Package metadata
```

The [notebook](notebooks/final_011.ipynb) can also run locally in Jupyter. Set `DATA_ROOT` in its first cell to the dataset directory when the kernel starts outside the repository root.

## Limitations

The initial object proposals use colour separation and a background estimate from the image borders. Touching objects of the same colour can merge into one proposal, which directly affects exact counts. Front/behind relations use projected object geometry as a depth cue. Evaluation covers synthetic scenes and the competition's English statement families. Performance on photographs and open-ended captions is unmeasured.

# Experiment history

The table records ROC-AUC on the competition validation set. Selection protocols differ between runs. In 008 the official validation set also guided checkpoint selection. In 011 a separate split of the training scenes guided checkpoint, routing and calibration decisions before evaluation on the official set.

| Run | What changed | Validation ROC-AUC | Runtime |
|---|---|---:|---:|
| 001 | ResNet-18 and GRU trained from scratch, with two FiLM blocks conditioning visual features on the caption. | 0.503295 | 18:15 |
| 002 | Introduced colour-based region proposals, a dense image grid, a BiGRU and a differentiable executor for caption programs. | 0.957868 | 11:25 |
| 003b | Seeded Slot Attention with region proposals and frozen ImageNet ResNet-34 features. Added explicit distinct-object binding. | 0.989289 | 11:53 |
| 004 | Learned a count distribution from slot features, mask overlap and joint constraints from training captions. | 0.991107 | 16:12 |
| 005 | Added an independent RGB and silhouette crop CNN with attention between objects. | 0.992805 | 30:09 |
| 006 | Replaced the frozen ResNet backbone with frozen ConvNeXt-Tiny in the slot branch. | 0.994321 | 28:53 |
| 007 | Fine-tuned the last three blocks of ConvNeXt stage three. Added mirroring, logically derived count captions and explicit operation encoding. | 0.995172 | 25:32 |
| 007 repeat | Reran the same configuration and split, recovering the same validation score. | 0.995172 | 28:29 |
| 008 | Combined 160 and 224 px slot models with count specialists for spatial counts and the crop CNN for binding. | **0.996098** | 45:30 |
| 009 | Built alternative scene layouts from RGB proposals and learned centres, then averaged symbolic answers across eight candidate layouts. | 0.978303 | 51:47 |
| 010C | Added frozen CLIP ViT-B/16 crop and attribute features to the scene hypotheses from 009. | 0.982215 | 73:24 |
| 011 | Tested grouped slot counts, a dense count map, a mirrored view and category calibration. The submitted configuration used grouped counts for spatial queries and scored **0.97783 public ROC-AUC**. | 0.995598 | 38:22 |
| 012 | Trained a visual branch to distinguish paired captions and a structural branch that averaged answers over plausible layouts. | 0.990272 | 36:03 |

## What changed the result

The largest improvement followed the move from global image–text matching to explicit object proposals and logical operations. Later runs refined the same representation with pretrained visual features, slot attention, count distributions and a higher-resolution second model. The multiple-layout approach in 009 gave an explicit way to represent ambiguous segmentation. Adding CLIP in 010C improved that branch by 0.00391 AUC on validation. Both runs scored below the multiscale slot ensemble.

In 011, mirroring the 160 px branch raised validation ROC-AUC from 0.995674 to 0.995887. Routing the grouped counter into spatial counts raised it to 0.995892 before calibration. Calibration reduced log loss from 0.08637 to 0.08143 and brought AUC to 0.995598. Spatial counting remained the weakest category (0.980391 AUC), while position reached 0.999931. The dense map was evaluated during selection. The chosen inference path uses the grouped slot counter.

The final local training pipeline refits the selected 011 configuration on train and validation together. The public score above describes the earlier submission trained using only the training split. The original 011 ran on a single Kaggle Tesla T4 with Python 3.13.16, PyTorch 2.11.0+cu130 and torchvision 0.26.0+cu130.

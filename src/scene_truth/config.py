import os
from pathlib import Path


DATA_ROOT = os.getenv("SCENE_DATA_ROOT")
CONVNEXT_WEIGHTS = os.getenv("SCENE_CONVNEXT_WEIGHTS")
INPUT = Path("data")
WORK = Path.cwd()
SEED, SECOND_SEED, PATCH_SEED = 42, 314, 137
SCENES_PER_BATCH, LR, TAIL_LR = 32, 0.0008, 0.000025
# Эпохи и изменения шага зафиксированы по лучшим весам исходного прогона 011.
SLOT_EPOCHS = {160: 16, 224: 14}
LEGACY_EPOCHS = {160: 1, 224: 2}
GROUPED_EPOCHS, CROP_EPOCHS = 6, 15
HALVE_LR_AT = {160: (16,), 224: (14,), "crop": (12, 15)}
CALIBRATION = {'enabled': True,
 'common': 0.6740767284424477,
 'scales': {'attribute': 0.5950053552401996,
            'binding': 0.6956030018875256,
            'comparison': 0.9029639567525558,
            'count': 0.8493462297855662,
            'position': 0.8788597343773179,
            'spatial': 0.6670459580509217,
            'spatial_count': 0.5930637712742076,
            'spatial_zero': 0.5021958299007124,
            'zero': 0.4259269290737424}}

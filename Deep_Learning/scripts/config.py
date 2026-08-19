"""
config.py
---------
Single place for hyperparameters and run configuration, so they aren't
scattered as magic numbers across train.py / evaluate.py / predict.py.

Deliberately a plain dataclass (no config framework) -- easy to read,
easy to override from the CLI, easy to serialize into a checkpoint so
each saved model records exactly what produced it.
"""

from dataclasses import dataclass, asdict


@dataclass
class Config:
    # --- architecture ---
    use_improved_arch: bool = True     # ChurnMLPImproved (BN + Dropout) vs. baseline ChurnMLP
    hidden_layers: tuple = (64, 32)    # sizes of the two hidden layers
    dropout: float = 0.3

    # --- optimization ---
    learning_rate: float = 0.001
    batch_size: int = 256
    epochs: int = 40                   # upper bound; early stopping usually ends sooner
    weight_decay: float = 1e-4

    # --- imbalance handling ---
    use_class_weighting: bool = True   # BCEWithLogitsLoss(pos_weight=...) computed from TRAIN labels only

    # --- early stopping ---
    early_stopping_patience: int = 5
    early_stopping_metric: str = "val_loss"   # lower is better

    # --- thresholding (selected on VALIDATION, applied to TEST) ---
    threshold: float = 0.5             # overwritten after threshold tuning in train.py/evaluate.py

    random_seed: int = 42

    def to_dict(self):
        d = asdict(self)
        d["hidden_layers"] = list(self.hidden_layers)
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        if "hidden_layers" in d:
            d["hidden_layers"] = tuple(d["hidden_layers"])
        return cls(**d)

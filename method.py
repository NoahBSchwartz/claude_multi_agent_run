"""
The ONE file the agent edits.

Defines:
  MODEL  : 'llama' | 'qwen'
  LAYER  : int (which hidden-state layer to probe; 1..n_layers)
  fit(X_train, y_train) -> obj with `.decision_function(X) -> scores`

Baseline: logistic probe on qwen L12 (~0.68 dev AUC).
"""

from probes import LogisticProbe

MODEL = "qwen"
LAYER = 12


def fit(X_train, y_train):
    return LogisticProbe(C=1.0).fit(X_train, y_train)

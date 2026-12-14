"""S2 deep-learning models.

DL-1  models/dl1.py  - XLM-R Basel L1 event classifier (prereg H1; config/dl1.yaml)
DL-2  models/dl2.py  - neural conditional GPD tail (prereg H2; config/dl2.yaml); not run on real folds yet
DL-3  models/dl3.py  - Transformer Hawkes with an explicit branching ratio (prereg H3; config/dl3.yaml); not run on real folds yet
Kind-2 models/kind2.py - auxiliary 90-day early-warning classifier (prereg kind2_early_warning; config/kind2.yaml)
Each is compared with its locked baseline through the pre-registered harness (src/scenariosense/eval/)."""

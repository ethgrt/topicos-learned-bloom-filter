# Reproducibility
RANDOM_SEED = 42

# Dataset
DATA_DIR = "data"

# Benign URL dataset split
TRAIN_SIZE = 0.60
VAL_SIZE = 0.20
TEST_SIZE = 0.20

# Traditional Bloom Filter
TARGET_FPR = 0.01

# Learned Bloom Filter thresholds
TAU_VALUES = [0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
LBF_TAU_CANDIDATES = [0.82, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97, 0.99, 0.995, 0.999]

# Experimental memory budgets (bits per key)
BITS_PER_KEY = [4, 6, 8, 10, 12, 14, 16]
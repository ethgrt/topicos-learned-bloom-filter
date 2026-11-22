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
TAU_VALUES = [0.1, 0.3, 0.5, 0.7, 0.9]

# Experimental memory budgets (bits per key)
BITS_PER_KEY = [4, 6, 8, 10, 12, 14, 16]
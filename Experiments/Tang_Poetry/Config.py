from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_ROOT / "Datasets" / "Tang_Poetry" / "poet.tang.29000.json"
)

PROCESSED_DIR = EXPERIMENT_DIR / "processed"
CHECKPOINT_DIR = EXPERIMENT_DIR / "checkpoints" / "yishan_gpt"

TRAIN_PATH = PROCESSED_DIR / "train_sequences.npz"
VAL_PATH = PROCESSED_DIR / "val_sequences.npz"
TOKENIZER_PATH = CHECKPOINT_DIR / "tokenizer.json"

AUTHOR = "李商隱"
SEED = 42
VAL_RATIO = 0.1
MAX_SEQ_LEN = 128
BATCH_SIZE = 8

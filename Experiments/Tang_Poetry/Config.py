from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_ROOT / "Datasets" / "Tang_Poetry" / "poet.tang.29000.json"
)

PROCESSED_DIR = EXPERIMENT_DIR / "processed"
CHECKPOINT_DIR = EXPERIMENT_DIR / "checkpoints" / "yishan_gpt_4L_30E_iterator"

TRAIN_PATH = PROCESSED_DIR / "train_sequences.npz"
VAL_PATH = PROCESSED_DIR / "val_sequences.npz"
TOKENIZER_PATH = CHECKPOINT_DIR / "tokenizer.json"

AUTHOR = "李商隱"
SEED = 42
VAL_RATIO = 0.1
MAX_SEQ_LEN = 128
BATCH_SIZE = 8
D_MODEL = 64
NUM_HEADS = 4
D_K = 16
D_V = 16
D_FF = 256
NUM_LAYERS = 4
MAX_SEQ_LEN = 128
# AdamW Parameters
LEARNING_RATE = 3e-4
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
WEIGHT_DECAY = 0.01

NUM_EPOCHS = 30

BEST_CHECKPOINT_PATH = CHECKPOINT_DIR / "best.npz"
LAST_CHECKPOINT_PATH = CHECKPOINT_DIR / "last.npz"

import logging
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Data.Sequence_IO import load_sequences
from Data.Sequence_Dataset import Sequence_Dataset
from Data.DataLoader import DataLoader
from Tokenizer.Character_Tokenizer import Character_Tokenizer

from Experiments.Tang_Poetry.Config import (
    TRAIN_PATH,
    VAL_PATH,
    TOKENIZER_PATH,
    MAX_SEQ_LEN,
    SEED,
)

LOG_LEVEL = logging.INFO
logger = logging.getLogger(__name__)

def build_datasets():
    train_sequences = load_sequences(TRAIN_PATH)
    val_sequences = load_sequences(VAL_PATH)

    train_dataset = Sequence_Dataset(train_sequences, max_seq_len=MAX_SEQ_LEN)
    val_dataset = Sequence_Dataset(val_sequences, max_seq_len=MAX_SEQ_LEN)

    return train_dataset, val_dataset


def main():
    tokenizer = Character_Tokenizer.load(TOKENIZER_PATH)
    train_dataset, val_dataset = build_datasets()

    logger.info("词表大小 %d", len(tokenizer))
    logger.info("训练集样本数 %d", len(train_dataset))
    logger.info("验证集样本数 %d", len(val_dataset))


if __name__ == "__main__":
    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    main()

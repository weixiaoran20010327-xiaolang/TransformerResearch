import logging
import sys
from functools import partial
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Data.Sequence_IO import load_sequences
from Data.Sequence_Dataset import Sequence_Dataset
from Data.DataLoader import DataLoader
from Data.Collate import pad_collate
from Tokenizer.Character_Tokenizer import Character_Tokenizer

from Experiments.Tang_Poetry.Config import (
    TRAIN_PATH,
    VAL_PATH,
    TOKENIZER_PATH,
    MAX_SEQ_LEN,
    BATCH_SIZE,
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


def build_dataloaders(train_dataset, val_dataset, pad_id):
    collate_fn = partial(pad_collate, pad_id=pad_id)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        seed=SEED,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_fn,
    )

    return train_loader, val_loader


def log_dataloader_stats(name, loader, pad_id):
    total_tokens = 0
    valid_tokens = 0
    pad_tokens = 0
    batch_count = 0

    for X, Y in loader:
        batch_count += 1
        if X.shape != Y.shape:
            raise ValueError(f"{name}第 {batch_count} 批 X 和 Y 的形状不一致")
        if X.ndim != 2:
            raise ValueError(f"{name}第 {batch_count} 批 X 和 Y 必须是二维数组")
        if X.shape[1] > MAX_SEQ_LEN:
            raise ValueError(f"{name}第 {batch_count} 批序列长度超过 {MAX_SEQ_LEN}")

        pad_mask = Y == pad_id
        if not np.array_equal(X == pad_id, pad_mask):
            raise ValueError(f"{name}第 {batch_count} 批 X 和 Y 的 PAD 位置不一致")

        batch_pad = np.count_nonzero(pad_mask)
        total_tokens += Y.size
        valid_tokens += Y.size - batch_pad
        pad_tokens += batch_pad

    padding_ratio = pad_tokens / total_tokens if total_tokens else 0.0
    logger.info("%s共 %d 批，Token 总数 %d，有效目标 %d，PAD %d，填充率 %.2f%%",
                name, batch_count, total_tokens, valid_tokens, pad_tokens, 100 * padding_ratio)


def main():
    tokenizer = Character_Tokenizer.load(TOKENIZER_PATH)
    train_dataset, val_dataset = build_datasets()

    logger.info("词表大小 %d", len(tokenizer))
    logger.info("训练集样本数 %d", len(train_dataset))
    logger.info("验证集样本数 %d", len(val_dataset))

    train_loader, val_loader = build_dataloaders(
        train_dataset,
        val_dataset,
        tokenizer.pad_id,
    )

    log_dataloader_stats("训练集", train_loader, tokenizer.pad_id)
    log_dataloader_stats("验证集", val_loader, tokenizer.pad_id)


if __name__ == "__main__":
    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    main()

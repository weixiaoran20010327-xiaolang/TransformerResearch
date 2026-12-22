import logging
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Data.Sequence_IO import load_sequences
from Data.Sequence_Dataset import Sequence_Dataset
from Data.DataLoader import DataLoader
from Data.Collate import pad_collate
from Neural_Network.Optimizers.AdamW import AdamW
from Neural_Network.Loss.Cross_Entropy_Loss import Cross_Entropy_Loss
from Neural_Network.Transformer.Transformer_Model import Transformer_Model
from Tokenizer.Character_Tokenizer import Character_Tokenizer
from Training.Trainer import train_one_epoch, evaluate_loss

from Training.Checkpoint import save_checkpoint, load_checkpoint

from Experiments.Tang_Poetry.Config import (
    TRAIN_PATH,
    VAL_PATH,
    TOKENIZER_PATH,
    BEST_CHECKPOINT_PATH,
    LAST_CHECKPOINT_PATH,
    MAX_SEQ_LEN,
    NUM_LAYERS,
    D_MODEL,
    NUM_HEADS,
    D_K,
    D_V,
    D_FF,
    BATCH_SIZE,
    NUM_EPOCHS,
    LEARNING_RATE,
    BETA1,
    BETA2,
    EPS,
    WEIGHT_DECAY,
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


def build_model_config(vocab_size):
    return dict(
        vocab_size=vocab_size,
        max_seq_len=MAX_SEQ_LEN,
        num_layers=NUM_LAYERS,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        d_k=D_K,
        d_v=D_V,
        d_ff=D_FF,
    )


def build_model(vocab_size):
    return Transformer_Model(**build_model_config(vocab_size))


def build_optimizer(model):
    return AdamW(
        model.parameter_groups(weight_decay=WEIGHT_DECAY),
        lr=LEARNING_RATE,
        beta1=BETA1,
        beta2=BETA2,
        epsilon=EPS,
    )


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

    loader_state = train_loader.state_dict()
    try:
        log_dataloader_stats("训练集", train_loader, tokenizer.pad_id)
    finally:
        train_loader.load_state_dict(loader_state)
    log_dataloader_stats("验证集", val_loader, tokenizer.pad_id)

    np.random.seed(SEED)

    model = build_model(vocab_size=len(tokenizer))
    parameters = model.parameters()
    num_tensors = len(parameters)
    num_parameters = sum(param.data.size for param in parameters)

    logger.info("可学习参数张量数量 %d", num_tensors)
    logger.info("可学习标量参数总数 %d", num_parameters)

    optimizer = build_optimizer(model)
    loss_fn = Cross_Entropy_Loss()

    initial_val_loss = evaluate_loss(
        model,
        val_loader,
        loss_fn,
        ignore_index=tokenizer.pad_id,
    )

    logger.info(
        "Initial Validation Loss = %.6f | Perplexity = %.2f",
        initial_val_loss,
        np.exp(initial_val_loss),
    )

    model_config = build_model_config(len(tokenizer))
    best_val_loss = float("inf")
    
    for epoch in range(1, NUM_EPOCHS + 1):
        start_time = perf_counter()

        train_loss = train_one_epoch(
            model, train_loader, loss_fn, optimizer, ignore_index=tokenizer.pad_id
        )
        val_loss = evaluate_loss(
            model, val_loader, loss_fn, ignore_index=tokenizer.pad_id
        )
        val_perplexity = np.exp(val_loss)

        checkpoint_paths = [LAST_CHECKPOINT_PATH]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_paths.append(BEST_CHECKPOINT_PATH)

        for path in checkpoint_paths:
            save_checkpoint(
                path, model, optimizer, train_loader,
                epoch=epoch,
                best_val_loss=best_val_loss,
                model_config=model_config,
            )

        elapsed = perf_counter() - start_time
        logger.info(
            "Epoch %d/%d | Training Loss = %.6f | Validation Loss = %.6f | "
            "Validation Perplexity = %.2f | Time = %.2fs | Best Validation Loss = %.6f",
            epoch, NUM_EPOCHS, train_loss, val_loss, val_perplexity, elapsed, best_val_loss,
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    main()

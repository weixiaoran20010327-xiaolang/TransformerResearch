import json
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Data.Sequence_IO import save_sequences, load_sequences
from Tokenizer.Character_Tokenizer import Character_Tokenizer

from Experiments.Tang_Poetry.Config import (
    DATA_PATH,
    TRAIN_PATH,
    VAL_PATH,
    TOKENIZER_PATH,
    AUTHOR,
    SEED,
    VAL_RATIO,
)

LOG_LEVEL = logging.INFO
logger = logging.getLogger(__name__)


def load_poems(path, author):
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    poems = [
        "".join(record["paragraphs"])
        for record in records if record["author"] == author
    ]
    if not poems:
        raise ValueError(f"No poems found for author {author!r}.")

    return poems


def log_corpus_stats(poems):
    """仅在 DEBUG 模式下计算详细统计。"""
    lengths = [len(poem) for poem in poems]
    total = sum(lengths)
    logger.debug("诗歌总数量 %d，正文共 %d 个字符（含标点）", len(poems), total)
    logger.debug("最短 %d，最长 %d，平均 %.2f 个字符",
                 min(lengths), max(lengths), total / len(poems))

    counts = Counter("".join(poems))
    logger.debug("不同字符数（含标点） %d", len(counts))
    logger.debug("出现频率最高的 20 个字符（含标点）")
    for char, count in counts.most_common(20):
        logger.debug("%s 出现 %d 次", char, count)

    rare_types = sum(n <= 3 for n in counts.values())
    rare_count = sum(n for n in counts.values() if n <= 3)
    logger.debug("仅出现一次的字符数量 %d", sum(n == 1 for n in counts.values()))
    logger.debug("出现次数不超过 3 次的字符数量 %d", rare_types)
    logger.debug("低频字符占词表 %.2f%%，占语料 %.2f%%",
                 100 * rare_types / len(counts), 100 * rare_count / total)

    poem_counts = Counter(poems)
    logger.debug("正文互不相同的诗歌数量 %d", len(poem_counts))
    logger.debug("出现两次及以上的不同正文数量 %d",
                 sum(n >= 2 for n in poem_counts.values()))
    logger.debug("去重需要删除的记录数 %d", len(poems) - len(poem_counts))


def split_poems(poems, val_ratio, seed):
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1 (exclusive).")

    val_size = round(len(poems) * val_ratio)
    if not 0 < val_size < len(poems):
        raise ValueError("Training and validation sets must both be non-empty.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(poems))
    val_poems = [poems[i] for i in indices[:val_size]]
    train_poems = [poems[i] for i in indices[val_size:]]

    assert set(train_poems).isdisjoint(val_poems)
    assert len(train_poems) + len(val_poems) == len(poems)

    return train_poems, val_poems


def build_tokenizer(train_poems):
    tokenizer = Character_Tokenizer(
        text="".join(train_poems),
        unk_token="<UNK>",
        bos_token="<BOS>",
        eos_token="<EOS>",
        pad_token="<PAD>",
    )
    return tokenizer


def encode_poems(poems, tokenizer):
    sequences = [
        tokenizer.encode(poem, add_bos=True, add_eos=True)
        for poem in poems
    ]
    return sequences


def verify_sequences(sequences, loaded_sequences):
    if len(sequences) != len(loaded_sequences):
        raise ValueError(
            f"Expected {len(sequences)} sequences, got {len(loaded_sequences)}."
        )

    for i, (original, loaded) in enumerate(zip(sequences, loaded_sequences)):
        if not np.array_equal(original, loaded):
            raise ValueError(f"Token IDs differ at sequence index {i}.")


def main():
    poems = load_poems(DATA_PATH, AUTHOR)
    if logger.isEnabledFor(logging.DEBUG):
        log_corpus_stats(poems)

    train_poems, val_poems = split_poems(poems, VAL_RATIO, SEED)
    logger.info("训练集 %d 首诗，验证集 %d 首诗", len(train_poems), len(val_poems))

    tokenizer = build_tokenizer(train_poems)
    tokenizer.save(TOKENIZER_PATH)
    logger.info("词表大小 %d", len(tokenizer))

    train_sequences = encode_poems(train_poems, tokenizer)
    val_sequences = encode_poems(val_poems, tokenizer)

    for name, sequences in (("训练集", train_sequences), ("验证集", val_sequences)):
        token_count = sum(len(seq) for seq in sequences)
        unk_count = sum(seq.count(tokenizer.unk_id) for seq in sequences)
        logger.info("%s Token 总数 %d（含 BOS、EOS），UNK 数量 %d",
                    name, token_count, unk_count)

    save_sequences(TRAIN_PATH, train_sequences)
    save_sequences(VAL_PATH, val_sequences)

    verify_sequences(train_sequences, load_sequences(TRAIN_PATH))
    verify_sequences(val_sequences, load_sequences(VAL_PATH))
    logger.info("训练集和验证集序列已保存，重新加载后与原序列一致")


if __name__ == "__main__":
    logging.basicConfig(
        level=LOG_LEVEL,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    main()

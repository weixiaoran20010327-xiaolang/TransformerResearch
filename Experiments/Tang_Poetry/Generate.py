import logging
import sys
from pathlib import Path

import numpy as np
from numbers import Integral

from Generation.Text_Generation import generate

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Auto_Diff.Grad_Mode import no_grad
from Neural_Network.Transformer.Transformer_Model import Transformer_Model
from Tokenizer.Character_Tokenizer import Character_Tokenizer
from Training.Checkpoint import load_checkpoint

from Experiments.Tang_Poetry.Config import (
    TOKENIZER_PATH,
    BEST_CHECKPOINT_PATH,
    LAST_CHECKPOINT_PATH,
)

logger = logging.getLogger(__name__)

def load_model(checkpoint_path, tokenizer):
    checkpoint = load_checkpoint(checkpoint_path)

    model_config = checkpoint["model_config"]
    if model_config["vocab_size"] != len(tokenizer):
        raise ValueError(
            f"Checkpoint vocab_size ({model_config['vocab_size']}) "
            f"does not match tokenizer size ({len(tokenizer)})."
        )

    model = Transformer_Model(**model_config)
    model.load_state_dict(checkpoint["model"])

    logger.info(
        "Loaded checkpoint | Epoch %d | Best validation loss %.4f",
        checkpoint["epoch"], checkpoint["best_val_loss"],
    )
    return model

def main():
    tokenizer = Character_Tokenizer.load(TOKENIZER_PATH)

    model = load_model(
        BEST_CHECKPOINT_PATH,
        tokenizer,
    )

    prompt = "月"

    for top_k in (1, 5, 10, 20, 50, 100, None):
        text = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_new_tokens=100,
            temperature=0.8,
            top_k=top_k,
            seed=42,
        )

        print(f"\nTop-k = {top_k}")
        print("-" * 50)
        print(text)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    main()

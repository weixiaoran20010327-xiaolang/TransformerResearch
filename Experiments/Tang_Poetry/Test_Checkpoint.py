import numpy as np

from Training.Checkpoint import load_checkpoint
from Training.Trainer import evaluate_loss

from Neural_Network.Transformer.Transformer_Model import Transformer_Model
from Neural_Network.Loss.Cross_Entropy_Loss import Cross_Entropy_Loss
from Tokenizer.Character_Tokenizer import Character_Tokenizer

from Experiments.Tang_Poetry.Train import (
    build_datasets,
    build_dataloaders,
    build_optimizer,
)

from Experiments.Tang_Poetry.Config import (
    TOKENIZER_PATH,
    BEST_CHECKPOINT_PATH,
    LAST_CHECKPOINT_PATH,
)


def main():
    tokenizer = Character_Tokenizer.load(TOKENIZER_PATH)

    train_dataset, val_dataset = build_datasets()

    train_loader, val_loader = build_dataloaders(
        train_dataset, val_dataset, tokenizer.pad_id
    )

    # 1. Load checkpoints
    best = load_checkpoint(BEST_CHECKPOINT_PATH)
    last = load_checkpoint(LAST_CHECKPOINT_PATH)

    assert best["epoch"] == last["epoch"] == 1
    assert best["model"].keys() == last["model"].keys()

    for name in best["model"]:
        np.testing.assert_array_equal(
            best["model"][name],
            last["model"][name],
        )

    print("[PASS] Best and last model parameters match")

    # 2. Restore model
    model = Transformer_Model(**last["model_config"])
    model.load_state_dict(last["model"])

    print("[PASS] Model restored")

    # 3. Restore optimizer
    optimizer = build_optimizer(model)
    optimizer.load_state_dict(
        last["optimizer"], model.named_parameters()
    )

    assert optimizer.t == 77
    print(f"[PASS] AdamW restored, step = {optimizer.t}")

    # 4. Restore DataLoader
    train_loader.load_state_dict(last["train_loader"])

    np.testing.assert_equal(
        train_loader.state_dict(),
        last["train_loader"],
    )

    print("[PASS] DataLoader RNG state restored")

    # 5. Evaluate with fixed model parameters
    loss_fn = Cross_Entropy_Loss()

    train_loss = evaluate_loss(
        model, train_loader, loss_fn,
        ignore_index=tokenizer.pad_id,
    )

    val_loss = evaluate_loss(
        model, val_loader, loss_fn,
        ignore_index=tokenizer.pad_id,
    )

    np.testing.assert_allclose(
        val_loss,
        last["best_val_loss"],
        atol=1e-10,
        rtol=1e-10,
    )

    print("[PASS] Validation loss reproduced")

    print("\n========== Epoch 1 Evaluation ==========")
    print(f"Training Loss       = {train_loss:.6f}")
    print(f"Validation Loss     = {val_loss:.6f}")
    print(f"Training PPL        = {np.exp(train_loss):.2f}")
    print(f"Validation PPL      = {np.exp(val_loss):.2f}")
    print(f"Generalization Gap  = {val_loss - train_loss:.6f}")


if __name__ == "__main__":
    main()
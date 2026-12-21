import numpy as np

from Tokenizer.Character_Tokenizer import Character_Tokenizer
from Data.Language_Model_Dataset import Language_Model_Dataset
from Data.DataLoader import DataLoader

from Neural_Network.Transformer.Transformer_Model import Transformer_Model
from Neural_Network.Loss.Cross_Entropy_Loss import Cross_Entropy_Loss
from Neural_Network.Optimizers.AdamW import AdamW

from Training.Trainer import train_one_epoch

from Auto_Diff.Grad_Mode import no_grad


def evaluate_loss(model, dataloader, loss_fn, *, ignore_index=None):

    total_loss = 0.0
    total_tokens = 0

    with no_grad():
        for X, Y in dataloader:
            logits = model.forward(X)
            loss = loss_fn.forward(logits, Y, ignore_index=ignore_index)
            loss_value = float(loss.data)

            if not np.isfinite(loss_value):
                raise FloatingPointError(f"Non-finite evaluation loss: {loss_value}")

            valid_tokens = Y.size if ignore_index is None else np.count_nonzero(Y != ignore_index)
            total_loss += loss_value * valid_tokens
            total_tokens += valid_tokens

    if total_tokens == 0:
        raise ValueError("No evaluation tokens were processed.")

    return total_loss / total_tokens


if __name__ == "__main__":

    np.random.seed(42)

    # ==========================================
    # 1. Prepare corpus and data
    # ==========================================

    text = "春眠不觉晓，处处闻啼鸟。" * 20

    tokenizer = Character_Tokenizer(text)
    token_ids = tokenizer.encode(text)

    dataset = Language_Model_Dataset(
        token_ids,
        seq_len=12,
        stride=2
    )

    train_loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        drop_last=False,
        seed=42
    )

    eval_loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        drop_last=False
    )

    # ==========================================
    # 2. Initialize Transformer
    # ==========================================

    model = Transformer_Model(
        vocab_size=len(tokenizer),
        max_seq_len=12,
        num_layers=2,
        d_model=16,
        num_heads=2,
        d_k=8,
        d_v=8,
        d_ff=32
    )

    loss_fn = Cross_Entropy_Loss()

    optimizer = AdamW(
        model.parameter_groups(weight_decay=0.01),
        lr=0.003
    )

    initial_parameters = [
        p.data.copy() for p in model.parameters()
    ]

    print("=" * 60)
    print("Transformer Training Integration Test")
    print("=" * 60)

    print(f"Vocabulary size: {len(tokenizer)}")
    print(f"Corpus tokens:   {len(token_ids)}")
    print(f"Dataset samples: {len(dataset)}")
    print(f"Batches/epoch:   {len(train_loader)}")
    print(
        f"Parameters:      "
        f"{sum(p.data.size for p in model.parameters())}"
    )

    # ==========================================
    # 3. Initial empirical risk
    # ==========================================

    initial_loss = evaluate_loss(
        model, eval_loader, loss_fn
    )

    assert np.isfinite(initial_loss)

    print(f"\nInitial loss: {initial_loss:.8f}")
    print(f"Uniform baseline: {np.log(len(tokenizer)):.8f}")

    # ==========================================
    # 4. Training
    # ==========================================

    num_epochs = 20

    train_history = []
    eval_history = [initial_loss]

    for epoch in range(num_epochs):

        train_loss = train_one_epoch(
            model,
            train_loader,
            loss_fn,
            optimizer
        )

        eval_loss = evaluate_loss(
            model,
            eval_loader,
            loss_fn
        )

        assert np.isfinite(train_loss)
        assert np.isfinite(eval_loss)

        train_history.append(train_loss)
        eval_history.append(eval_loss)

        print(
            f"Epoch {epoch + 1:02d}/{num_epochs} | "
            f"Train Loss: {train_loss:.8f} | "
            f"Eval Loss: {eval_loss:.8f} | "
            f"Perplexity: {np.exp(eval_loss):.6f}"
        )

    # ==========================================
    # 5. Verify optimizer step count
    # ==========================================

    expected_steps = num_epochs * len(train_loader)

    assert optimizer.t == expected_steps

    print("\n[PASS] Optimizer step count")

    # ==========================================
    # 6. Verify parameter updates
    # ==========================================

    parameter_change = np.sqrt(
        sum(
            np.sum((p.data - p0) ** 2)
            for p, p0 in zip(
                model.parameters(),
                initial_parameters
            )
        )
    )

    assert np.isfinite(parameter_change)
    assert parameter_change > 0

    print("[PASS] Model parameters updated")
    print(f"Parameter change norm: {parameter_change:.8f}")

    # ==========================================
    # 7. Verify learning
    # ==========================================

    final_loss = eval_history[-1]

    assert final_loss < initial_loss
    assert final_loss < 0.5 * initial_loss

    print("[PASS] Empirical risk decreased")
    print("[PASS] Loss reduced by more than 50%")

    # ==========================================
    # 8. Empty DataLoader
    # ==========================================

    empty_loader = DataLoader(
        dataset,
        batch_size=len(dataset) + 1,
        drop_last=True
    )

    steps_before = optimizer.t

    try:
        train_one_epoch(
            model,
            empty_loader,
            loss_fn,
            optimizer
        )
    except ValueError:
        print("[PASS] Empty DataLoader rejected")
    else:
        raise AssertionError(
            "[FAIL] Empty DataLoader not rejected"
        )

    assert optimizer.t == steps_before

    print("[PASS] No optimizer update for empty DataLoader")

    # ==========================================
    # 9. Final report
    # ==========================================

    reduction = 100 * (1 - final_loss / initial_loss)

    print("\n" + "=" * 60)
    print(f"Initial loss:    {initial_loss:.8f}")
    print(f"Final loss:      {final_loss:.8f}")
    print(f"Loss reduction:  {reduction:.2f}%")
    print(f"Optimizer steps: {optimizer.t}")
    print("ALL TRAINING INTEGRATION TESTS PASSED")
    print("=" * 60)

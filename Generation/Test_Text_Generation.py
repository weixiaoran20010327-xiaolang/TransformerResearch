from types import SimpleNamespace

import numpy as np

from Generation.Text_Generation import greedy_generate
from Tokenizer.Character_Tokenizer import Character_Tokenizer
from Data.Language_Model_Dataset import Language_Model_Dataset
from Data.DataLoader import DataLoader
from Neural_Network.Transformer.Transformer_Model import Transformer_Model
from Neural_Network.Loss.Cross_Entropy_Loss import Cross_Entropy_Loss
from Neural_Network.Optimizers.AdamW import AdamW
from Training.Trainer import train_one_epoch


def expect_error(error_type, func, *args):
    try:
        func(*args)
    except error_type:
        return
    raise AssertionError(f"Expected {error_type.__name__}")


class MockModel:
    def __init__(self, vocab_size, max_seq_len=4):
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.contexts = []

    def forward(self, X):
        assert X.ndim == 2
        assert X.shape[0] == 1
        assert 0 < X.shape[1] <= self.max_seq_len
        assert np.issubdtype(X.dtype, np.integer)

        self.contexts.append(X.copy())

        B, T = X.shape
        logits = np.zeros((B, T, self.vocab_size))

        # Predict the next token cyclically.
        next_id = (int(X[0, -1]) + 1) % self.vocab_size
        logits[0, -1, next_id] = 10.0

        return SimpleNamespace(data=logits)


class NonFiniteModel(MockModel):
    def __init__(self, vocab_size, invalid_value):
        super().__init__(vocab_size)
        self.invalid_value = invalid_value

    def forward(self, X):
        result = super().forward(X)
        result.data[0, -1, 0] = self.invalid_value
        return result


def test_generation_logic():
    print("\n=== Generation Logic Tests ===")

    tokenizer = Character_Tokenizer("abcde")
    model = MockModel(len(tokenizer))

    # 1. Exact greedy generation
    result = greedy_generate(model, tokenizer, "ab", 6)
    assert result == "abcdeabc"
    print("[PASS] Exact greedy generation")

    # 2. Generation length and prompt preservation
    assert len(result) == 8
    assert result.startswith("ab")
    print("[PASS] Length and prompt preservation")

    # 3. Deterministic generation
    repeated = greedy_generate(model, tokenizer, "ab", 6)
    assert repeated == result
    print("[PASS] Deterministic generation")

    # 4. Sliding context window
    model.contexts.clear()
    greedy_generate(model, tokenizer, "ab", 6)

    expected_contexts = [
        "ab",
        "abc",
        "abcd",
        "bcde",
        "cdea",
        "deab",
    ]

    assert len(model.contexts) == len(expected_contexts)

    for context, expected in zip(
        model.contexts, expected_contexts
    ):
        assert tokenizer.decode(context[0]) == expected

    print("[PASS] Sliding context window")

    # 5. Prompt longer than context window
    model.contexts.clear()

    result = greedy_generate(
        model, tokenizer, "abcdeabc", 1
    )

    assert result == "abcdeabcd"
    assert tokenizer.decode(model.contexts[0][0]) == "eabc"

    print("[PASS] Long prompt truncation")

    # 6. Zero new tokens
    model.contexts.clear()

    assert greedy_generate(
        model, tokenizer, "abc", 0
    ) == "abc"

    assert len(model.contexts) == 0

    print("[PASS] Zero new tokens without forward pass")

    # 7. NumPy integer compatibility
    assert greedy_generate(
        model, tokenizer, "a", np.int64(2)
    ) == "abc"

    print("[PASS] NumPy integer compatibility")

    # 8. Invalid arguments
    expect_error(
        ValueError, greedy_generate,
        model, tokenizer, "", 1
    )

    expect_error(
        ValueError, greedy_generate,
        model, tokenizer, "abc", -1
    )

    for invalid in [True, False, 1.5, "3", None]:
        expect_error(
            TypeError, greedy_generate,
            model, tokenizer, "abc", invalid
        )

    expect_error(
        ValueError, greedy_generate,
        model, tokenizer, "xyz", 1
    )

    print("[PASS] Invalid argument validation")

    # 9. Non-finite logits
    for invalid_value in [np.nan, np.inf, -np.inf]:
        invalid_model = NonFiniteModel(
            len(tokenizer), invalid_value
        )

        expect_error(
            FloatingPointError, greedy_generate,
            invalid_model, tokenizer, "ab", 1
        )

    print("[PASS] Non-finite logits validation")

    print("All generation logic tests passed.")


def test_trained_transformer():
    print("\n=== End-to-End Transformer Generation ===")

    np.random.seed(42)

    poem = "春眠不觉晓，处处闻啼鸟。"
    text = poem * 20

    tokenizer = Character_Tokenizer(text)
    token_ids = tokenizer.encode(text)

    dataset = Language_Model_Dataset(
        token_ids,
        seq_len=12,
        stride=2,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        drop_last=False,
        seed=42,
    )

    model = Transformer_Model(
        vocab_size=len(tokenizer),
        max_seq_len=12,
        num_layers=2,
        d_model=16,
        num_heads=2,
        d_k=8,
        d_v=8,
        d_ff=32,
    )

    loss_fn = Cross_Entropy_Loss()

    optimizer = AdamW(
        model.parameter_groups(weight_decay=0.01),
        lr=0.003,
    )

    prompt = "春眠"
    max_new_tokens = 10

    # Generation before training
    before_training = greedy_generate(
        model, tokenizer, prompt, max_new_tokens
    )

    print(f"\nPrompt:          {prompt}")
    print(f"Before training: {before_training}")

    # Train the model
    print("\nTraining...")

    for epoch in range(1, 21):
        loss = train_one_epoch(
            model,
            dataloader,
            loss_fn,
            optimizer,
        )

        assert np.isfinite(loss)

        if epoch == 1 or epoch % 5 == 0:
            generated = greedy_generate(
                model,
                tokenizer,
                prompt,
                max_new_tokens,
            )

            print(
                f"Epoch {epoch:02d} | "
                f"Loss: {loss:.8f} | "
                f"Generated: {generated}"
            )

    # Generation after training
    after_training = greedy_generate(
        model, tokenizer, prompt, max_new_tokens
    )

    expected = poem

    print("\n=== Final Results ===")
    print(f"Before training: {before_training}")
    print(f"After training:  {after_training}")
    print(f"Expected:        {expected}")

    assert len(after_training) == len(prompt) + max_new_tokens
    assert after_training.startswith(prompt)

    assert greedy_generate(
        model, tokenizer, prompt, max_new_tokens
    ) == after_training

    print("[PASS] Trained model generation")

    # Compare generated continuation with training text.
    target = expected[len(prompt):]
    generated = after_training[len(prompt):]

    accuracy = sum(
        a == b for a, b in zip(generated, target)
    ) / len(target)

    print(f"Continuation match: {accuracy:.2%}")

    if after_training == expected:
        print("[PASS] Exact poem reconstruction")
    else:
        print("[INFO] Poem not reconstructed exactly")

    # Generation beyond the maximum context length
    long_generation = greedy_generate(
        model, tokenizer, prompt, 46
    )

    assert len(long_generation) == 48
    assert long_generation.startswith(prompt)

    print("\nLong generation:")
    print(long_generation)

    print("[PASS] Generation beyond maximum context length")


if __name__ == "__main__":
    test_generation_logic()
    test_trained_transformer()

    print("\nAll required tests passed.")
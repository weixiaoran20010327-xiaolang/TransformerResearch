from numbers import Integral


class Character_Tokenizer:

    def __init__(self, text):

        if not isinstance(text, str):
            raise TypeError("Training text must be a string.")

        if len(text) == 0:
            raise ValueError("Training text must not be empty.")

        self.vocab = sorted(set(text))

        self.char_to_id = {
            char: i for i, char in enumerate(self.vocab)
        }

        self.id_to_char = {
            i: char for i, char in enumerate(self.vocab)
        }

    def encode(self, text):

        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        ids = []

        for char in text:
            if char not in self.char_to_id:
                raise ValueError(f"Unknown character: {char!r}")

            ids.append(self.char_to_id[char])

        return ids

    def decode(self, ids):

        chars = []

        for i in ids:

            if isinstance(i, bool) or not isinstance(i, Integral):
                raise TypeError("Token IDs must be integers.")

            if not 0 <= i < len(self.vocab):
                raise IndexError(f"Token ID out of bounds: {i}")

            chars.append(self.id_to_char[i])

        return "".join(chars)

    def __len__(self):
        return len(self.vocab)




if __name__ == "__main__":

    import numpy as np

    def check(condition, name):
        assert condition, f"[FAIL] {name}"
        print(f"[PASS] {name}")

    def expect_error(func, error_type, name):
        try:
            func()
        except error_type:
            print(f"[PASS] {name}")
        else:
            raise AssertionError(f"[FAIL] {name}")

    print("=" * 60)
    print("Character Tokenizer Tests")
    print("=" * 60)

    text = "春眠不觉晓，处处闻啼鸟。"
    tokenizer = Character_Tokenizer(text)

    # 1. Vocabulary construction
    check(
        tokenizer.vocab == sorted(set(text)),
        "Vocabulary construction"
    )

    check(
        len(tokenizer) == 11,
        "Vocabulary size"
    )

    check(
        len(tokenizer.char_to_id) == len(tokenizer.id_to_char)
        == len(tokenizer),
        "Mapping size consistency"
    )

    # 2. Mapping consistency
    check(
        all(
            tokenizer.id_to_char[tokenizer.char_to_id[c]] == c
            for c in tokenizer.vocab
        ),
        "Bidirectional mapping consistency"
    )

    check(
        set(tokenizer.char_to_id.values())
        == set(range(len(tokenizer))),
        "Contiguous token IDs"
    )

    # 3. Encoding
    simple = Character_Tokenizer("cbacba")

    check(
        simple.encode("abca") == [0, 1, 2, 0],
        "Encoding correctness"
    )

    # 4. Decoding
    check(
        simple.decode([0, 1, 2, 0]) == "abca",
        "Decoding correctness"
    )

    # 5. Round-trip consistency
    ids = tokenizer.encode(text)

    check(
        tokenizer.decode(ids) == text,
        "Text round-trip consistency"
    )

    check(
        tokenizer.encode(tokenizer.decode(ids)) == ids,
        "Token ID round-trip consistency"
    )

    # 6. Repeated characters
    repeated_ids = tokenizer.encode("处处处")

    check(
        repeated_ids == [tokenizer.char_to_id["处"]] * 3,
        "Repeated characters"
    )

    # 7. Deterministic vocabulary
    reversed_tokenizer = Character_Tokenizer(text[::-1])

    check(
        tokenizer.char_to_id == reversed_tokenizer.char_to_id,
        "Deterministic vocabulary"
    )

    # 8. Empty inputs
    check(
        tokenizer.encode("") == [],
        "Empty text encoding"
    )

    check(
        tokenizer.decode([]) == "",
        "Empty token sequence decoding"
    )

    # 9. NumPy compatibility
    for dtype in [np.int32, np.int64]:
        numpy_ids = np.array(ids, dtype=dtype)

        check(
            tokenizer.decode(numpy_ids) == text,
            f"NumPy compatibility: {dtype.__name__}"
        )

    # 10. Whitespace and punctuation
    special_text = "春眠\n不觉晓，\t处处 闻啼鸟。"
    special_tokenizer = Character_Tokenizer(special_text)

    check(
        special_tokenizer.decode(
            special_tokenizer.encode(special_text)
        ) == special_text,
        "Whitespace and punctuation preservation"
    )

    # 11. Single-character vocabulary
    single = Character_Tokenizer("春春春")

    check(
        len(single) == 1
        and single.encode("春春") == [0, 0]
        and single.decode([0, 0]) == "春春",
        "Single-character vocabulary"
    )

    # 12. Invalid constructor inputs
    expect_error(
        lambda: Character_Tokenizer(123),
        TypeError,
        "Reject non-string training text"
    )

    expect_error(
        lambda: Character_Tokenizer(""),
        ValueError,
        "Reject empty training text"
    )

    # 13. Invalid encoding inputs
    expect_error(
        lambda: tokenizer.encode(123),
        TypeError,
        "Reject non-string encoding input"
    )

    expect_error(
        lambda: tokenizer.encode("月"),
        ValueError,
        "Reject unknown character"
    )

    # 14. Invalid decoding inputs
    expect_error(
        lambda: tokenizer.decode([-1]),
        IndexError,
        "Reject negative token ID"
    )

    expect_error(
        lambda: tokenizer.decode([len(tokenizer)]),
        IndexError,
        "Reject out-of-range token ID"
    )

    expect_error(
        lambda: tokenizer.decode([1.0]),
        TypeError,
        "Reject floating-point token ID"
    )

    expect_error(
        lambda: tokenizer.decode([True]),
        TypeError,
        "Reject boolean token ID"
    )

    expect_error(
        lambda: tokenizer.decode(["1"]),
        TypeError,
        "Reject string token ID"
    )

    expect_error(
        lambda: tokenizer.decode(None),
        TypeError,
        "Reject non-iterable token sequence"
    )

    # Display an encoding example
    print("\n" + "=" * 60)
    print("Vocabulary:", tokenizer.vocab)
    print("Vocabulary size:", len(tokenizer))
    print("Original text:", text)
    print("Encoded IDs:", ids)
    print("Decoded text:", tokenizer.decode(ids))

    print("=" * 60)
    print("ALL CHARACTER TOKENIZER TESTS PASSED")
    print("=" * 60)
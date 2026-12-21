import json
from numbers import Integral
from pathlib import Path


class Character_Tokenizer:

    def __init__(self, text, *, unk_token=None, bos_token=None, eos_token=None, pad_token=None):

        if not isinstance(text, str):
            raise TypeError("Training text must be a string.")

        if len(text) == 0:
            raise ValueError("Training text must not be empty.")

        self.unk_token = unk_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.pad_token = pad_token
        self.vocab = sorted(set(text))

        special_tokens = [unk_token, bos_token, eos_token, pad_token]
        for token in special_tokens:
            if token is None:
                continue
            if not isinstance(token, str):
                raise TypeError("Special tokens must be strings.")
            if not token:
                raise ValueError("Special tokens must not be empty.")
            if token in self.vocab:
                raise ValueError(f"Token already in vocabulary: {token!r}")
            self.vocab.append(token)

        self.char_to_id = {
            char: i for i, char in enumerate(self.vocab)
        }

        self.id_to_char = {
            i: char for i, char in enumerate(self.vocab)
        }

        self.unk_id = self.char_to_id.get(unk_token)
        self.bos_id = self.char_to_id.get(bos_token)
        self.eos_id = self.char_to_id.get(eos_token)
        self.pad_id = self.char_to_id.get(pad_token)

    def encode(self, text, *, add_bos=False, add_eos=False):

        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        if add_bos and self.bos_id is None:
            raise ValueError("add_bos=True requires a configured bos_token.")
        if add_eos and self.eos_id is None:
            raise ValueError("add_eos=True requires a configured eos_token.")

        ids = []
        if add_bos:
            ids.append(self.bos_id)

        for char in text:
            token_id = self.char_to_id.get(char, self.unk_id)
            if token_id is None:
                raise ValueError(f"Unknown character: {char!r}")

            ids.append(token_id)

        if add_eos:
            ids.append(self.eos_id)

        return ids

    def decode(self, ids, *, skip_boundary_tokens=False, skip_pad=False):

        chars = []

        for i in ids:

            if isinstance(i, bool) or not isinstance(i, Integral):
                raise TypeError("Token IDs must be integers.")

            if not 0 <= i < len(self.vocab):
                raise IndexError(f"Token ID out of bounds: {i}")

            if skip_boundary_tokens and i in (self.bos_id, self.eos_id):
                continue

            if skip_pad and i == self.pad_id:
                continue

            chars.append(self.id_to_char[i])

        return "".join(chars)

    def save(self, path):
        data = {
            "vocab": self.vocab,
            "unk_token": self.unk_token,
            "bos_token": self.bos_token,
            "eos_token": self.eos_token,
            "pad_token": self.pad_token,
        }

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

    @classmethod
    def load(cls, path):

        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)

        vocab = data["vocab"]
        unk_token = data["unk_token"]
        bos_token = data["bos_token"]
        eos_token = data["eos_token"]
        pad_token = data.get("pad_token")

        if not isinstance(vocab, list) or not all(
            isinstance(token, str) and token for token in vocab
        ):
            raise ValueError("Invalid vocabulary.")

        special_tokens = [
            token for token in (unk_token, bos_token, eos_token, pad_token)
            if token is not None
        ]

        normal_chars = [
            token for token in vocab
            if token not in special_tokens
        ]

        tokenizer = cls(
            text="".join(normal_chars),
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
        )

        if tokenizer.vocab != vocab:
            raise ValueError(
                "Reconstructed vocabulary does not match saved vocabulary."
            )

        return tokenizer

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

    check(tokenizer.unk_token is None and tokenizer.unk_id is None,
          "Unknown token disabled by default")
    with_unk = Character_Tokenizer(text, unk_token="<UNK>")
    check(
        with_unk.vocab == tokenizer.vocab + ["<UNK>"]
        and with_unk.unk_token == "<UNK>"
        and with_unk.unk_id == with_unk.char_to_id["<UNK>"] == len(tokenizer)
        and with_unk.decode([with_unk.unk_id]) == "<UNK>",
        "Unknown token appended with consistent mappings"
    )
    for invalid, error in [(123, TypeError), ("", ValueError), ("春", ValueError)]:
        expect_error(
            lambda: Character_Tokenizer(text, unk_token=invalid),
            error,
            f"Reject invalid unknown token {invalid!r}"
        )

    check(
        with_unk.encode(with_unk.vocab[0] + "月月") == [0, with_unk.unk_id, with_unk.unk_id],
        "Preserve ID zero and encode each unknown character"
    )

    full = Character_Tokenizer(
        "cba", unk_token="<UNK>", bos_token="<BOS>", eos_token="<EOS>"
    )
    check(
        full.vocab == ["a", "b", "c", "<UNK>", "<BOS>", "<EOS>"]
        and (full.unk_id, full.bos_id, full.eos_id) == (3, 4, 5),
        "Special token order and IDs"
    )
    eos_only = Character_Tokenizer("abc", eos_token="<EOS>")
    check(
        (eos_only.unk_id, eos_only.bos_id, eos_only.eos_id) == (None, None, 3),
        "Disabled tokens reserve no IDs"
    )
    expect_error(
        lambda: Character_Tokenizer(text, bos_token="<X>", eos_token="<X>"),
        ValueError,
        "Reject duplicate special tokens"
    )

    check(full.encode("ab") == [0, 1], "No boundaries by default")
    check(full.encode("ab", add_bos=True) == [4, 0, 1], "BOS only")
    check(full.encode("ab", add_eos=True) == [0, 1, 5], "EOS only")
    check(
        full.encode("ab", add_bos=True, add_eos=True) == [4, 0, 1, 5],
        "Both boundaries"
    )
    check(
        full.encode("", add_bos=True, add_eos=True) == [4, 5],
        "Boundaries around empty text"
    )
    expect_error(lambda: simple.encode("a", add_bos=True), ValueError, "Missing BOS")
    expect_error(lambda: simple.encode("a", add_eos=True), ValueError, "Missing EOS")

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

    bounded = full.encode("a?", add_bos=True, add_eos=True)
    check(full.decode(bounded) == "<BOS>a<UNK><EOS>", "Decode all tokens by default")
    check(
        full.decode(bounded * 2, skip_boundary_tokens=True) == "a<UNK>a<UNK>",
        "Skip all boundaries and preserve unknown tokens"
    )
    check(
        simple.decode([0, 1], skip_boundary_tokens=True) == "ab"
        and eos_only.decode([0, eos_only.eos_id], skip_boundary_tokens=True) == "a",
        "Support missing boundary tokens"
    )
    expect_error(
        lambda: full.decode([float(full.bos_id)], skip_boundary_tokens=True),
        TypeError,
        "Validate IDs before skipping boundaries"
    )

    padded = Character_Tokenizer(
        "a", unk_token="<UNK>", bos_token="<BOS>", eos_token="<EOS>", pad_token="<PAD>"
    )
    sequence = padded.encode("a?", add_bos=True, add_eos=True) + [padded.pad_id] * 2
    check(padded.decode(sequence) == "<BOS>a<UNK><EOS><PAD><PAD>", "Keep PAD by default")
    check(padded.decode(sequence, skip_pad=True) == "<BOS>a<UNK><EOS>", "Skip PAD only")
    check(padded.decode(sequence, skip_boundary_tokens=True) == "a<UNK><PAD><PAD>",
          "Keep PAD when skipping boundaries")
    check(padded.decode(sequence, skip_boundary_tokens=True, skip_pad=True) == "a<UNK>",
          "Skip boundaries and PAD together")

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

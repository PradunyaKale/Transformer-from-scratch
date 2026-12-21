class CharacterTokenizer:
    def __init__(self, text: str) -> None:
        if not text:
            raise ValueError("Tokenizer text must contain at least one character.")

        characters = sorted(set(text))
        self._char_to_id = {char: token_id for token_id, char in enumerate(characters)}
        self._id_to_char = dict(enumerate(characters))

    @property
    def vocab_size(self) -> int:
        return len(self._char_to_id)

    def encode(self, text: str) -> list[int]:
        return [self._char_to_id[char] for char in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._id_to_char[token_id] for token_id in token_ids)

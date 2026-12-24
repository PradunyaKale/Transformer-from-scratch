class CharacterTokenizer:
    def __init__(
        self, text: str, *, unknown_character: str | None = None, add_sequence_tokens: bool = False
    ) -> None:
        if not text:
            raise ValueError("Tokenizer text must contain at least one character.")
        if unknown_character is not None and len(unknown_character) != 1:
            raise ValueError("The unknown character must be a single character.")

        characters = set(text)
        if unknown_character is not None:
            characters.add(unknown_character)
        ordered_characters = sorted(characters)
        self._char_to_id = {char: token_id for token_id, char in enumerate(ordered_characters)}
        self._id_to_token = dict(enumerate(ordered_characters))
        self._unknown_id = self._char_to_id[unknown_character] if unknown_character is not None else None
        self.special_token_ids: dict[str, int] = {}
        if add_sequence_tokens:
            self.special_token_ids = {
                token: len(ordered_characters) + offset
                for offset, token in enumerate(("<pad>", "<bos>", "<eos>"))
            }
            self._id_to_token.update(
                (token_id, token) for token, token_id in self.special_token_ids.items()
            )

    @property
    def vocabulary(self) -> str:
        return "".join(self._char_to_id)

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_token)

    def encode(self, text: str) -> list[int]:
        if self._unknown_id is not None:
            return [self._char_to_id.get(char, self._unknown_id) for char in text]
        return [self._char_to_id[char] for char in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._id_to_token[token_id] for token_id in token_ids)

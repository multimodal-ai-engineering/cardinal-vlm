# Contributing

## Submitting a card

Cards are the easiest way to add to Cardinal. A card is one file in `cardinal/cards/`; see `docs/cardinal/writing_a_card.md`.

A card pull request needs:

1. One file in `cardinal/cards/` with a `card(index)` function, and nothing outside that file except tests and, if needed, new labels in `cardinal/labels.txt`.
2. A test in `tests/test_cardinal_cards.py` that checks the card's numbers on the synthetic index. Tests use synthetic images only. Never include your own photos, file names, captions or places in code, tests, screenshots or the pull request.
3. Every number computed from the index. If a number is a proxy, the card's `note` says what it measures and what it does not.
4. Privacy rules: no network calls, no face recognition, no identifying people. Themes and labels describe scenes and activities, not who is in a photo. Places stay at city level and only appear when the user passes `--places`.
5. Questions, not advice. A card may ask the user about their year. It does not tell them what to do.
6. Plain, short sentences on the card and in the docs. No emoji.

Run `uv run pytest tests/test_cardinal_cards.py tests/test_cardinal_offline.py` and `uv run ruff check` before you open the pull request.

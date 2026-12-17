"""Unit 5: print one assembled training sample token by token, with its loss mask.

Uses the real pipeline code (pipeline/pack.py tokenize_sample) and the Track A tokenizer.
"""

from model.vlm import IMAGE_TOKEN_ID
from pipeline.pack import tokenize_sample
from track_a.scenes import make_scene
from track_a.tokenizer import SceneTokenizer

tok = SceneTokenizer()
scene = make_scene(7)
turns = scene.qa[:2]
pcfg = {"image_token_id": IMAGE_TOKEN_ID, "image_tokens": 64}
ids, mask = tokenize_sample(turns, tok, pcfg)

print(f"{len(ids)} tokens: 64 image placeholders, then {len(turns)} question/answer turns, then <eos>\n")
print(f"{'pos':>3}  {'token':<12} loss")
for i, (t, m) in enumerate(zip(ids, mask)):
    if t == IMAGE_TOKEN_ID:
        if i in (0, 63):
            print(f"{i:>3}  {'<image>':<12} {m}")
        elif i == 1:
            print(f"{'':>3}  {'... x62':<12}")
        continue
    word = tok.vocab[t].replace("\n", "\\n")
    print(f"{i:>3}  {word:<12} {m}{'   <- scored' if m else ''}")
print(f"\nscored tokens: {sum(mask)} of {len(ids)}")

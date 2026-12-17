"""Track A scenes: same seed gives the same scene, and every answer matches the scene."""

import re

import numpy as np

from track_a.scenes import COLORS, SHAPES, cell_center, make_scene

SEEDS = range(300)


def check_all_seeds(check) -> None:
    """Run `check(scene)` on every seed; fail once, listing the first few bad seeds.

    One test per property instead of one per (property, seed): the same
    coverage as parametrizing, with a short report.
    """
    failures = []
    for seed in SEEDS:
        try:
            check(make_scene(seed))
        except AssertionError as e:
            failures.append(f"seed {seed}: {e}")
    assert not failures, f"{len(failures)} of {len(SEEDS)} seeds failed:\n" + "\n".join(
        failures[:5]
    )


def test_same_seed_same_scene():
    a, b = make_scene(42), make_scene(42)
    assert np.array_equal(np.asarray(a.image), np.asarray(b.image))
    assert a.caption == b.caption
    assert a.qa == b.qa


def test_different_seeds_differ():
    captions = {make_scene(s).caption for s in range(50)}
    assert len(captions) > 40


def scene_shape(scene):
    assert scene.image.size == (64, 64) and scene.image.mode == "RGB"
    assert 1 <= len(scene.objects) <= 5
    assert 3 <= len(scene.qa) <= 5
    cells = [(o.row, o.col) for o in scene.objects]
    if scene.glyph:
        cells.append(scene.glyph_cell)
    assert len(cells) == len(set(cells)), "objects and glyph share a cell"


def test_scene_shape():
    check_all_seeds(scene_shape)


def pixels_match_objects(scene):
    # The center pixel of every object has that object's color.
    pixels = np.asarray(scene.image)
    for o in scene.objects:
        x, y = cell_center(o.row, o.col)
        # Triangles are thin at the top, so probe slightly below center.
        assert tuple(pixels[int(y) + 2, int(x)]) == COLORS[o.color], o


def test_pixels_match_objects():
    check_all_seeds(pixels_match_objects)


def expected_answer(scene, question: str) -> str:
    """Recompute an answer from the scene objects, independently of make_qa."""
    objs = {o.name: o for o in scene.objects}
    if question == "How many shapes are there?":
        return str(len(scene.objects))
    if question == "Is there a letter in the image?":
        return "yes" if scene.glyph else "no"
    if question == "What letter is shown?":
        return scene.glyph
    if m := re.fullmatch(r"How many (\w+)s are there\?", question):
        return str(sum(o.shape == m[1] for o in scene.objects))
    if m := re.fullmatch(r"What color is the (\w+)\?", question):
        (match,) = [o for o in scene.objects if o.shape == m[1]]
        return match.color
    if m := re.fullmatch(r"What shape is the (\w+) object\?", question):
        (match,) = [o for o in scene.objects if o.color == m[1]]
        return match.shape
    if m := re.fullmatch(r"Is the (\w+ \w+) left of the (\w+ \w+)\?", question):
        return "yes" if objs[m[1]].col < objs[m[2]].col else "no"
    if m := re.fullmatch(r"Is the (\w+ \w+) above the (\w+ \w+)\?", question):
        return "yes" if objs[m[1]].row < objs[m[2]].row else "no"
    raise AssertionError(f"unknown question: {question}")


def answers_match_scene(scene):
    for question, answer in scene.qa:
        assert answer == expected_answer(scene, question), question


def test_answers_match_scene():
    check_all_seeds(answers_match_scene)


def caption_mentions_every_object(scene):
    for o in scene.objects:
        assert o.name in scene.caption, o.name
    if scene.glyph:
        assert f"letter {scene.glyph}" in scene.caption, scene.glyph


def test_caption_mentions_every_object():
    check_all_seeds(caption_mentions_every_object)


def test_vocabulary_is_covered():
    scenes = [make_scene(s) for s in SEEDS]
    assert {o.shape for s in scenes for o in s.objects} == set(SHAPES)
    assert {o.color for s in scenes for o in s.objects} == set(COLORS)
    questions = {q.split()[0] + " " + q.split()[1] for s in scenes for q, _ in s.qa}
    assert {"How many", "What color", "What shape", "Is the", "What letter"} <= questions

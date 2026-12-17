"""The seven film styles: how long shots last, how the camera moves, what text shows.

documentary  slower cuts, a slow push-in or pan, lower-thirds with date, place and caption
montage      fast cuts, more movement, no text over the pictures
retro        medium cuts, faded warm color, a camcorder-style date stamp and the caption
deadpan      long held shots with a still camera; on about every other shot, the weekday
             and time and the literal caption, centered; white text on black cards; a
             statistics card after some chapter cards, with the music silent; the end
             card asks one question
nature       slow drifts and long holds in a warm look; on about every other shot, the
             time of day and the caption as one narrated line; chapters named by season
sports       fast cuts and more movement; a day counter on some shots; chapters are
             rounds; statistics cards read as records
travel       medium cuts that mostly pan; a trip-diary line ("Day 3. Lisbon.") when the
             day or city changes; chapters named by the act's most common city

The plain-text styles (deadpan, nature, sports, travel) get their lines over shots and
their chapter card lines from voices.py, and their statistics wording from facts.py.
"""

from dataclasses import dataclass

ALL_MOVES = ("in", "out", "left", "right")


@dataclass(frozen=True)
class Style:
    name: str
    shot_seconds: float  # wanted shot length; the beat grid rounds it to whole beats
    zoom: float  # Ken Burns: the frame shows 1/zoom of the picture at its tightest
    lower_thirds: bool
    date_stamp: bool
    card_background: tuple  # title, chapter and end cards
    card_ink: tuple
    still: bool = False  # no camera move at all
    moves: tuple = ALL_MOVES  # moves to draw from; a move listed twice comes up twice as often
    plain_text: bool = False  # centered lines from voices.py over shots; one-line cards
    text_every: int = 2  # plain text: lines on one shot in this many
    skip_repeats: bool = False  # plain text: show a line only when it differs from the last
    stat_cards: bool = False  # a fact about the year after some chapter cards
    silent_stats: bool = False  # the music drops out during statistics cards
    end_line: str = ""  # when set, the end card shows this instead of the questions


STYLES = {
    "documentary": Style("documentary", shot_seconds=3.6, zoom=1.12, lower_thirds=True,
                         date_stamp=False, card_background=(12, 12, 14),
                         card_ink=(236, 233, 226)),
    "montage": Style("montage", shot_seconds=1.4, zoom=1.2, lower_thirds=False,
                     date_stamp=False, card_background=(0, 0, 0), card_ink=(255, 255, 255)),
    "retro": Style("retro", shot_seconds=2.8, zoom=1.1, lower_thirds=False, date_stamp=True,
                   card_background=(30, 24, 18), card_ink=(240, 220, 180)),
    "deadpan": Style("deadpan", shot_seconds=4.5, zoom=1.0, lower_thirds=False,
                     date_stamp=False, card_background=(0, 0, 0), card_ink=(255, 255, 255),
                     still=True, plain_text=True, stat_cards=True, silent_stats=True,
                     end_line="Was it a good year?"),
    "nature": Style("nature", shot_seconds=4.2, zoom=1.06, lower_thirds=False,
                    date_stamp=False, card_background=(22, 18, 12), card_ink=(242, 230, 206),
                    plain_text=True, stat_cards=True, end_line="And so the year turns."),
    "sports": Style("sports", shot_seconds=1.6, zoom=1.18, lower_thirds=False,
                    date_stamp=False, card_background=(10, 14, 24), card_ink=(255, 255, 255),
                    plain_text=True, text_every=3, stat_cards=True,
                    end_line="See you next season."),
    # Two pans for every zoom: the camera mostly travels sideways.
    "travel": Style("travel", shot_seconds=3.0, zoom=1.12, lower_thirds=False,
                    date_stamp=False, card_background=(236, 230, 216), card_ink=(42, 38, 32),
                    moves=("left", "right", "left", "right", "in", "out"), plain_text=True,
                    text_every=1, skip_repeats=True, stat_cards=True, end_line="Home again."),
}

# The trailer cuts faster than the documentary it comes from.
TRAILER_SPEEDUP = 0.55

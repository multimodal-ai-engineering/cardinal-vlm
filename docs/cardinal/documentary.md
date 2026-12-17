# The documentary and the trailer

`cardinal documentary` makes a film of about two and a half minutes titled "<year>: A Documentary" from your indexed photos and videos. `cardinal trailer` makes a 60-second cut of it. Everything runs on your computer, with no network access, and writes into your Cardinal folder (`~/.cardinal/out/film/`).

```
uv run cardinal documentary
uv run cardinal documentary --music ~/Music/track.mp3 --letterbox --places
uv run cardinal documentary --style montage --take 3
uv run cardinal documentary --style deadpan
uv run cardinal documentary --style travel --places
uv run cardinal documentary --query "race day" --explain
uv run cardinal trailer --music ~/Music/track.mp3
uv run cardinal serve
```

## Options

| Option | What it does |
| --- | --- |
| `--year Y` | Year to film. Default: the latest indexed year. |
| `--style documentary\|montage\|retro\|deadpan\|nature\|sports\|travel` | Cut length, camera movement, color look and on-screen text. See Styles. |
| `--take N` | Take 1 is the best-scoring pick in time order. Take 2 and later pick other shots and orders. The same number always gives the same film. |
| `--music PATH` | Cuts follow the beat of this track, and it plays under the film, faded out at the end. Without it, cuts follow a fixed 100 BPM and the film is silent. |
| `--letterbox` | Black bars for a 2.39:1 picture. |
| `--places` | Show the city in lower-thirds, and in the travel style's lines, chapter cards and city count. Off by default. City level only, from the bundled GeoNames file. Coordinates are never shown. |
| `--query TEXT` | A film about one theme, such as "race day". |
| `--explain` | Write every candidate shot, its score components and whether it was picked to `<film>.explain.json` and `<film>.explain.tsv` next to the film. |

Files: `<year>-documentary.mp4`, `<year>-trailer.mp4`, with `-<query>` and `-take<N>` added when those options are set.

## How a film is made

1. **Candidates.** Included items only (excluded screenshots and documents stay out), duplicates left out, and one shot per moment (its best-quality shot, see `cardinal/moments.py`). A video still is left out when its video is in the index. Videos shorter than 1 second are left out.
2. **Acts.** Three acts, cut at season boundaries: March 1, June 1, September 1 or December 1. Of the possible cuts, the one with the most even acts wins, as long as every act holds at least 15% of the candidates. A year that does not split that way is cut into three equal runs. Fewer than 9 candidates make one act.
3. **Scores.** Each candidate's base score is a weighted sum (config `[film.score]`): quality (sharpness and exposure from indexing), resolution (long side over 1920 px, capped at 1), video (1 for a video clip) and, for `--query`, similarity to the query.
4. **Picks.** Per act, shots are picked one at a time. Each pick lowers the score of the remaining shots in the same theme by `theme_diversity` and from the same day by `same_day`. Raise `theme_diversity` for more themes and fewer repeats. Takes after the first add seeded noise (`take_noise`) to the base scores.
5. **Order.** Take 1 runs in time order. Later takes choose, per act, time order or grouped by theme.
6. **Captions and chapter titles.** Only picked shots get a caption. If the Track B checkpoint is in `~/.cardinal/models/track-b/`, it writes the captions and the chapter titles. Otherwise Cardinal builds literal captions from SigLIP zero-shot labels (`cardinal/labels.txt`), such as "Running races in the morning.", and titles from each act's two most common labels. Both describe what happens, never who is in it: there is no face recognition, and words for kinds of people in Track B output become "person" or "people". Titles edited in `cardinal serve` replace the generated ones.
7. **Timeline.** Title card, then per act a chapter card and its shots, then an end card with the three reflection questions from `cardinal/cards/reflection.py`. Each segment starts on a beat and lasts whole beats, so every cut lands on a beat. Beats come from librosa's beat tracker on the music, or from the fixed tempo. If the library is too small to fill the film, shots last up to twice as long; past that, the film is shorter.
8. **Frames.** Photos get a Ken Burns move: push in, pull out, or a pan left or right, chosen per shot from the take number. Portrait photos sit on a blurred copy of themselves. Video clips play for up to 3 seconds from their middle, without their sound. The color look is a 3D LUT that `cardinal/looks.py` computes; photos and clips use the same one. The trailer uses the documentary's best-scoring shots in time order, cut faster, and ends on the title card.
9. **Encode.** ffmpeg, H.264, 1920x1080 at 24 fps. Metadata is not copied from any input: no EXIF, GPS, creation time, encoder tags or chapters (`-map_metadata -1`, bitexact flags). A test checks the tags of a rendered film.

## Styles

| Style | Shot length | Movement | Text over shots | Look |
| --- | --- | --- | --- | --- |
| documentary | about 3.6 s | slow, up to 1.12x | lower-third: date, city if `--places`, caption | gentle contrast, slightly muted, cool shadows and warm highlights |
| montage | about 1.4 s | up to 1.2x | none | more contrast and saturation |
| retro | about 2.8 s | up to 1.1x | camcorder-style date stamp | faded blacks, warm, low saturation |
| deadpan | about 4.5 s | none, the camera holds still | on every other shot: the weekday and time ("Tuesday. 2:14 PM.") and the literal caption, centered | flat, slightly less color |
| nature | about 4.2 s | slow drift, up to 1.06x | on every other shot: the time of day and the caption as one line ("In the evening, a dog on a beach."), centered | warm, soft contrast, golden highlights |
| sports | about 1.6 s | up to 1.18x | on one shot in three: the day of the year ("Day 34."), centered | hard contrast, strong color |
| travel | about 3.0 s | mostly pans, up to 1.12x | when the day or city changes: "Day 3. Lisbon." (city only with `--places`), centered | bright, mild contrast, light warm cast |

Shot lengths are rounded to whole beats. The trailer cuts at 0.55 times these lengths and shows no lower-thirds.

Deadpan also changes the cards. They are white text on black, one line each: a chapter card reads "Part 3. Dinners.". After up to three chapter cards, one per act, a statistics card states a fact counted from the index, such as "In 2026, you took 212 photos of the sky." Facts are: photos of the act's most common theme, videos, the busiest month, the busiest hour, and, only with `--places`, the city with the most photos. A fact that cannot be counted, or a tie for "the most", gives no card. No fact counts or names people. The music is silent during statistics cards. The end card asks "Was it a good year?" instead of the reflection questions. Its trailer keeps the still camera and the text, with no statistics cards.

Nature, sports and travel use the same one-line cards and statistics cards as deadpan, in their own colors and wording, and the music keeps playing over the statistics cards. Their trailers keep the text over shots, with no statistics cards. No line states a day or a time of day when the capture time came from the file date. The lines are built in `cardinal/voices.py`, the facts in `cardinal/facts.py`.

**Nature.** Ordinary days filmed like a wildlife film. Each line puts the time of day in front of the literal caption; it adds nothing else. Chapter cards name the season of the act's middle photo, with "Early" or "Late" for the first and last month of a season: "Late summer." Seasons are northern-hemisphere (December to February is winter). Statistics read "This year, 212 photos of the sky were recorded." The end card reads "And so the year turns."

**Sports.** The year as a season. The day counter is the photo's day of the year. Chapter cards read "Round 2. Dinners." Statistics cards lead with two records: the longest run of consecutive days with at least one photo ("Longest streak: 9 days in a row.") and the most photos taken on one day ("Personal best: 64 photos in one day."). A tie for a record gives no card. Other facts read "Season total: 212 photos of the sky." The end card reads "See you next season."

**Travel.** A trip diary. Day N counts days from the first photo of the act, so Day 1 is that photo's day. With `--places`, the line adds the city name, chapter cards name the act's most common city ("Part 2. Lisbon.", or the act title on a tie), and the first statistics card counts cities ("You took photos in 7 cities."). Without `--places`, the lines show only the day, the chapter cards use the act title, and no card counts cities. The end card reads "Home again."

## Settings

`cardinal/config.toml`, section `[film]`: size, frame rate, film lengths, fixed tempo, video clip lengths, the score weights (`[film.score]`, including `theme_diversity`) and the query search (`[film.query]`).

## `--query`

SigLIP's text encoder embeds "a photo of <query>." Lance returns the nearest image embeddings by cosine distance among included, non-duplicate items (top 150), and items more than 0.04 below the best match are dropped. A year table with 4,096 rows or more gets an IVF vector index on its embedding column the first time it is searched; smaller tables are searched exactly with the same call. The query's similarity is a score component, with weight 3.0. The title is "<year>: <query>".

## `cardinal serve`

A page at http://127.0.0.1:8765/ that shows the cards and the last documentary. Tick the cards to export (copied to `~/.cardinal/out/export/`), edit chapter titles, and re-render the cards and the film with the same options as the last `cardinal documentary` run. The server listens on 127.0.0.1 only and serves only files from the Cardinal folder. The page loads nothing from the internet. The process runs under the same network guard as every other command, extended to allow one loopback listener: it cannot connect anywhere or look up a host name. Requests must name 127.0.0.1 or localhost in the Host header, and changes must come as JSON from the page itself, so other web pages cannot drive the server.

## Privacy

- No network access at runtime. Tests fail if `documentary`, `trailer` or `serve` open an outbound socket.
- Films and the explain files stay in `~/.cardinal/out/film/`. `cardinal forget` deletes them with everything else.
- The run log (`~/.cardinal/runs/film.jsonl`) and the printed summary hold options, counts and timings. No file names, captions or places.
- The explain files and `last.json` hold paths and chapter titles. They are local files for you; do not share them.

## Render time

Measured on the target machine, an Apple M3 with 8 GB of RAM, after `cardinal index`. Timings only; nothing about the photos.

Measured 2026-11-30 on an index of 538 items (530 photos, 8 video still frames, no video files), 185 film candidates after exclusions, duplicates and moments. 1920x1080 at 24 fps, documentary style, take 1, SigLIP zero-shot captions (no Track B checkpoint in the model folder). The music was a synthetic 112 BPM click track. Wall-clock time from the shell, including Python start-up, the index refresh and loading SigLIP.

| Command | Film | Shots | Wall clock | Of which render and encode | Peak memory |
| --- | --- | --- | --- | --- | --- |
| `cardinal documentary` | 148.2 s, 3,557 frames | 35 | 136 s | 126 s | 0.51 GB |
| `cardinal documentary --music clicks.wav --letterbox --places` | 150.0 s, 3,601 frames | 34 | 142 s | 129 s | 0.79 GB |
| `cardinal trailer --music clicks.wav` | 59.5 s, 1,428 frames | 26 | 71 s | 58 s | 0.75 GB |

The target is under 10 minutes for the documentary. Rendering runs at about 28 frames per second, and frame drawing and H.264 encoding overlap. Captioning with the Track B model adds one model call per picked shot (about 35) and one per act; it was not measured here because no checkpoint was installed. Video clips were not part of this library, so their decode cost is not in these numbers.

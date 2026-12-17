"""Synthetic scanned document pages with known text, for stage 3b. Read top to bottom.

The stage-3 model reads the words on a scanned page but invents digits
(312 -> 4000, 2041 -> 2014010001, 08:15 -> 09:00). Its document data had
few exact numbers to copy. Here every page is drawn from values we chose,
so every number, date, time and ID on it is known exactly, and each turn
asks for one of them.

    seed -> template of one family -> Doc: blocks of text + fields
         -> layout: a font, a size, every line at its place, the lines in reading order
         -> draw at 2x, scan effects, shrink to the stored size (long side 672 px)
         -> turns: transcription, field questions, multiple choice

Families (one template function each): invoice, receipt, form, memo, letter,
timetable, price_list, report for training; shipping_label and
bank_statement only in the held-out eval set (configs/pipeline_stage3b_synth.yaml).

Legibility. Stage 3 kept a turn if its glyphs were at least 6 px tall on the
672 px grid (configs/pipeline_stage3_docs.yaml). Here the capital height of
the body text is drawn between `min_cap_px` (8) and `max_cap_px` px on the
stored page, measured from the font itself (the height of "H"), so every
line is above the stage-3 bar.

Turns, in the stage-table row format ([question, answer, group], pack.py
makes one conversation per group):
- group `transcribe`: "Transcribe the text on this page." -> the lines in
  reading order, one per line, the cells of a row joined by a space. When
  that sample would not fit `seq_len` next to the page's image tokens, the
  prompt asks for the first N lines instead.
- group `fields`: 3-5 questions whose answers are printed values, numbers,
  dates, times and IDs first, plus up to 2 multiple-choice questions (5
  turns in all) in the CV-Bench and MMBench formats of pipeline/mcq3.py,
  with near-miss options (312.00 vs 321.00 vs 3122.00).

Determinism. Everything random comes from `random.Random(f"synth_pages/{seed}")`
and a NumPy generator seeded from it, so a seed gives the same page bytes on
any machine with the same Pillow, NumPy and fonts (pinned in uv.lock and the
config's sha256 list).
"""

import datetime
import functools
import hashlib
import io
import json
import random
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from model import tiling
from pipeline import mcq3, pack
from pipeline import synth_values as v

SCALE = 2  # pages are drawn at twice the stored size, then shrunk, as a scanner downsamples
NUMERIC_KINDS = ("amount", "number", "date", "time", "id", "phone")

# Stored page sizes in px, long side 672 (the v0.2 tiling max_side). A receipt's
# width is drawn per page and its length follows its content. v0.3 stores pages
# with a longer side (`legibility.page_side`, 1536): every size here is scaled
# by page_side / 672 (`paper_size`), and the text size stays in stored px.
PAPERS = {
    "letter": (519, 672),
    "a4": (475, 672),
    "half_letter": (435, 672),
    "letter_landscape": (672, 519),
    "a4_landscape": (672, 475),
    "label": (448, 672),
    "label_landscape": (672, 448),
    "receipt": (None, None),
}
RECEIPT_WIDTHS = (224, 300)  # 224 keeps the aspect ratio <= 3, validate's limit
BASE_SIDE = 672  # the long side PAPERS and RECEIPT_WIDTHS are written for


def paper_size(paper: str, lcfg: dict, rng: random.Random) -> tuple[int, int | None]:
    """(width, height) in stored px for this page's long side; height None for a
    receipt, whose length follows its content."""
    k = lcfg.get("page_side", BASE_SIDE) / BASE_SIDE
    if paper == "receipt":
        return round(rng.randint(*RECEIPT_WIDTHS) * k), None
    width, height = PAPERS[paper]
    return round(width * k), round(height * k)


# ---------------------------------------------------------------------------
# 1. Fonts
# ---------------------------------------------------------------------------


BUNDLED_FONTS = Path(__file__).resolve().parent.parent / "cardinal" / "data" / "fonts"


def fetch_fonts(specs: list[dict], font_dir: str, bundled_dir: Path = BUNDLED_FONTS) -> list[dict]:
    """Put every font file in `font_dir` (data-build time only) and check its sha256.
    `bundled: true` fonts are copied from the repo; the rest are downloaded."""
    out = []
    for spec in specs:
        for name, url, digest in font_files(spec):
            path = Path(font_dir) / name
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                if spec.get("bundled"):
                    path.write_bytes((Path(bundled_dir) / name).read_bytes())
                else:
                    with urllib.request.urlopen(url, timeout=60) as resp:
                        path.write_bytes(resp.read())
            got = hashlib.sha256(path.read_bytes()).hexdigest()
            if got != digest:
                path.unlink()
                raise ValueError(f"{name}: sha256 {got} != pinned {digest}")
            out.append({"file": name, "sha256": got})
    return out


def font_files(spec: dict) -> list[tuple[str, str, str]]:
    """(file, url, sha256) of a font spec: the regular file and, if any, the bold one."""
    files = [(spec["file"], spec.get("url"), spec.get("sha256"))]
    if spec.get("bold_file"):
        files.append((spec["bold_file"], spec.get("bold_url"), spec.get("bold_sha256")))
    return files


@dataclass(frozen=True)
class FontChoice:
    path: str
    bold_path: str | None  # None: bold comes from the weight axis or a 1 px stroke
    style: str  # sans, serif or mono
    cap_ratio: float  # capital height / font size, measured once
    variable: bool  # has a weight axis, so bold is a real weight


def font_choices(specs: list[dict], font_dir: str) -> list[FontChoice]:
    out = []
    for spec in specs:
        path = str(Path(font_dir) / spec["file"])
        bold = str(Path(font_dir) / spec["bold_file"]) if spec.get("bold_file") else None
        font = get_font(path, 100, False, None)
        _, top, _, bottom = font.getbbox("H")
        out.append(FontChoice(path, bold, spec["style"], (bottom - top) / 100, is_variable(font)))
    return out


def is_variable(font: ImageFont.FreeTypeFont) -> bool:
    try:
        font.get_variation_axes()
    except OSError:  # a static font has no axes
        return False
    return True


@functools.lru_cache(maxsize=1024)
def get_font(path: str, size: int, bold: bool, bold_path: str | None) -> ImageFont.FreeTypeFont:
    """A font at a size. Variable fonts are set to weight 400, or 700 for bold."""
    font = ImageFont.truetype(bold_path if bold and bold_path else path, size)
    if not is_variable(font):
        return font
    axes = font.get_variation_axes()
    weight = 700 if bold else 400
    font.set_variation_by_axes(
        [weight if a["name"] in (b"Weight", "Weight") else a["default"] for a in axes]
    )
    return font


def fake_bold(choice: FontChoice, bold: bool) -> bool:
    """A static font without a bold file is made bold with a stroke."""
    return bold and choice.bold_path is None and not choice.variable


# ---------------------------------------------------------------------------
# 2. Documents: blocks of text and the fields asked about
# ---------------------------------------------------------------------------


@dataclass
class Title:
    text: str
    align: str = "left"


@dataclass
class Lines:
    texts: list[str]
    align: str = "left"
    bold: bool = False


@dataclass
class Paragraph:
    text: str


@dataclass
class Pairs:
    """Label-value rows. `spread`: the value sits at the right margin (totals,
    receipt lines); otherwise every value starts at one tab stop (forms)."""

    pairs: list[tuple[str, str]]
    spread: bool = False


@dataclass
class Table:
    header: list[str]
    rows: list[list[str]]
    numeric: list[bool]  # right-aligned columns


@dataclass
class Rule:
    pass


@dataclass
class Gap:
    lines: float = 1.0


@dataclass
class Field:
    question: str
    answer: str  # exactly as printed
    kind: str  # amount, number, date, time, id, phone, name, text


@dataclass
class Doc:
    family: str
    paper: str
    blocks: list
    fields: list[Field]
    font_style: str | None = None  # "mono" for receipts and labels; None: any


def ask(rng: random.Random, *phrasings: str) -> str:
    return rng.choice(phrasings)


def unique_values(column: list[str]) -> set[str]:
    """Values that occur once: a "which row has X" question needs one answer."""
    return {x for x in column if column.count(x) == 1}


def page_style(rng: random.Random) -> dict:
    return {
        "money": v.money_style(rng),
        "date": rng.choice(v.DATE_STYLES),
        "time": rng.choice(v.TIME_STYLES),
    }


# ---------------------------------------------------------------------------
# 3. Templates, one per family. Each returns a Doc whose fields' answers are
#    printed on it. `max_items` lowers the number of rows when a page overflows.
# ---------------------------------------------------------------------------


def invoice(rng: random.Random, max_items: int) -> Doc:
    s = page_style(rng)
    seller, buyer, contact = v.company(rng), v.company(rng), v.person(rng)
    number, phone = v.invoice_number(rng), v.phone(rng)
    issued = v.date_between(rng)
    days = rng.choice([14, 15, 30, 45, 60])
    due = issued + datetime.timedelta(days=days)
    names = rng.sample(v.GOODS + v.SERVICES, rng.randint(2, max(2, min(8, max_items))))
    rows, subtotal = [], 0
    for name in names:
        qty, unit = rng.randint(1, 40), v.cents_between(rng, 1, 400)
        rows.append([name, str(qty), v.money(unit, s["money"]), v.money(qty * unit, s["money"])])
        subtotal += qty * unit
    rate = rng.choice([0, 5, 6.5, 7, 8, 8.25, 10, 20])
    tax = round(subtotal * rate / 100)
    total = subtotal + tax
    rate_text = f"{rate:g}%"
    money, date = (lambda c: v.money(c, s["money"])), (lambda d: v.date_text(d, s["date"]))

    blocks = [
        Title(seller),
        Lines([v.street(rng), v.city_line(rng), f"Phone: {phone}"]),
        Gap(),
        Title(rng.choice(["INVOICE", "Invoice", "TAX INVOICE"]), rng.choice(["left", "right"])),
        Pairs([("Invoice No:", number), ("Date:", date(issued)), ("Due date:", date(due))]),
        Gap(),
        Lines(["Bill to:"], bold=True),
        Lines([buyer, f"Attn: {contact}", v.street(rng), v.city_line(rng)]),
        Gap(),
        Table(["Description", "Qty", "Unit price", "Amount"], rows, [False, True, True, True]),
        Rule(),
        Pairs(
            [
                ("Subtotal:", money(subtotal)),
                (f"Tax ({rate_text}):", money(tax)),
                ("Total due:", money(total)),
            ],
            spread=True,
        ),
        Gap(),
        Paragraph(
            f"Payment is due within {days} days. Please write the invoice number "
            f"{number} on your payment."
        ),
    ]
    fields = [
        Field(
            ask(rng, "What is the invoice number?", "Which invoice number is shown?"), number, "id"
        ),
        Field(
            ask(rng, "What is the invoice date?", "On what date was the invoice issued?"),
            date(issued),
            "date",
        ),
        Field(ask(rng, "When is the payment due?", "What is the due date?"), date(due), "date"),
        Field(
            ask(rng, "What is the total due?", "What is the total amount due?"),
            money(total),
            "amount",
        ),
        Field("What is the subtotal?", money(subtotal), "amount"),
        Field(ask(rng, "How much is the tax?", "What is the tax amount?"), money(tax), "amount"),
        Field("What is the tax rate?", rate_text, "number"),
        Field("Which company is the invoice billed to?", buyer, "text"),
        Field("What is the phone number on the invoice?", phone, "phone"),
        Field("How many line items are on the invoice?", str(len(rows)), "number"),
        Field("Within how many days is payment due?", str(days), "number"),
    ]
    for name, qty, unit, amount in rng.sample(rows, min(2, len(rows))):
        fields.append(
            Field(
                ask(
                    rng,
                    f"What is the quantity of {name}?",
                    f"How many units of {name} were ordered?",
                ),
                qty,
                "number",
            )
        )
        fields.append(Field(f"What is the unit price of {name}?", unit, "amount"))
        fields.append(Field(f"What is the amount for {name}?", amount, "amount"))
    amounts = [r[3] for r in rows]
    for name, _, _, amount in rows:
        if amount in unique_values(amounts):
            fields.append(Field(f"Which item has an amount of {amount}?", name, "text"))
            break
    paper = rng.choice(["letter", "a4"])
    return Doc("invoice", paper, blocks, fields)


def receipt(rng: random.Random, max_items: int) -> Doc:
    s = page_style(rng)
    s["money"] = rng.choice(
        [
            {"symbol": None, "code": None, "thousands": False},
            {"symbol": "$", "code": None, "thousands": False},
        ]
    )
    money = lambda c: v.money(c, s["money"])
    store, phone = v.store_name(rng), v.phone(rng)
    day, at = v.date_between(rng), rng.randint(7 * 60, 22 * 60)
    number, cashier, card = (
        v.digits(rng, rng.choice([4, 6])),
        rng.choice(v.FIRST_NAMES),
        v.card_last_four(rng),
    )
    items = rng.sample(v.GROCERIES, rng.randint(3, max(3, min(12, max_items))))
    prices = [v.cents_between(rng, 1, 15) for _ in items]
    subtotal = sum(prices)
    tax = round(subtotal * rng.choice([0, 4, 6, 7.25, 8]) / 100)
    total = subtotal + tax
    paid_cash = rng.random() < 0.3
    tendered = (total // 500 + 1) * 500 if paid_cash else total
    lines = [
        (name.upper() if rng.random() < 0.5 else name, money(p)) for name, p in zip(items, prices)
    ]
    payment = (
        [("CASH", money(tendered)), ("CHANGE", money(tendered - total))]
        if paid_cash
        else [(f"VISA **** {card}", money(total))]
    )

    blocks = [
        Title(store, "center"),
        Lines([v.street(rng), v.city_line(rng), phone], align="center"),
        Gap(0.5),
        Pairs([(v.date_text(day, s["date"]), v.time_text(at, s["time"]))], spread=True),
        Lines([f"Receipt #{number}", f"Cashier: {cashier}"]),
        Rule(),
        Pairs(lines, spread=True),
        Rule(),
        Pairs(
            [("SUBTOTAL", money(subtotal)), ("TAX", money(tax)), ("TOTAL", money(total))],
            spread=True,
        ),
        Pairs(payment, spread=True),
        Gap(0.5),
        Lines(
            [rng.choice(["THANK YOU", "THANK YOU FOR SHOPPING", "PLEASE COME AGAIN"])],
            align="center",
        ),
    ]
    fields = [
        Field(
            ask(rng, "What is the total?", "What is the total on the receipt?"),
            money(total),
            "amount",
        ),
        Field("What is the subtotal?", money(subtotal), "amount"),
        Field(ask(rng, "How much tax was charged?", "What is the tax?"), money(tax), "amount"),
        Field(
            ask(rng, "What is the date on the receipt?", "On what date was this purchase made?"),
            v.date_text(day, s["date"]),
            "date",
        ),
        Field(
            ask(rng, "What time is printed on the receipt?", "At what time was the purchase made?"),
            v.time_text(at, s["time"]),
            "time",
        ),
        Field("What is the receipt number?", number, "id"),
        Field("What is the name of the cashier?", cashier, "name"),
        Field("What is the name of the store?", store, "text"),
        Field("What is the store's phone number?", phone, "phone"),
        Field("How many items are listed?", str(len(items)), "number"),
    ]
    if paid_cash:
        fields.append(Field("How much change was given?", money(tendered - total), "amount"))
    else:
        fields.append(Field("What are the last four digits of the card?", card, "number"))
    for name, price in rng.sample(lines, min(2, len(lines))):
        fields.append(
            Field(
                ask(rng, f"How much is {name}?", f"What is the price of {name}?"), price, "amount"
            )
        )
    priced = [p for _, p in lines]
    for name, price in lines:
        if price in unique_values(priced):
            fields.append(Field(f"Which item costs {price}?", name, "text"))
            break
    return Doc("receipt", "receipt", blocks, fields, font_style="mono")


FORM_TITLES = [
    "MEMBERSHIP APPLICATION",
    "REGISTRATION FORM",
    "VISITOR REGISTRATION",
    "ENROLLMENT FORM",
    "EQUIPMENT LOAN FORM",
    "VOLUNTEER SIGN-UP FORM",
]


def form(rng: random.Random, max_items: int) -> Doc:
    s = page_style(rng)
    name, org = v.person(rng), v.company(rng)
    town, region, postal = v.town(rng), rng.choice(v.REGIONS), v.postal_code(rng)
    born = v.date_between(rng, 1950, 2006)
    start = v.date_between(rng)
    # (label, value, kind, question)
    entries = [
        ("Full name:", name, "name", "What is the full name on the form?"),
        ("Date of birth:", v.date_text(born, s["date"]), "date", "What is the date of birth?"),
        ("Phone:", v.phone(rng), "phone", "What phone number is given?"),
        ("Email:", v.email(rng, name), "text", "What email address is given?"),
        ("Street:", v.street(rng), "text", "What street address is given?"),
        ("City:", town, "text", "What city is listed?"),
        ("Region:", region, "text", "What region code is listed?"),
        ("Postal code:", postal, "number", "What is the postal code?"),
        ("Member ID:", v.member_id(rng), "id", "What is the member ID?"),
        ("Start date:", v.date_text(start, s["date"]), "date", "What is the start date?"),
        (
            "Fee paid:",
            v.money(v.cents_between(rng, 10, 900), s["money"]),
            "amount",
            "How much was the fee paid?",
        ),
        ("Number of guests:", str(rng.randint(0, 6)), "number", "How many guests are listed?"),
        (
            "Preferred contact:",
            rng.choice(["Email", "Phone", "Mail"]),
            "text",
            "What is the preferred contact method?",
        ),
    ]
    chosen = [entries[0]] + rng.sample(entries[1:], rng.randint(5, max(5, min(11, max_items))))
    signed = v.date_text(start - datetime.timedelta(days=rng.randint(1, 30)), s["date"])
    blocks = [
        Title(rng.choice(FORM_TITLES), rng.choice(["left", "center"])),
        Lines([org]),
        Rule(),
        Pairs([(label, value) for label, value, _, _ in chosen]),
        Gap(),
        Paragraph("I confirm that the information above is correct."),
        Pairs([("Date signed:", signed)]),
    ]
    fields = [Field(q, value, kind) for _, value, kind, q in chosen]
    fields.append(Field("On what date was the form signed?", signed, "date"))
    return Doc("form", rng.choice(["letter", "a4", "half_letter"]), blocks, fields)


MEMO_SUBJECTS = [
    "Office move",
    "Budget review",
    "New parking permits",
    "Inventory count",
    "Fire drill",
    "Network upgrade",
    "Training schedule",
    "Holiday hours",
]
TEAMS = [
    "All staff",
    "Finance team",
    "Warehouse team",
    "Sales team",
    "Front desk",
    "Project leads",
    "Maintenance crew",
]


def memo(rng: random.Random, max_items: int) -> Doc:
    s = page_style(rng)
    sender, contact = v.people(rng, 2)
    to, subject = rng.choice(TEAMS), rng.choice(MEMO_SUBJECTS)
    sent = v.date_between(rng)
    meeting = sent + datetime.timedelta(days=rng.randint(2, 20))
    deadline = meeting + datetime.timedelta(days=rng.randint(3, 30))
    at, room = (
        v.time_text(rng.randrange(8 * 60, 17 * 60, 15), s["time"]),
        str(rng.randint(100, 950)),
    )
    budget, ext = v.money(rng.randint(500, 90000) * 100, s["money"]), v.digits(rng, 4)
    date = lambda d: v.date_text(d, s["date"])
    body = [
        (
            f"This memo is about the {subject.lower()}. A meeting will be held on "
            f"{date(meeting)} at {at} in Room {room}."
        ),
        f"The approved budget is {budget}. Please send your forms by {date(deadline)}.",
        f"Questions can go to {contact} at extension {ext}.",
    ]
    blocks = [
        Title(rng.choice(["MEMO", "MEMORANDUM", "INTERNAL MEMO"])),
        Pairs([("To:", to), ("From:", sender), ("Date:", date(sent)), ("Subject:", subject)]),
        Rule(),
        *[Paragraph(p) for p in body],
    ]
    fields = [
        Field("Who is the memo from?", sender, "name"),
        Field("Who is the memo addressed to?", to, "text"),
        Field("What is the date of the memo?", date(sent), "date"),
        Field("What is the subject of the memo?", subject, "text"),
        Field("When is the meeting?", date(meeting), "date"),
        Field("At what time is the meeting?", at, "time"),
        Field("In which room is the meeting?", room, "number"),
        Field("What is the approved budget?", budget, "amount"),
        Field("By what date should the forms be sent?", date(deadline), "date"),
        Field(f"What is the extension of {contact}?", ext, "number"),
    ]
    return Doc("memo", rng.choice(["letter", "a4", "half_letter"]), blocks, fields)


def letter(rng: random.Random, max_items: int) -> Doc:
    s = page_style(rng)
    sender, recipient = v.people(rng, 2)
    org, phone, ref = v.company(rng), v.phone(rng), v.reference(rng)
    written = v.date_between(rng)
    deadline = written + datetime.timedelta(days=rng.randint(10, 45))
    amount = v.money(v.cents_between(rng, 20, 5000), s["money"])
    date = lambda d: v.date_text(d, s["date"])
    honorific = rng.choice(["Mr.", "Ms.", "Dr."])
    blocks = [
        Lines([org, v.street(rng), v.city_line(rng), phone], align=rng.choice(["left", "right"])),
        Gap(),
        Lines([date(written)]),
        Gap(),
        Lines([recipient, v.street(rng), v.city_line(rng)]),
        Gap(),
        Pairs([("Reference:", ref)]),
        Gap(0.5),
        Lines([f"Dear {honorific} {recipient.split()[-1]},"]),
        Paragraph(
            f"Thank you for your letter. We have reviewed your account and found a "
            f"balance of {amount}. Please pay this amount by {date(deadline)}."
        ),
        Paragraph(f"If you have questions, call us at {phone} and quote reference {ref}."),
        Gap(0.5),
        Lines(["Sincerely,"]),
        Gap(),
        Lines([sender, rng.choice(["Account Manager", "Customer Service", "Office Manager"])]),
    ]
    fields = [
        Field("What is the date of the letter?", date(written), "date"),
        Field(ask(rng, "What is the reference number?", "What reference is quoted?"), ref, "id"),
        Field("Who signed the letter?", sender, "name"),
        Field("Who is the letter addressed to?", recipient, "name"),
        Field("What balance is mentioned in the letter?", amount, "amount"),
        Field("By what date should the balance be paid?", date(deadline), "date"),
        Field("What phone number should be called with questions?", phone, "phone"),
        Field("Which company sent the letter?", org, "text"),
    ]
    return Doc("letter", rng.choice(["letter", "a4"]), blocks, fields)


STOP_KINDS = ["Station", "Square", "Park", "Market", "Hospital", "College", "Depot", "Pier"]


def timetable(rng: random.Random, max_items: int) -> Doc:
    s = page_style(rng)
    route, start_town = str(rng.randint(1, 99)), v.town(rng)
    kind = rng.choice(["Bus", "Train", "Ferry", "Shuttle"])
    valid = v.date_between(rng)
    n_stops = rng.randint(4, max(4, min(9, max_items)))
    stops = []
    while len(stops) < n_stops:
        stop = f"{rng.choice(v.TOWN_STARTS + v.STREET_NAMES)} {rng.choice(STOP_KINDS)}"
        if stop not in stops:
            stops.append(stop)
    n_trips = rng.randint(3, 5)
    first = rng.randrange(5 * 60, 9 * 60, 5)
    every = rng.choice([15, 20, 30, 45, 60])
    legs = [rng.randint(3, 12) for _ in stops[1:]]
    times = []  # times[trip][stop] in minutes
    for t in range(n_trips):
        at = first + t * every
        times.append([at] + [at + sum(legs[: i + 1]) for i in range(len(legs))])
    clock = lambda m: v.time_text(m, s["time"])
    rows = [[stop] + [clock(times[t][i]) for t in range(n_trips)] for i, stop in enumerate(stops)]
    header = ["Stop"] + [f"Trip {t + 1}" for t in range(n_trips)]
    phone = v.phone(rng)
    blocks = [
        Title(f"{kind.upper()} ROUTE {route}"),
        Lines([f"{start_town} line, weekdays", f"Valid from {v.date_text(valid, s['date'])}"]),
        Gap(0.5),
        Table(header, rows, [False] + [True] * n_trips),
        Gap(0.5),
        Lines([f"Information: {phone}"]),
    ]
    fields = [
        Field("What is the route number?", route, "number"),
        Field("From what date is the timetable valid?", v.date_text(valid, s["date"]), "date"),
        Field("How many stops are listed?", str(n_stops), "number"),
        Field("What is the information phone number?", phone, "phone"),
    ]
    for _ in range(3):
        t, i = rng.randrange(n_trips), rng.randrange(n_stops)
        fields.append(
            Field(
                ask(
                    rng,
                    f"What time does trip {t + 1} leave {stops[i]}?",
                    f"When is trip {t + 1} at {stops[i]}?",
                ),
                clock(times[t][i]),
                "time",
            )
        )
    t = rng.randrange(n_trips)
    i = rng.randrange(n_stops)
    fields.append(
        Field(f"At which stop is trip {t + 1} at {clock(times[t][i])}?", stops[i], "text")
    )
    paper = rng.choice(["letter_landscape", "a4_landscape", "letter", "a4"])
    return Doc("timetable", paper, blocks, fields)


UNITS = ["each", "box of 12", "pack of 6", "roll", "kg", "set", "case of 24"]


def price_list(rng: random.Random, max_items: int) -> Doc:
    s = page_style(rng)
    seller, phone = v.company(rng), v.phone(rng)
    effective = v.date_between(rng)
    names = rng.sample(v.GOODS, rng.randint(5, max(5, min(14, max_items))))
    rows = []
    for name in names:
        code = f"{v.letters(rng, 2)}-{v.digits(rng, 3)}"
        rows.append(
            [code, name, rng.choice(UNITS), v.money(v.cents_between(rng, 1, 300), s["money"])]
        )
    vat = rng.choice([5, 7, 10, 19, 20])
    free = v.money(rng.choice([50, 75, 100, 150, 250]) * 100, s["money"])
    email = v.email(rng, v.person(rng))
    blocks = [
        Title(seller),
        Lines([f"PRICE LIST - effective {v.date_text(effective, s['date'])}"], bold=True),
        Gap(0.5),
        Table(["Code", "Item", "Unit", "Price"], rows, [False, False, False, True]),
        Gap(0.5),
        Paragraph(f"Prices include {vat}% VAT. Orders over {free} ship free."),
        Lines([f"Orders: {phone}", email]),
    ]
    fields = [
        Field(
            "From what date is this price list effective?",
            v.date_text(effective, s["date"]),
            "date",
        ),
        Field("What VAT rate is included?", f"{vat}%", "number"),
        Field("Above what order value is shipping free?", free, "amount"),
        Field("What is the phone number for orders?", phone, "phone"),
    ]
    for code, name, unit, price in rng.sample(rows, min(3, len(rows))):
        fields.append(
            Field(
                ask(rng, f"What is the price of {name}?", f"How much does {name} cost?"),
                price,
                "amount",
            )
        )
        fields.append(Field(f"What is the item code of {name}?", code, "id"))
    code, name, _, _ = rng.choice(rows)
    fields.append(Field(f"Which item has the code {code}?", name, "text"))
    paper = rng.choice(["letter", "a4", "letter_landscape"])
    return Doc("price_list", paper, blocks, fields)


REPORT_TITLES = [
    "Quarterly Sales Report",
    "Monthly Operations Summary",
    "Warehouse Inventory Report",
    "Regional Revenue Summary",
]
REGIONS = ["North", "South", "East", "West", "Central", "Online", "Coastal", "Mountain"]


def report(rng: random.Random, max_items: int) -> Doc:
    s = page_style(rng)
    author, made = v.person(rng), v.date_between(rng)
    regions = rng.sample(REGIONS, rng.randint(3, max(3, min(6, max_items))))
    rows, total = [], 0
    for region in regions:
        units, revenue = rng.randint(40, 9999), rng.randint(1000, 990000) * 100
        change = rng.choice(["+", "-"]) + f"{rng.randint(1, 250) / 10:.1f}%"
        rows.append([region, str(units), v.money(revenue, s["money"]), change])
        total += revenue
    period = rng.choice(
        [f"Q{rng.randint(1, 4)} {made.year}", f"{v.MONTHS[made.month - 1]} {made.year}"]
    )
    best = max(rows, key=lambda r: int(r[1]))
    blocks = [
        Title(rng.choice(REPORT_TITLES)),
        Pairs(
            [("Prepared by:", author), ("Date:", v.date_text(made, s["date"])), ("Period:", period)]
        ),
        Gap(0.5),
        Paragraph(
            f"This report covers {len(rows)} regions. Total revenue for the period was "
            f"{v.money(total, s['money'])}."
        ),
        Gap(0.5),
        Table(["Region", "Units", "Revenue", "Change"], rows, [False, True, True, True]),
        Gap(0.5),
        Paragraph("Figures are unaudited and may change in the final report."),
    ]
    fields = [
        Field("Who prepared the report?", author, "name"),
        Field("What is the date of the report?", v.date_text(made, s["date"]), "date"),
        Field("What period does the report cover?", period, "text"),
        Field("What was the total revenue?", v.money(total, s["money"]), "amount"),
        Field("Which region sold the most units?", best[0], "text"),
    ]
    for region, units, revenue, change in rng.sample(rows, min(2, len(rows))):
        fields.append(Field(f"How many units were sold in the {region} region?", units, "number"))
        fields.append(Field(f"What was the revenue of the {region} region?", revenue, "amount"))
        fields.append(Field(f"What was the change for the {region} region?", change, "number"))
    return Doc("report", rng.choice(["letter", "a4"]), blocks, fields)


def shipping_label(rng: random.Random, max_items: int) -> Doc:
    """Held out of training: only in the eval set."""
    s = page_style(rng)
    sender, recipient = v.people(rng, 2)
    town, region, postal = v.town(rng), rng.choice(v.REGIONS), v.postal_code(rng)
    tracking, order = v.tracking_number(rng), v.order_number(rng)
    weight = f"{rng.randint(1, 300) / 10:.1f} {rng.choice(['kg', 'lb'])}"
    shipped = v.date_text(v.date_between(rng), s["date"])
    count = rng.randint(1, 4)
    package = f"{rng.randint(1, count)} of {count}"
    blocks = [
        Lines(["FROM:"], bold=True),
        Lines([sender, v.company(rng), v.street(rng), v.city_line(rng)]),
        Rule(),
        Lines(["SHIP TO:"], bold=True),
        Lines([recipient, v.street(rng), f"{town}, {region} {postal}"]),
        Rule(),
        Pairs(
            [
                ("Tracking No:", tracking),
                ("Order:", order),
                ("Weight:", weight),
                ("Ship date:", shipped),
                ("Service:", rng.choice(["Priority", "Ground", "Express"])),
                ("Package:", package),
            ]
        ),
    ]
    fields = [
        Field("What is the tracking number?", tracking, "id"),
        Field("What is the order number?", order, "id"),
        Field("How much does the package weigh?", weight, "number"),
        Field("What is the ship date?", shipped, "date"),
        Field("Who is the package addressed to?", recipient, "name"),
        Field("Who sent the package?", sender, "name"),
        Field("What is the recipient's postal code?", postal, "number"),
    ]
    return Doc("shipping_label", rng.choice(["label", "label_landscape"]), blocks, fields, "mono")


def bank_statement(rng: random.Random, max_items: int) -> Doc:
    """Held out of training: only in the eval set."""
    s = page_style(rng)
    money = lambda c: v.money(c, s["money"])
    date = lambda d: v.date_text(d, s["date"])
    bank = f"{rng.choice(v.COMPANY_FIRST)} {rng.choice(['Savings Bank', 'Credit Union', 'Bank'])}"
    holder, account, phone = v.person(rng), v.digits(rng, 4), v.phone(rng)
    start = v.date_between(rng)
    end = start + datetime.timedelta(days=rng.choice([27, 29, 30]))
    opening = rng.randint(100, 20000) * 100 + rng.randint(0, 99)
    kinds = [f"Card purchase {v.store_name(rng).title()}" for _ in range(4)] + [
        f"Salary {v.company(rng)}",
        "ATM withdrawal",
        "Transfer to savings",
        "Utility payment",
        "Interest",
        f"Check {v.digits(rng, 4)}",
    ]
    descriptions = list(dict.fromkeys(rng.sample(kinds, rng.randint(5, max(5, min(9, max_items))))))
    days = sorted(rng.sample(range(1, (end - start).days), len(descriptions)))
    rows, balance, debits, credits = [], opening, 0, 0
    for day, text in zip(days, descriptions):
        credit = text.startswith(("Salary", "Interest"))
        amount = v.cents_between(rng, 1, 3000 if credit else 400)
        balance += amount if credit else -amount
        credits, debits = credits + (amount if credit else 0), debits + (0 if credit else amount)
        when = date(start + datetime.timedelta(days=day))
        rows.append(
            [
                when,
                text,
                "" if credit else money(amount),
                money(amount) if credit else "",
                money(balance),
            ]
        )
    blocks = [
        Title(bank),
        Pairs(
            [
                ("Account holder:", holder),
                ("Account number:", f"**** {account}"),
                ("Statement period:", f"{date(start)} to {date(end)}"),
            ]
        ),
        Gap(0.5),
        Table(
            ["Date", "Description", "Debit", "Credit", "Balance"],
            rows,
            [False, False, True, True, True],
        ),
        Rule(),
        Pairs(
            [
                ("Opening balance:", money(opening)),
                ("Total debits:", money(debits)),
                ("Total credits:", money(credits)),
                ("Closing balance:", money(balance)),
            ],
            spread=True,
        ),
        Gap(0.5),
        Lines([f"Questions? Call {phone}"]),
    ]
    fields = [
        Field("What is the closing balance?", money(balance), "amount"),
        Field("What is the opening balance?", money(opening), "amount"),
        Field("What are the last four digits of the account number?", account, "number"),
        Field("Who is the account holder?", holder, "name"),
        Field("What is the total of the debits?", money(debits), "amount"),
    ]
    for when, text, debit, credit, after in rng.sample(rows, min(2, len(rows))):
        fields.append(Field(f"What was the balance after the {text} transaction?", after, "amount"))
        fields.append(Field(f"On what date was the {text} transaction?", when, "date"))
    return Doc(
        "bank_statement", rng.choice(["letter_landscape", "a4_landscape", "letter"]), blocks, fields
    )


TEMPLATES = {
    "invoice": invoice,
    "receipt": receipt,
    "form": form,
    "memo": memo,
    "letter": letter,
    "timetable": timetable,
    "price_list": price_list,
    "report": report,
    "shipping_label": shipping_label,
    "bank_statement": bank_statement,
}


# ---------------------------------------------------------------------------
# 4. Layout and drawing
# ---------------------------------------------------------------------------


@dataclass
class Look:
    """How one page is set: font, sizes in drawn px (SCALE x stored), spacing, colors."""

    font: FontChoice
    body: int
    title_scale: float  # title size / body size
    pitch: float  # line height, as a multiple of the body size
    margin_x: int
    margin_y: int
    ink: tuple
    paper: tuple


@dataclass
class Laid:
    """A page laid out: what to draw and the text in reading order."""

    width: int
    height: int
    texts: list = field(default_factory=list)  # (x, y, text, size, bold)
    rules: list = field(default_factory=list)  # (x0, y, x1)
    lines: list = field(default_factory=list)  # reading order, one string per printed line


def text_width(look: Look, text: str, size: int, bold: bool = False) -> float:
    return get_font(look.font.path, size, bold, look.font.bold_path).getlength(text)


def wrap(look: Look, text: str, width: float) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and text_width(look, candidate, look.body) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return lines + [line] if line else lines


def layout(doc: Doc, look: Look, width: int, height: int | None) -> Laid | None:
    """Every line at its place, top to bottom. None if something is wider than
    the text area or the page is too short (`height` None: as long as needed)."""
    out = Laid(width, height or 0)
    left, right = look.margin_x, width - look.margin_x
    room = right - left
    step = look.body * look.pitch
    title = round(look.body * look.title_scale)
    y = look.margin_y

    def place(x: float, text: str, size: int, bold: bool = False) -> None:
        out.texts.append((x, y, text, size, bold))

    def aligned(text: str, size: int, align: str, bold: bool) -> bool:
        w = text_width(look, text, size, bold)
        if w > room:
            return False
        x = {"left": left, "center": left + (room - w) / 2, "right": right - w}[align]
        place(x, text, size, bold)
        out.lines.append(text)
        return True

    for block in doc.blocks:
        if isinstance(block, Title):
            if not aligned(block.text, title, block.align, True):
                return None
            y += title * look.pitch
        elif isinstance(block, Lines):
            for text in block.texts:
                if not aligned(text, look.body, block.align, block.bold):
                    return None
                y += step
        elif isinstance(block, Paragraph):
            for text in wrap(look, block.text, room):
                place(left, text, look.body)
                out.lines.append(text)
                y += step
        elif isinstance(block, Pairs):
            gap = look.body
            tab = left + max(text_width(look, label, look.body) for label, _ in block.pairs) + gap
            for label, value in block.pairs:
                w = text_width(look, value, look.body)
                x = right - w if block.spread else tab
                if x < left + text_width(look, label, look.body) + gap or x + w > right + 1:
                    return None
                place(left, label, look.body)
                place(x, value, look.body)
                out.lines.append(f"{label} {value}")
                y += step
        elif isinstance(block, Table):
            gap = look.body * 1.2
            cells = [block.header] + block.rows
            widths = [
                max(text_width(look, row[c], look.body, row is block.header) for row in cells)
                for c in range(len(block.header))
            ]
            if sum(widths) + gap * (len(widths) - 1) > room:
                return None
            starts = [left + sum(widths[:c]) + gap * c for c in range(len(widths))]
            for row in cells:
                header = row is block.header
                for c, text in enumerate(row):
                    shift = (
                        widths[c] - text_width(look, text, look.body, header)
                        if block.numeric[c]
                        else 0
                    )
                    if text:
                        place(starts[c] + shift, text, look.body, header)
                out.lines.append(" ".join(t for t in row if t))
                y += step
                if header:
                    out.rules.append(
                        (left, y - step * 0.15, left + sum(widths) + gap * (len(widths) - 1))
                    )
                    y += step * 0.2
        elif isinstance(block, Rule):
            out.rules.append((left, y + step * 0.2, right))
            y += step * 0.6
        elif isinstance(block, Gap):
            y += step * block.lines * 0.7
    if height is None:
        out.height = int(y + look.margin_y)
    elif y > height - look.margin_y:
        return None
    return out


def draw(laid: Laid, look: Look) -> Image.Image:
    image = Image.new("RGB", (laid.width, laid.height), look.paper)
    pen = ImageDraw.Draw(image)
    for x, y, text, size, bold in laid.texts:
        font = get_font(look.font.path, size, bold, look.font.bold_path)
        stroke = 1 if fake_bold(look.font, bold) else 0
        pen.text((x, y), text, font=font, fill=look.ink, stroke_width=stroke, stroke_fill=look.ink)
    for x0, y, x1 in laid.rules:
        pen.line([(x0, y), (x1, y)], fill=look.ink, width=max(1, look.body // 12))
    return image


# ---------------------------------------------------------------------------
# 5. Scan effects: paper, lighting, tilt, blur, noise, JPEG
# ---------------------------------------------------------------------------

PAPER_COLORS = {"white": (252, 252, 250), "cream": (248, 242, 226), "gray": (232, 232, 230)}


def scan(image: Image.Image, size: tuple[int, int], rng: random.Random, max_tilt: float) -> tuple:
    """Make a drawn page look scanned and shrink it to `size`. Returns (JPEG bytes, effects)."""
    gen = np.random.default_rng(rng.getrandbits(64))
    fx = {
        "tilt": round(rng.uniform(-max_tilt, max_tilt), 2) if rng.random() < 0.7 else 0.0,
        "light": round(rng.uniform(0.0, 0.18), 3),
        "blur": round(rng.uniform(0.0, 1.2), 2),
        "noise": round(rng.uniform(0.0, 7.0), 1),
        "jpeg": rng.randint(35, 90),
        "gray": rng.random() < 0.3,
    }
    if fx["tilt"]:
        bed = image.getpixel((0, 0)) if rng.random() < 0.7 else (rng.randint(30, 90),) * 3
        image = image.rotate(fx["tilt"], Image.Resampling.BICUBIC, fillcolor=bed)
    # Uneven lighting: a linear falloff in a random direction, darkest at one edge.
    pixels = np.asarray(image, dtype=np.float32)
    h, w = pixels.shape[:2]
    angle = rng.uniform(0, 2 * np.pi)
    ys, xs = np.mgrid[0:h, 0:w]
    ramp = (xs / w - 0.5) * np.cos(angle) + (ys / h - 0.5) * np.sin(angle)
    pixels *= (1.0 - fx["light"] * (ramp - ramp.min()) / max(np.ptp(ramp), 1e-6))[..., None]
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    if fx["blur"]:
        image = image.filter(ImageFilter.GaussianBlur(fx["blur"]))
    image = image.resize(size, Image.Resampling.LANCZOS)
    pixels = np.asarray(image, dtype=np.float32)
    pixels += gen.normal(0.0, fx["noise"], pixels.shape)
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    if fx["gray"]:
        image = image.convert("L").convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=fx["jpeg"])
    return buffer.getvalue(), fx


# ---------------------------------------------------------------------------
# 6. Turns
# ---------------------------------------------------------------------------

TRANSCRIBE = "Transcribe the text on this page."
TRANSCRIBE_FIRST = "Transcribe the first {n} lines of text on this page."


def grid_of(width: int, height: int, fit: dict) -> tuple[int, int]:
    return tiling.grid_for(width, height, fit["tiling"])


def sample_length(turns: list[list[str]], grid: tuple[int, int], tokenizer, fit: dict) -> int:
    """Tokens of one packed sample: the same function pack.py uses."""
    ids, _ = pack.tokenize_sample([(q, a) for q, a, *_ in turns], tokenizer, fit, grid)
    return len(ids)


def transcription_turn(lines: list[str], grid, tokenizer, fit: dict) -> tuple[list[str], int]:
    """The whole page if it fits `seq_len`, else its first N lines. Returns (turn, N)."""
    n = len(lines)
    while n > 0:
        question = TRANSCRIBE if n == len(lines) else TRANSCRIBE_FIRST.format(n=n)
        turn = [question, "\n".join(lines[:n]), "transcribe"]
        if sample_length([turn], grid, tokenizer, fit) <= fit["seq_len"]:
            return turn, n
        n -= 1
    raise ValueError("not even one line fits next to the image")


def pick_fields(fields: list[Field], rng: random.Random, n: int) -> list[Field]:
    """n fields with different questions, numeric kinds first: one non-numeric
    field at most when the page has numeric ones to spare."""
    by_question = {f.question: f for f in fields}  # last one wins if a template repeats a question
    numeric = [f for f in by_question.values() if f.kind in NUMERIC_KINDS]
    other = [f for f in by_question.values() if f.kind not in NUMERIC_KINDS]
    take = min(len(numeric), n - (1 if other else 0))
    chosen = rng.sample(numeric, take) + rng.sample(other, min(len(other), n - take))
    rng.shuffle(chosen)
    return chosen


def choice_turn(f: Field, rng: random.Random) -> list[str] | None:
    """A lettered question whose wrong options are near misses of the printed value."""
    style = rng.choice(["cv_bench", "mmbench"])
    wrong = v.near_misses(f.answer, f.kind, rng, rng.randint(2, 3))
    if len(wrong) < 2:
        return None
    position = rng.randrange(len(wrong) + 1)
    options = wrong[:position] + [f.answer] + wrong[position:]
    letter = mcq3.LETTERS[position]
    answer = f"({letter})" if style == "cv_bench" else letter
    return [mcq3.format_prompt(f.question, options, style), answer, "fields"]


def page_turns(doc: Doc, lines: list[str], grid, rng: random.Random, tokenizer, fit: dict):
    """(turns, counts): the transcription, then 3-5 field questions and 0-2
    multiple-choice questions, 5 question turns at most (one conversation)."""
    transcribe, n_lines = transcription_turn(lines, grid, tokenizer, fit)
    n_fields = rng.randint(3, 5)
    asked = pick_fields(doc.fields, rng, n_fields)
    turns = [[f.question, f.answer, "fields"] for f in asked]
    numeric = [f for f in doc.fields if f.kind in NUMERIC_KINDS and f not in asked]
    for f in rng.sample(numeric, min(len(numeric), 5 - len(turns))):
        turn = choice_turn(f, rng)
        if turn:
            turns.append(turn)
    rng.shuffle(turns)
    while sample_length(turns, grid, tokenizer, fit) > fit["seq_len"]:
        turns.pop()  # long options next to a 3 x 3 grid; has not happened in tests
    counts = {
        "n_lines": len(lines),
        "n_transcribed": n_lines,
        "n_fields": len(asked),
        "n_choices": len(turns) - len(asked),
    }
    return [transcribe] + turns, counts


# ---------------------------------------------------------------------------
# 7. One page, a chunk of pages, the held-out eval set
# ---------------------------------------------------------------------------

STYLE_WEIGHTS = {"sans": 0.45, "serif": 0.25, "mono": 0.30}
ITEM_LIMITS = [99, 10, 7, 5, 3, 2]  # max_items on each retry after an overflow


def pick_font(fonts: list[FontChoice], doc: Doc, rng: random.Random) -> FontChoice:
    styles = sorted({f.style for f in fonts})
    if doc.font_style in styles and rng.random() < 0.8:
        style = doc.font_style
    else:
        style = rng.choices(styles, [STYLE_WEIGHTS.get(s, 0.2) for s in styles])[0]
    return rng.choice([f for f in fonts if f.style == style])


def pick_look(doc: Doc, fonts: list[FontChoice], cap_px: float, width: int, rng) -> Look:
    font = pick_font(fonts, doc, rng)
    body = max(1, round(cap_px * SCALE / font.cap_ratio))
    paper = PAPER_COLORS[rng.choice(["white", "white", "cream", "gray"])]
    ink = (rng.randint(0, 60),) * 3
    margin = rng.uniform(0.07, 0.11) if doc.paper != "receipt" else rng.uniform(0.07, 0.09)
    return Look(
        font,
        body,
        rng.uniform(1.25, 1.7),
        rng.uniform(1.3, 1.6),
        round(width * margin),
        round(width * rng.uniform(0.05, 0.08)),
        ink,
        paper,
    )


def compose(family: str, rng: random.Random, fonts: list[FontChoice], lcfg: dict):
    """A Doc and its layout, shrinking the text to the legibility floor and then
    the number of rows until the page fits. Returns (doc, look, laid, cap_px)."""
    for max_items in ITEM_LIMITS:
        doc = TEMPLATES[family](rng, max_items)
        width, height = paper_size(doc.paper, lcfg, rng)
        cap = rng.uniform(lcfg["min_cap_px"], lcfg["max_cap_px"])
        look = pick_look(doc, fonts, cap, width * SCALE, rng)
        while True:
            look.body = max(1, round(cap * SCALE / look.font.cap_ratio))
            laid = layout(doc, look, width * SCALE, None if height is None else height * SCALE)
            if laid and doc.paper == "receipt":
                # As long as its content, within the page side and the aspect limit.
                longest = min(lcfg.get("page_side", BASE_SIDE), 3 * width) * SCALE
                laid = laid if laid.height <= longest else None
            if laid:
                return doc, look, laid, cap
            if cap <= lcfg["min_cap_px"]:
                break
            cap = max(lcfg["min_cap_px"], cap - 0.5)
    raise ValueError(f"{family}: no layout fits")


def render_page(seed: int, family: str, fonts: list[FontChoice], lcfg: dict, tokenizer, fit: dict):
    """One page. Returns (JPEG bytes, record): the record holds the reading-order
    lines, every field, the chosen turns and the look, for the catalog and tests."""
    rng = random.Random(f"synth_pages/{seed}")
    doc, look, laid, cap = compose(family, rng, fonts, lcfg)
    size = (laid.width // SCALE, laid.height // SCALE)
    laid_image = draw(laid, look)
    data, effects = scan(laid_image, size, rng, max_tilt=1.0 if doc.paper == "receipt" else 2.0)
    grid = grid_of(*size, fit)
    turns, counts = page_turns(doc, laid.lines, grid, rng, tokenizer, fit)
    record = {
        "seed": seed,
        "family": family,
        "paper": doc.paper,
        "width": size[0],
        "height": size[1],
        "grid": grid,
        "font": Path(look.font.path).name,
        "cap_px": round(cap, 2),
        "lines": laid.lines,
        "fields": [f.__dict__ for f in doc.fields],
        "turns": turns,
        "effects": effects,
        **counts,
    }
    return data, record


def family_of(seed: int, families: list[str]) -> str:
    """Families take turns, so every chunk holds each family equally."""
    return families[seed % len(families)]


def build_chunk(cfg: dict, chunk: int, tokenizer) -> dict:
    """Pages `chunk * chunk_pages` .. +chunk_pages: image shards and one catalog
    part. Same shapes as stage3_builders.build, so ingest reads them unchanged."""
    from pipeline.catalog import write_catalog
    from pipeline.fetch import shard_record, write_shard

    start_time = time.time()
    scfg, ccfg = cfg["synth"], cfg["catalog"]
    fonts = font_choices(scfg["fonts"], scfg["font_dir"])
    first = scfg["seed_start"] + chunk * scfg["chunk_pages"]
    seeds = range(first, min(first + scfg["chunk_pages"], scfg["seed_start"] + scfg["pages"]))
    name = scfg["source"]
    rows, records, shard_paths, counts = [], [], [], {}

    def flush():
        path = f"{ccfg['build_shards_dir']}/{name}/{chunk:04d}_{len(shard_paths):03d}.parquet"
        write_shard(records, Path(path))
        for row in rows[len(rows) - len(records) :]:
            row["image_shard"] = path
        shard_paths.append(path)
        records.clear()

    for seed in seeds:
        family = family_of(seed, scfg["families"])
        data, page = render_page(seed, family, fonts, scfg["legibility"], tokenizer, scfg["fit"])
        key = f"{name}/{family}/{seed:07d}"
        records.append(shard_record(key, data, ccfg["max_side"], ccfg["jpeg_quality"]))
        rows.append(
            {
                "id": key,
                "source": name,
                "source_id": seed,
                "text": None,
                "captions": [],
                "qa": json.dumps(page["turns"]),
                "license": scfg["license"],
                "license_url": None,
                "url": f"synthetic://{name}/{seed}",
                "image_key": key,
            }
        )
        for k in ("n_lines", "n_transcribed", "n_fields", "n_choices"):
            counts[k] = counts.get(k, 0) + page[k]
        counts["first_n_lines_prompts"] = counts.get("first_n_lines_prompts", 0) + (
            page["n_transcribed"] < page["n_lines"]
        )
        counts[f"family/{family}"] = counts.get(f"family/{family}", 0) + 1
        if len(records) == ccfg["shard_size"]:
            flush()
    if records:
        flush()
    write_catalog(rows, f"{ccfg['build_dir']}/parts/{name}_{chunk:04d}.parquet")
    return {
        "chunk": chunk,
        "pages": len(rows),
        "first_seed": first,
        **counts,
        "shards": len(shard_paths),
        "seconds": round(time.time() - start_time, 1),
    }


def build_heldout(cfg: dict, tokenizer) -> list[dict]:
    """The held-out eval pages: their own seed range, all ten families, the two
    `heldout_families` never seen in training. Each page keeps `questions_per_page`
    field questions (no multiple choice, no transcription). Rows for
    eval/track_b_eval.py:synth_pages; image bytes stored at the training size."""
    from pipeline.common import normalize_image

    hcfg, scfg, ccfg = cfg["synth"]["heldout"], cfg["synth"], cfg["catalog"]
    fonts = font_choices(scfg["fonts"], scfg["font_dir"])
    rows = []
    for seed in range(hcfg["seed_start"], hcfg["seed_start"] + hcfg["pages"]):
        # Half the pages are the held-out families, half the training ones.
        pool = hcfg["heldout_families"] if seed % 2 else scfg["families"]
        family = family_of(seed // 2, pool)
        data, page = render_page(seed, family, fonts, scfg["legibility"], tokenizer, scfg["fit"])
        stored, _, _ = normalize_image(data, ccfg["max_side"], ccfg["jpeg_quality"])
        rng = random.Random(f"synth_pages/heldout/{seed}")
        doc_fields = [Field(**f) for f in page["fields"]]
        asked = pick_fields(doc_fields, rng, hcfg["questions_per_page"])
        rows.append(
            {
                "id": f"synth_heldout/{family}/{seed}",
                "seed": seed,
                "family": family,
                "unseen_family": family in hcfg["heldout_families"],
                "image": stored,
                "width": page["width"],
                "height": page["height"],
                "qa": json.dumps([[f.question, f.answer, f.kind] for f in asked]),
            }
        )
    return rows

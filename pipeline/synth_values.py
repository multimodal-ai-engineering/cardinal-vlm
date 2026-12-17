"""Made-up field values for the synthetic document pages (pipeline/synth_pages.py).

Every function takes a seeded `random.Random` and returns the exact string
printed on the page. Questions about a page are answered with the same
string, so the answer is always in the page's text.

Where the values come from:
- People: a first name and a last name, each from a short list of common
  names, paired at random. The pairs name nobody in particular.
- Companies, streets and towns: made-up compositions of common words.
- Phone numbers: the 555-0100..555-0199 block, which North American
  numbering reserves for fiction.
- Email addresses: example.com, example.org and example.net (RFC 2606).
- IDs: letters without I and O, so no ID can be misread as 1 or 0 by design.

A page picks one money, date and time style and prints every value in it,
as a real document does. `near_misses` makes wrong options for the
multiple-choice questions: the printed value with one digit changed or
swapped, and for amounts and counts also added or removed.

The 12 hand-made scans of scripts/ood_scans.py stay out of training. Their
proper names ("Jordan Lee", "Denver", "Corner Grocery", "Example Bakery",
"Harbor") are not in these lists; tests/test_synth_pages.py checks that.
"""

import datetime
import random
import re

FIRST_NAMES = [
    "James",
    "Mary",
    "Robert",
    "Patricia",
    "John",
    "Linda",
    "Michael",
    "Barbara",
    "David",
    "Elizabeth",
    "William",
    "Susan",
    "Richard",
    "Karen",
    "Thomas",
    "Nancy",
    "Daniel",
    "Sarah",
    "Paul",
    "Lisa",
    "Mark",
    "Sandra",
    "Steven",
    "Ashley",
    "Andrew",
    "Emily",
    "Kevin",
    "Donna",
    "Brian",
    "Michelle",
    "Maria",
    "Carmen",
    "Ana",
    "Luis",
    "Carlos",
    "Sofia",
    "Wei",
    "Mei",
    "Priya",
    "Ravi",
    "Amir",
    "Fatima",
    "Omar",
    "Leila",
    "Hiroshi",
    "Yuki",
    "Olga",
    "Ivan",
    "Grace",
    "Samuel",
]
LAST_NAMES = [
    "Smith",
    "Johnson",
    "Williams",
    "Brown",
    "Jones",
    "Garcia",
    "Miller",
    "Davis",
    "Rodriguez",
    "Martinez",
    "Hernandez",
    "Lopez",
    "Gonzalez",
    "Wilson",
    "Anderson",
    "Taylor",
    "Moore",
    "Jackson",
    "Martin",
    "Thompson",
    "White",
    "Harris",
    "Clark",
    "Lewis",
    "Walker",
    "Hall",
    "Allen",
    "Young",
    "King",
    "Wright",
    "Scott",
    "Green",
    "Baker",
    "Adams",
    "Nelson",
    "Hill",
    "Campbell",
    "Mitchell",
    "Roberts",
    "Carter",
    "Patel",
    "Chen",
    "Wang",
    "Singh",
    "Kim",
    "Nguyen",
    "Ali",
    "Khan",
    "Sato",
    "Novak",
]

TOWN_STARTS = [
    "Ash",
    "Elm",
    "Maple",
    "Oak",
    "Pine",
    "Cedar",
    "Willow",
    "Birch",
    "Stone",
    "Clear",
    "Fair",
    "Green",
    "Red",
    "Silver",
    "Spring",
    "Wood",
    "Glen",
    "Lake",
]
TOWN_ENDS = [
    "ford",
    "dale",
    "field",
    "brook",
    "ton",
    "wick",
    "view",
    "mont",
    "ridge",
    "haven",
    "wood",
    "crest",
    "vale",
    "bury",
]
REGIONS = ["NA", "WS", "ER", "NT", "ST", "CV", "MR", "LK", "PV", "RD"]  # made up, not US states
STREET_NAMES = [
    "Willow",
    "Station",
    "Mill",
    "Church",
    "Park",
    "River",
    "Hill",
    "Market",
    "Orchard",
    "Union",
    "Lincoln",
    "Bridge",
    "Garden",
    "Meadow",
    "Spring",
]
STREET_KINDS = ["St", "Ave", "Rd", "Lane", "Way", "Blvd", "Dr", "Ct"]

COMPANY_FIRST = [
    "North",
    "Blue",
    "Bright",
    "Summit",
    "Harvest",
    "Granite",
    "Copper",
    "Riverside",
    "Lakeshore",
    "Evergreen",
    "Prairie",
    "Keystone",
    "Lantern",
    "Pioneer",
    "Crescent",
    "Meridian",
    "Beacon",
    "Juniper",
]
COMPANY_SECOND = [
    "Supply",
    "Works",
    "Logistics",
    "Foods",
    "Print",
    "Tools",
    "Labs",
    "Office",
    "Hardware",
    "Textiles",
    "Electric",
    "Garden",
    "Paper",
    "Freight",
    "Bakery Supply",
    "Auto Parts",
    "Dental",
    "Market",
]
COMPANY_ENDS = ["Co.", "Inc.", "LLC", "Ltd.", "Group", "& Sons", ""]
STORE_KINDS = ["MARKET", "FOODS", "PHARMACY", "HARDWARE", "CAFE", "BOOKS", "DELI", "GARDEN"]

# Things that appear on invoices, receipts and price lists.
GOODS = [
    "Printer paper A4",
    "Ballpoint pens",
    "Stapler",
    "Desk lamp",
    "USB cable",
    "Coffee beans 1kg",
    "Paper towels",
    "Hand soap",
    "Notebook",
    "Envelopes",
    "Shipping boxes",
    "Packing tape",
    "Whiteboard",
    "Markers",
    "Folders",
    "Batteries AA",
    "Extension cord",
    "Light bulbs",
    "Toner cartridge",
    "Labels",
    "Safety gloves",
    "Cleaning spray",
    "Trash bags",
    "Water bottles",
    "Mouse pad",
]
GROCERIES = [
    "Milk",
    "Eggs",
    "Bread",
    "Butter",
    "Apples",
    "Bananas",
    "Rice",
    "Pasta",
    "Tomatoes",
    "Cheese",
    "Yogurt",
    "Coffee",
    "Tea",
    "Orange juice",
    "Chicken",
    "Onions",
    "Potatoes",
    "Carrots",
    "Cereal",
    "Olive oil",
    "Flour",
    "Sugar",
    "Lettuce",
    "Grapes",
    "Soap",
    "Tissues",
    "Dish soap",
    "Peanut butter",
]
SERVICES = [
    "Consulting hours",
    "Site visit",
    "Design review",
    "Installation",
    "Maintenance plan",
    "Training session",
    "Repair labor",
    "Delivery fee",
    "Software license",
    "Cloud storage",
    "Data backup",
    "Inspection",
]

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

# One style per page. `symbol` before the number or `code` after it.
MONEY_STYLES = [
    {"symbol": "$", "code": None, "thousands": True},
    {"symbol": "$", "code": None, "thousands": False},
    {"symbol": None, "code": "USD", "thousands": True},
    {"symbol": "€", "code": None, "thousands": True},
    {"symbol": None, "code": "EUR", "thousands": False},
    {"symbol": "£", "code": None, "thousands": True},
    {"symbol": None, "code": None, "thousands": True},
]
DATE_STYLES = ["iso", "us", "dotted", "long", "day_month", "short_month"]
TIME_STYLES = ["24h", "12h"]
ID_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # no I or O


# ---------------------------------------------------------------------------
# People, places, companies
# ---------------------------------------------------------------------------


def person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def people(rng: random.Random, n: int) -> list[str]:
    """n different names (a page never shows the same person twice by accident)."""
    out: list[str] = []
    while len(out) < n:
        name = person(rng)
        if name not in out:
            out.append(name)
    return out


def town(rng: random.Random) -> str:
    return rng.choice(TOWN_STARTS) + rng.choice(TOWN_ENDS)


def postal_code(rng: random.Random) -> str:
    return f"{rng.randint(10000, 99999)}"


def street(rng: random.Random) -> str:
    return f"{rng.randint(1, 9899)} {rng.choice(STREET_NAMES)} {rng.choice(STREET_KINDS)}"


def city_line(rng: random.Random) -> str:
    return f"{town(rng)}, {rng.choice(REGIONS)} {postal_code(rng)}"


def company(rng: random.Random) -> str:
    return " ".join(
        p
        for p in (rng.choice(COMPANY_FIRST), rng.choice(COMPANY_SECOND), rng.choice(COMPANY_ENDS))
        if p
    )


def store_name(rng: random.Random) -> str:
    return f"{rng.choice(COMPANY_FIRST).upper()} {rng.choice(STORE_KINDS)}"


def phone(rng: random.Random) -> str:
    area, line = rng.randint(201, 989), rng.randint(100, 199)
    return rng.choice([f"({area}) 555-0{line}", f"{area}-555-0{line}", f"555-0{line}"])


def email(rng: random.Random, name: str) -> str:
    first, last = name.lower().split()[:2]
    return f"{first}.{last}@{rng.choice(['example.com', 'example.org', 'example.net'])}"


# ---------------------------------------------------------------------------
# Numbers, money, dates, times, IDs
# ---------------------------------------------------------------------------


def digits(rng: random.Random, n: int) -> str:
    """n digits; the first is not 0, so the value keeps its length when read as a number."""
    return str(rng.randint(1, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(n - 1))


def letters(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(ID_LETTERS) for _ in range(n))


def money_style(rng: random.Random) -> dict:
    return rng.choice(MONEY_STYLES)


def money(cents: int, style: dict) -> str:
    """12345678 -> "$123,456.78", "123456.78 EUR", ... as the page's style says."""
    sign = "-" if cents < 0 else ""
    units, rest = divmod(abs(cents), 100)
    number = f"{units:,}" if style["thousands"] else f"{units}"
    number = f"{number}.{rest:02d}"
    if style["symbol"]:
        return f"{sign}{style['symbol']}{number}"
    if style["code"]:
        return f"{sign}{number} {style['code']}"
    return f"{sign}{number}"


def cents_between(rng: random.Random, low: float, high: float) -> int:
    """A price in cents. Most prices end in .00, .50, .95 or .99, the rest anywhere."""
    units = rng.randint(int(low), int(high))
    return units * 100 + rng.choice([0, 0, 50, 95, 99, rng.randint(1, 98)])


def date_between(rng: random.Random, first_year: int = 2019, last_year: int = 2027):
    start = datetime.date(first_year, 1, 1).toordinal()
    end = datetime.date(last_year, 12, 31).toordinal()
    return datetime.date.fromordinal(rng.randint(start, end))


def date_text(d: datetime.date, style: str) -> str:
    if style == "iso":
        return d.isoformat()
    if style == "us":
        return f"{d.month:02d}/{d.day:02d}/{d.year}"
    if style == "dotted":
        return f"{d.day:02d}.{d.month:02d}.{d.year}"
    if style == "long":
        return f"{MONTHS[d.month - 1]} {d.day}, {d.year}"
    if style == "day_month":
        return f"{d.day} {MONTHS[d.month - 1][:3]} {d.year}"
    return f"{MONTHS[d.month - 1][:3]} {d.day}, {d.year}"


def time_text(minutes: int, style: str) -> str:
    """Minutes after midnight -> "08:15" or "8:15 AM"."""
    hour, minute = divmod(minutes % (24 * 60), 60)
    if style == "24h":
        return f"{hour:02d}:{minute:02d}"
    suffix = "AM" if hour < 12 else "PM"
    return f"{(hour - 1) % 12 + 1}:{minute:02d} {suffix}"


def invoice_number(rng: random.Random) -> str:
    return rng.choice(
        [
            f"INV-{digits(rng, 4)}-{digits(rng, 4)}",
            f"INV{digits(rng, 6)}",
            f"{rng.randint(2019, 2027)}-{digits(rng, 5)}",
            f"{letters(rng, 2)}-{digits(rng, 6)}",
        ]
    )


def order_number(rng: random.Random) -> str:
    return rng.choice(
        [f"PO-{digits(rng, 5)}", f"#{digits(rng, 6)}", f"{letters(rng, 3)}{digits(rng, 5)}"]
    )


def reference(rng: random.Random) -> str:
    return rng.choice(
        [
            f"REF {digits(rng, 4)}/{digits(rng, 2)}",
            f"{letters(rng, 2)}{digits(rng, 7)}",
            f"Case {digits(rng, 6)}",
        ]
    )


def member_id(rng: random.Random) -> str:
    return rng.choice(
        [
            f"M-{digits(rng, 6)}",
            f"{letters(rng, 1)}{digits(rng, 8)}",
            f"{digits(rng, 4)} {digits(rng, 4)}",
        ]
    )


def tracking_number(rng: random.Random) -> str:
    return rng.choice(
        [
            f"TRK {digits(rng, 4)} {digits(rng, 4)} {digits(rng, 4)}",
            f"{letters(rng, 2)}{digits(rng, 9)}{letters(rng, 2)}",
            f"1Z{letters(rng, 3)}{digits(rng, 3)}{digits(rng, 10)}",
        ]
    )


def card_last_four(rng: random.Random) -> str:
    return f"{rng.randint(0, 9999):04d}"


# ---------------------------------------------------------------------------
# Near-miss distractors for multiple-choice questions
# ---------------------------------------------------------------------------


def normalize_exact(text: str) -> str:
    """The form exact-match scoring compares (eval/track_b_eval.py, task synth_pages):
    lowercase; currency symbols and codes (USD, EUR, GBP) dropped; thousands
    separators dropped (1,234.50 -> 1234.50); whitespace collapsed; trailing
    punctuation dropped. Decimals stay: 312 and 312.00 are different readings."""
    text = text.lower().strip()
    text = re.sub(r"[$€£¥]|\b(?:usd|eur|gbp)\b", " ", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = " ".join(text.split())
    return text.rstrip(".,;:!?").strip()


def edit_digits(digits_: str, edit: str, rng: random.Random) -> str | None:
    """One misreading of a run of digits: swap two neighbours, change one,
    repeat one, or drop one."""
    i = rng.randrange(len(digits_))
    if edit == "swap":
        pairs = [j for j in range(len(digits_) - 1) if digits_[j] != digits_[j + 1]]
        if not pairs:
            return None
        j = rng.choice(pairs)
        return digits_[:j] + digits_[j + 1] + digits_[j] + digits_[j + 2 :]
    if edit == "change":
        return (
            digits_[:i]
            + rng.choice([d for d in "0123456789" if d != digits_[i]])
            + digits_[i + 1 :]
        )
    if edit == "repeat":
        return digits_[:i] + digits_[i] + digits_[i:]
    if len(digits_) < 2:
        return None
    return digits_[:i] + digits_[i + 1 :]


def misread_number(text: str, rng: random.Random) -> str | None:
    """An amount or count with one digit misread. The integer part can grow or
    shrink (312 -> 3122, 31); decimals keep their length; thousands separators
    are set again, so "$1,234.50" never becomes "$1,2345.50"."""
    match = re.search(r"\d[\d,]*(?:\.\d+)?", text)
    if not match:
        return None
    whole, _, frac = match.group().partition(".")
    grouped, whole = "," in whole, whole.replace(",", "")
    if frac and rng.random() < 0.3:
        frac = edit_digits(frac, rng.choice(["swap", "change"]), rng)
    else:
        whole = edit_digits(whole, rng.choice(["swap", "change", "repeat", "drop"]), rng)
    if whole is None or frac is None or len(whole) > 1 and whole[0] == "0":
        return None  # no edit possible, or a leading zero ("0312")
    whole = f"{int(whole):,}" if grouped else whole
    number = whole + (f".{frac}" if frac else "")
    return text[: match.start()] + number + text[match.end() :]


def misread_code(text: str, rng: random.Random) -> str | None:
    """A date, time, phone number or ID with one digit swapped or changed: the
    format stays, so only reading the digits tells the options apart."""
    spots = [i for i, c in enumerate(text) if c.isdigit()]
    if not spots:
        return None
    if rng.random() < 0.5:
        i = rng.choice(spots)
        return text[:i] + rng.choice([d for d in "0123456789" if d != text[i]]) + text[i + 1 :]
    pairs = [j for j in spots if j + 1 in spots and text[j] != text[j + 1]]
    if not pairs:
        return None
    j = rng.choice(pairs)
    return text[:j] + text[j + 1] + text[j] + text[j + 2 :]


def plausible(text: str) -> bool:
    """False for an impossible time or date ("08:75", "13/41/2026"): an option the
    model could reject without reading the page teaches nothing."""
    for hour, minute in re.findall(r"\b(\d{1,2}):(\d{2})\b", text):
        if int(hour) > 23 or int(minute) > 59:
            return False
    for a, b, _ in re.findall(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b", text):
        if max(int(a), int(b)) > 31 or min(int(a), int(b)) > 12 or min(int(a), int(b)) == 0:
            return False
    for _, month, day in re.findall(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        if not (1 <= int(month) <= 12 and 1 <= int(day) <= 31):
            return False
    return True


def near_misses(answer: str, kind: str, rng: random.Random, n: int) -> list[str]:
    """Up to n distinct wrong values, each one digit edit away from `answer`.
    "312.00" -> "321.00", "318.00", "3122.00", ... Never equal to the answer
    after normalization, never an impossible time or date."""
    misread = misread_number if kind in ("amount", "number") else misread_code
    seen, out = {normalize_exact(answer)}, []
    for _ in range(60):
        if len(out) == n:
            break
        wrong = misread(answer, rng)
        if wrong and plausible(wrong) and normalize_exact(wrong) not in seen:
            seen.add(normalize_exact(wrong))
            out.append(wrong)
    return out

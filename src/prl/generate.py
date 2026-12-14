"""Seeded synthetic patient-record generator.

Creates households of people, then 1 to 4 records per person spread over four source
systems (clinic, lab, pharmacy, insurer). Each source writes its own CSV layout, and noise
is injected per record at documented rates (see NOISE_RATES and DATA.md).

Outputs (all git-ignored, recreated by `make data`):
  data/raw/<source>.csv   one file per source, source-specific columns and formats
  data/truth.parquet      record_id -> entity_id, household_id, relation, noise tags

The truth file is for evaluation only. No pipeline code reads it except evaluate/split/train.
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import polars as pl
from faker import Faker
from faker.providers.address.en_IN import Provider as AddrProvider
from faker.providers.person.en_IN import Provider as PersonProvider

from prl.config import settings
from prl.nicknames import NICK_BY_CANONICAL

SOURCES = ("clinic", "lab", "pharmacy", "insurer")

# Per-record noise probabilities. Documented in DATA.md; keep the two in sync.
NOISE_RATES = {
    "typo_first": 0.12,  # 1 to 2 character edits in the first name
    "typo_last": 0.12,  # 1 to 2 character edits in the surname
    "translit": 0.12,  # transliteration variant (ee->i, th->t, v->w, double letters ...)
    "maiden_name": 0.30,  # married woman's record under her maiden surname (spouses only)
    "nickname": 0.25,  # nickname instead of the given name, among names that have one
    "initial_first": 0.04,  # first name written as an initial ("R Sharma")
    "swap_names": 0.04,  # first and last name swapped
    "swap_day_month": 0.04,  # DD and MM swapped (only possible when day <= 12)
    "dob_year_off": 0.02,  # birth year off by one
    "missing_dob": 0.03,
    "missing_phone": 0.15,
    "old_phone": 0.20,  # a previous mobile number, among people who changed number (30%)
    "missing_gender": 0.03,
    "address_abbrev": 0.20,  # Road -> Rd, Street -> St, Nagar -> Ngr
    "missing_address": 0.04,
}

# Out-of-distribution noise rates gated behind --unseen-noise (never active by default).
UNSEEN_NOISE_RATES = {
    "unseen_nickname": 0.25,  # nickname from UNSEEN_NICKNAMES (not in matcher's resources CSV)
    "initial_only_first": 0.06,  # dotted initial only ("R. Sharma")
    "surname_change": 0.05,  # unrelated surname change (alias / post-registration change)
    "flat_added": 0.10,  # flat / unit designator prepended to house number
    "ocr_swap": 0.10,  # 0/O and 1/l OCR confusion in text, addresses, and phone numbers
}

# Generator-only nicknames kept intentionally outside resources/nicknames.csv.
UNSEEN_NICKNAMES: dict[str, list[str]] = {
    "aadhya": ["aadhu"],
    "andrew": ["andy"],
    "anita": ["annu"],
    "anjali": ["anju"],
    "anthony": ["tony"],
    "bhavna": ["bhavu"],
    "brijesh": ["birju"],
    "chaitanya": ["chaitu"],
    "charles": ["charlie"],
    "david": ["dave"],
    "deepa": ["deepi"],
    "deepak": ["deepu"],
    "henry": ["hank"],
    "indira": ["indu"],
    "kavita": ["kavi"],
    "kavya": ["kavu"],
    "manoj": ["manu"],
    "meera": ["meeru"],
    "nathaniel": ["nate"],
    "neha": ["nehu"],
    "nikita": ["nikki"],
    "nisha": ["nishu"],
    "pallavi": ["pallu"],
    "patrick": ["pat"],
    "peter": ["pete"],
    "raghav": ["raghu"],
    "rekha": ["rekhu"],
    "sanjay": ["sanju"],
    "seema": ["seemu"],
    "sneha": ["snehu"],
    "sunil": ["sonu"],
    "sunita": ["suni"],
    "tanvi": ["tanu"],
    "timothy": ["tim"],
    "varsha": ["varshu"],
    "vincent": ["vinnie"],
    "yamini": ["yamu"],
}

_OCR_CHAR_MAP = {"0": "O", "O": "0", "o": "0", "1": "l", "l": "1"}


def _ocr_swap_str(rng: random.Random, text: str) -> tuple[str, bool]:
    positions = [i for i, ch in enumerate(text) if ch in _OCR_CHAR_MAP]
    if not positions:
        return text, False
    pos = rng.choice(positions)
    chars = list(text)
    chars[pos] = _OCR_CHAR_MAP[chars[pos]]
    return "".join(chars), True

# Extra common Indian first names (with nicknames) so nicknames occur at a realistic rate.
EXTRA_MALE = [
    "Venkatesh",
    "Rajesh",
    "Suresh",
    "Ramesh",
    "Srinivas",
    "Subramanian",
    "Vijay",
    "Abhishek",
    "Rahul",
    "Amit",
    "Sanjay",
    "Manoj",
    "Deepak",
    "Anil",
    "Sunil",
    "Ravi",
]
EXTRA_FEMALE = [
    "Lakshmi",
    "Priyanka",
    "Sunita",
    "Kavita",
    "Rekha",
    "Anita",
    "Geeta",
    "Seema",
    "Pooja",
    "Divya",
    "Gayathri",
    "Madhavi",
    "Elizabeth",
    "Shivani",
    "Radhika",
    "Nandini",
]
COMMON_SURNAMES = [
    "Kumar",
    "Sharma",
    "Singh",
    "Patel",
    "Reddy",
    "Nair",
    "Iyer",
    "Rao",
    "Gupta",
    "Das",
    "Khan",
    "Joshi",
    "Menon",
    "Pillai",
    "Yadav",
    "Mishra",
]
TITLES = {"M": ["Mr.", "Shri"], "F": ["Mrs.", "Ms.", "Smt."]}
# Common romanisation variants of Indian names (applied once, at a random matching spot).
TRANSLIT = [
    ("ee", "i"),
    ("i", "ee"),
    ("oo", "u"),
    ("th", "t"),
    ("t", "th"),
    ("sh", "s"),
    ("v", "w"),
    ("w", "v"),
    ("aa", "a"),
    ("a", "aa"),
    ("ph", "f"),
    ("y", "i"),
    ("ksh", "x"),
    ("dh", "d"),
    ("bh", "b"),
    ("j", "z"),
]
ABBREV = {"Road": "Rd", "Street": "St", "Nagar": "Ngr", "Marg": "Mg", "Circle": "Cir"}


@dataclass
class Address:
    house: str
    street: str
    city: str
    state: str
    pincode: str

    def line(self) -> str:
        return f"{self.house}, {self.street}"


@dataclass
class Person:
    entity_id: str
    household_id: str
    relation: str  # head, spouse, child, twin, junior (shares parent's full name), single
    first: str
    last: str
    gender: str
    dob: date
    phone: str
    old_phone: str | None
    member_id: str
    address: Address
    old_address: Address | None
    moved_on: date | None
    maiden: str | None = None
    records: list[dict] = field(default_factory=list)


class Generator:
    def __init__(self, seed: int, unseen_noise: bool = False):
        self.unseen_noise = unseen_noise
        self.rng = random.Random(seed)
        self.fake = Faker("en_IN")
        self.fake.seed_instance(seed)
        male = sorted(set(PersonProvider.first_names_male)) + EXTRA_MALE
        female = sorted(set(PersonProvider.first_names_female)) + EXTRA_FEMALE
        surnames = sorted(set(PersonProvider.last_names))
        self.rng.shuffle(male)
        self.rng.shuffle(female)
        self.rng.shuffle(surnames)
        # Zipf-like weights: a few names are very common, most are rare (as in real registers).
        self.male = male
        self.female = female
        self.male_w = [1 / (i + 1) ** 0.8 for i in range(len(male))]
        self.female_w = [1 / (i + 1) ** 0.8 for i in range(len(female))]
        self.surnames = COMMON_SURNAMES + surnames
        self.surname_w = [1 / (i + 1) ** 0.9 for i in range(len(self.surnames))]
        self.cities = list(AddrProvider.cities)
        self.states = list(AddrProvider.states)
        self.street_suffix = ["Nagar", "Road", "Street", "Marg", "Circle", "Chowk", "Ganj"]
        self._eid = 0
        self._phones: set[str] = set()
        self._members: set[str] = set()

    # ----- people -------------------------------------------------------------------------
    def _next_eid(self) -> str:
        self._eid += 1
        return f"E{self._eid:07d}"

    def _first(self, gender: str) -> str:
        if gender == "M":
            return self.rng.choices(self.male, self.male_w)[0]
        return self.rng.choices(self.female, self.female_w)[0]

    def _surname(self) -> str:
        return self.rng.choices(self.surnames, self.surname_w)[0]

    def _phone(self) -> str:
        while True:
            p = str(self.rng.choice("6789")) + "".join(self.rng.choices("0123456789", k=9))
            if p not in self._phones:
                self._phones.add(p)
                return p

    def _member(self, policy_prefix: str) -> str:
        while True:
            m = policy_prefix + "".join(self.rng.choices("0123456789", k=4))
            if m not in self._members:
                self._members.add(m)
                return m

    def _address(self) -> Address:
        street = f"{self.rng.choice(self.surnames)} {self.rng.choice(self.street_suffix)}"
        house = self.rng.choice(["H.No. ", "", "Flat ", "#"]) + str(self.rng.randint(1, 999))
        state = self.rng.choice(self.states)
        return Address(
            house,
            street,
            self.rng.choice(self.cities),
            state,
            str(self.rng.randint(110001, 855999)),
        )

    def _dob(self, lo_age: int, hi_age: int) -> date:
        today = date(2026, 1, 1)
        days = self.rng.randint(lo_age * 365, hi_age * 365)
        return today - timedelta(days=days)

    def _person(
        self,
        hh: str,
        relation: str,
        first: str,
        last: str,
        gender: str,
        dob: date,
        address: Address,
        policy: str,
        phone: str | None = None,
    ) -> Person:
        moved = self.rng.random() < 0.35
        return Person(
            entity_id=self._next_eid(),
            household_id=hh,
            relation=relation,
            first=first,
            last=last,
            gender=gender,
            dob=dob,
            phone=phone or self._phone(),
            old_phone=self._phone() if self.rng.random() < 0.3 else None,
            member_id=self._member(policy),
            address=address,
            old_address=self._address() if moved else None,
            moved_on=date(self.rng.randint(2016, 2025), self.rng.randint(1, 12), 1)
            if moved
            else None,
        )

    def household(self, idx: int) -> list[Person]:
        hh = f"H{idx:07d}"
        addr = self._address()
        policy = "".join(self.rng.choices("0123456789", k=8))
        last = self._surname()
        kind = self.rng.choices(["single", "couple", "family"], [0.40, 0.25, 0.35])[0]
        g = self.rng.choice("MF")
        head = self._person(
            hh,
            "single" if kind == "single" else "head",
            self._first(g),
            last,
            g,
            self._dob(22, 85),
            addr,
            policy,
        )
        people = [head]
        if kind == "single":
            return people
        sg = "F" if g == "M" else "M"
        shared_phone = head.phone if self.rng.random() < 0.5 else None  # spouses share a phone
        spouse_dob = head.dob + timedelta(days=self.rng.randint(-6 * 365, 6 * 365))
        spouse = self._person(
            hh, "spouse", self._first(sg), last, sg, spouse_dob, addr, policy, phone=shared_phone
        )
        if sg == "F":
            spouse.maiden = self._surname()
        people.append(spouse)
        if kind == "couple":
            return people
        oldest = max(head.dob, spouse_dob)
        n_kids = self.rng.choice([1, 2, 2, 3])
        father = head if head.gender == "M" else people[1]
        made_twins = False
        for _ in range(n_kids):
            kid_dob = oldest + timedelta(days=self.rng.randint(20 * 365, 38 * 365))
            if kid_dob > date(2025, 12, 1):
                kid_dob = date(2025, 12, 1) - timedelta(days=self.rng.randint(0, 3650))
            kg = self.rng.choice("MF")
            r = self.rng.random()
            if r < 0.12 and kg == "M":
                # Junior: son with exactly the father's name, same address.
                people.append(
                    self._person(hh, "junior", father.first, last, "M", kid_dob, addr, policy)
                )
            elif r < 0.22 and not made_twins:
                # Twins: same DOB, surname, address; different first names, often same gender.
                made_twins = True
                for _t in range(2):
                    tg = kg if self.rng.random() < 0.6 else self.rng.choice("MF")
                    people.append(
                        self._person(hh, "twin", self._first(tg), last, tg, kid_dob, addr, policy)
                    )
            else:
                people.append(
                    self._person(hh, "child", self._first(kg), last, kg, kid_dob, addr, policy)
                )
        return people

    # ----- records ------------------------------------------------------------------------
    def _typo(self, s: str) -> str:
        if len(s) < 3:
            return s
        for _ in range(self.rng.choice([1, 1, 2])):
            i = self.rng.randrange(1, len(s))
            op = self.rng.choice(["sub", "del", "ins", "swap"])
            letter = self.rng.choice("aeiourstnlmkh")
            if op == "sub":
                s = s[:i] + letter + s[i + 1 :]
            elif op == "del" and len(s) > 3:
                s = s[:i] + s[i + 1 :]
            elif op == "ins":
                s = s[:i] + letter + s[i:]
            elif i < len(s) - 1:
                s = s[:i] + s[i + 1] + s[i] + s[i + 2 :]
        return s

    def _translit(self, s: str) -> str:
        low = s.lower()
        options = [(a, b) for a, b in TRANSLIT if a in low[1:]]
        if not options:
            return s
        a, b = self.rng.choice(options)
        i = low.index(a, 1)
        out = low[:i] + b + low[i + len(a) :]
        return out.title()

    def records_for(self, p: Person, counter: list[int]) -> list[dict]:
        n = self.rng.choices([1, 2, 3, 4], [0.52, 0.28, 0.13, 0.07])[0]
        srcs = [self.rng.choice(SOURCES) for _ in range(n)]
        out = []
        for src in srcs:
            counter[0] += 1
            out.append(self._noisy_record(p, src, counter[0]))
        return out

    def _apply_ocr_swap(
        self,
        first: str,
        last: str,
        phone: str | None,
        addr: Address | None,
    ) -> tuple[str, str, str | None, Address | None, bool]:
        fields = [
            name
            for name, val in (
                ("first", first),
                ("last", last),
                ("phone", phone),
                ("house", addr.house if addr else None),
                ("street", addr.street if addr else None),
                ("pincode", addr.pincode if addr else None),
            )
            if val and any(ch in _OCR_CHAR_MAP for ch in val)
        ]
        if not fields:
            return first, last, phone, addr, False
        n_pick = 1 if len(fields) == 1 else self.rng.randint(1, 2)
        swapped = False
        for target in self.rng.sample(fields, n_pick):
            if target == "first":
                first, changed = _ocr_swap_str(self.rng, first)
            elif target == "last":
                last, changed = _ocr_swap_str(self.rng, last)
            elif target == "phone" and phone is not None:
                phone, changed = _ocr_swap_str(self.rng, phone)
            elif target == "house" and addr is not None:
                house, changed = _ocr_swap_str(self.rng, addr.house)
                addr = Address(house, addr.street, addr.city, addr.state, addr.pincode)
            elif target == "street" and addr is not None:
                street, changed = _ocr_swap_str(self.rng, addr.street)
                addr = Address(addr.house, street, addr.city, addr.state, addr.pincode)
            elif target == "pincode" and addr is not None:
                pin, changed = _ocr_swap_str(self.rng, addr.pincode)
                addr = Address(addr.house, addr.street, addr.city, addr.state, pin)
            else:
                changed = False
            swapped = swapped or changed
        return first, last, phone, addr, swapped

    def _noisy_record(self, p: Person, source: str, n: int) -> dict:
        R = NOISE_RATES
        U = UNSEEN_NOISE_RATES
        rr = self.rng.random
        tags: list[str] = []
        rec_date = date(2015, 1, 1) + timedelta(days=self.rng.randint(0, 11 * 365))
        if rec_date < p.dob:
            rec_date = p.dob + timedelta(days=self.rng.randint(1, 400))
        first, last = p.first, p.last
        nicks = NICK_BY_CANONICAL.get(first.lower())
        if nicks and rr() < R["nickname"]:
            first = self.rng.choice(nicks).title()
            tags.append("nickname")
        if self.unseen_noise:
            unseen_nicks = UNSEEN_NICKNAMES.get(first.lower())
            if unseen_nicks and rr() < U["unseen_nickname"]:
                first = self.rng.choice(unseen_nicks).title()
                tags.append("unseen_nickname")
        if p.maiden and p.maiden != last and rr() < R["maiden_name"]:
            last = p.maiden
            tags.append("maiden_name")
        if self.unseen_noise and "maiden_name" not in tags and rr() < U["surname_change"]:
            new_last = self.rng.choices(self.surnames, weights=self.surname_w, k=1)[0]
            while new_last == last:
                new_last = self.rng.choices(self.surnames, weights=self.surname_w, k=1)[0]
            last = new_last
            tags.append("surname_change")
        if rr() < R["translit"]:
            if rr() < 0.5:
                first = self._translit(first)
            else:
                last = self._translit(last)
            tags.append("translit")
        if rr() < R["typo_first"]:
            first = self._typo(first)
            tags.append("typo_first")
        if rr() < R["typo_last"]:
            last = self._typo(last)
            tags.append("typo_last")
        if rr() < R["initial_first"]:
            first = first[0]
            tags.append("initial_first")
        elif self.unseen_noise and rr() < U["initial_only_first"]:
            first = f"{first[0]}."
            tags.append("initial_only_first")
        if rr() < R["swap_names"]:
            first, last = last, first
            tags.append("swap_names")
        dob: date | None = p.dob
        if rr() < R["swap_day_month"] and p.dob.day <= 12 and p.dob.day != p.dob.month:
            dob = date(p.dob.year, p.dob.day, p.dob.month)
            tags.append("swap_day_month")
        if rr() < R["dob_year_off"]:
            try:
                dob = dob.replace(year=dob.year + self.rng.choice([-1, 1]))
            except ValueError:  # 29 Feb
                dob = dob.replace(day=28, year=dob.year + 1)
            tags.append("dob_year_off")
        if rr() < R["missing_dob"]:
            dob = None
            tags.append("missing_dob")
        phone: str | None = p.phone
        if p.old_phone and rr() < R["old_phone"]:
            phone = p.old_phone
            tags.append("old_phone")
        if rr() < R["missing_phone"]:
            phone = None
            tags.append("missing_phone")
        gender: str | None = p.gender
        if rr() < R["missing_gender"]:
            gender = None
            tags.append("missing_gender")
        addr: Address | None = p.address
        if p.old_address and p.moved_on and rec_date < p.moved_on:
            addr = p.old_address
            tags.append("old_address")
        if addr is not None and rr() < R["address_abbrev"]:
            street = addr.street
            for k, v in ABBREV.items():
                street = street.replace(k, v)
            addr = Address(addr.house, street, addr.city, addr.state, addr.pincode)
            tags.append("address_abbrev")
        if self.unseen_noise and addr is not None and rr() < U["flat_added"]:
            prefix = self.rng.choice(["Flat", "Apt", "Unit"])
            unit = f"{self.rng.randint(1, 48)}{self.rng.choice(['', 'A', 'B', 'C'])}"
            house = f"{prefix} {unit}, {addr.house}"
            addr = Address(house, addr.street, addr.city, addr.state, addr.pincode)
            tags.append("flat_added")
        if rr() < R["missing_address"]:
            addr = None
            tags.append("missing_address")
        if self.unseen_noise and rr() < U["ocr_swap"]:
            first, last, phone, addr, swapped = self._apply_ocr_swap(first, last, phone, addr)
            if swapped:
                tags.append("ocr_swap")
        rid = f"{source[:3].upper()}-{n:07d}"
        row = FORMATTERS[source](self, rid, first, last, gender, dob, phone, addr, p, rec_date)
        return {
            "row": row,
            "source": source,
            "record_id": rid,
            "entity_id": p.entity_id,
            "household_id": p.household_id,
            "relation": p.relation,
            "noise": ",".join(tags),
        }


# ----- per-source formats ------------------------------------------------------------------
def _fmt_clinic(g, rid, first, last, gender, dob, phone, addr, p, rec_date):
    name = f"{first} {last}"
    if gender and g.rng.random() < 0.3:
        name = f"{g.rng.choice(TITLES[gender])} {name}"
    mobile = ""
    if phone:
        mobile = g.rng.choice([f"+91 {phone[:5]} {phone[5:]}", phone, f"+91-{phone}"])
    member = f"XXXXXXXX{p.member_id[-4:]}" if g.rng.random() < 0.4 else ""
    return {
        "clinic_patient_id": rid,
        "patient_name": name,
        "dob": dob.strftime("%d/%m/%Y") if dob else "",
        "sex": gender or "",
        "mobile": mobile,
        "address": f"{addr.line()}, {addr.city}, {addr.state} - {addr.pincode}" if addr else "",
        "insurance_ref": member,
        "visit_date": rec_date.isoformat(),
    }


def _fmt_lab(g, rid, first, last, gender, dob, phone, addr, p, rec_date):
    return {
        "lab_ref": rid,
        "first_name": first,
        "last_name": last,
        "birth_date": dob.isoformat() if dob else "",
        "gender": {"M": "Male", "F": "Female"}.get(gender or "", ""),
        "phone": f"{phone[:5]}-{phone[5:]}" if phone else "",
        "street": addr.line() if addr else "",
        "city": addr.city if addr else "",
        "pin": addr.pincode if addr else "",
        "sample_date": rec_date.isoformat(),
    }


def _fmt_pharmacy(g, rid, first, last, gender, dob, phone, addr, p, rec_date):
    return {
        "rx_customer_id": rid,
        "customer_name": f"{last.upper()}, {first.upper()}",
        "dob": dob.strftime("%m-%d-%y") if dob else "",
        "contact": f"0{phone}" if phone else "",
        "address": f"{addr.line()} {addr.city} {addr.pincode}" if addr else "",
        "member_ref": f"******{p.member_id[-6:]}",
        "gender": gender or "",
        "fill_date": rec_date.isoformat(),
    }


def _fmt_insurer(g, rid, first, last, gender, dob, phone, addr, p, rec_date):
    return {
        "claim_member_key": rid,
        "member_id": p.member_id,
        "given_name": first,
        "family_name": last,
        "date_of_birth": dob.isoformat() if dob else "",
        "gender": gender or "",
        "phone": f"+91{phone}" if phone else "",
        "address_line": addr.line() if addr else "",
        "city": addr.city if addr else "",
        "state": addr.state if addr else "",
        "postcode": addr.pincode if addr else "",
        "claim_date": rec_date.isoformat(),
    }


FORMATTERS = {
    "clinic": _fmt_clinic,
    "lab": _fmt_lab,
    "pharmacy": _fmt_pharmacy,
    "insurer": _fmt_insurer,
}


TRUTH_KEYS = ("record_id", "source", "entity_id", "household_id", "relation", "noise")
ID_COLS = {
    "clinic": "clinic_patient_id",
    "lab": "lab_ref",
    "pharmacy": "rx_customer_id",
    "insurer": "claim_member_key",
}


def _simulate(g: Generator, n_records: int):
    """Households and records until n_records exist. Returns rows, truth, people, households."""
    rows: dict[str, list[dict]] = {s: [] for s in SOURCES}
    truth: list[dict] = []
    people: list[Person] = []
    counter = [0]
    hh = 0
    while counter[0] < n_records:
        hh += 1
        for person in g.household(hh):
            people.append(person)
            for rec in g.records_for(person, counter):
                rows[rec["source"]].append(rec["row"])
                truth.append({k: rec[k] for k in TRUTH_KEYS})
    return rows, truth, people, hh


def _renumber(g: Generator, rows: dict, truth: list[dict], fmt) -> None:
    """Shuffle and renumber so record IDs and row order carry no hint of which records belong
    together (sequential IDs would leak the entity through ID proximity). fmt(old, n) -> id."""
    order = list(range(len(truth)))
    g.rng.shuffle(order)
    remap = {}
    for new_n, i in enumerate(order, start=1):
        old = truth[i]["record_id"]
        remap[old] = fmt(old, new_n)
    for t_row in truth:
        t_row["record_id"] = remap[t_row["record_id"]]
    for src, rs in rows.items():
        for r in rs:
            r[ID_COLS[src]] = remap[r[ID_COLS[src]]]
        rs.sort(key=lambda r, c=ID_COLS[src]: r[c])
    truth.sort(key=lambda r: r["record_id"])


def _write(rows: dict, truth: list[dict], raw: Path, truth_path: Path) -> pl.DataFrame:
    raw.mkdir(parents=True, exist_ok=True)
    for src, rs in rows.items():
        if not rs:
            continue
        with open(raw / f"{src}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
            w.writeheader()
            w.writerows(rs)
    t = pl.DataFrame(truth)
    t.write_parquet(truth_path)
    return t


def generate(n_records: int, seed: int, out_dir: Path, unseen_noise: bool = False) -> dict:
    g = Generator(seed, unseen_noise=unseen_noise)
    rows, truth, _people, hh = _simulate(g, n_records)
    _renumber(g, rows, truth, lambda old, n: f"{old[:3]}-{n:07d}")
    t = _write(rows, truth, out_dir / "raw", out_dir / "truth.parquet")
    return {
        "records": len(truth),
        "entities": t["entity_id"].n_unique(),
        "households": hh,
        **{f"records_{s}": len(r) for s, r in rows.items()},
    }


LATE_SEED_OFFSET = 7919  # late batch draws from its own random stream


def generate_late(
    n_records: int, seed: int, out_dir: Path, base_records: int, new_share: float = 0.25
) -> dict:
    """A late batch arriving after the main load (kickoff requirement).

    Rebuilds the exact same population as `generate` (same seed, same draws), then, from a
    separate random stream, writes n_records new records: (1 - new_share) of them for people
    in DEV households (so the late batch never touches the sealed test split) and the rest for
    brand-new households. Record dates are in 2026, after the main data. Writes
    data/late/raw/<source>.csv and data/late/truth.parquet; IDs look like LAB-L000123.
    """
    from prl.split import assign  # same household hash as the main split

    g = Generator(seed)
    _rows, _truth, people, hh = _simulate(g, base_records)
    g.rng = random.Random(seed + LATE_SEED_OFFSET)
    dev_people = [p for p in people if assign(seed, p.household_id) == "dev"]
    rows: dict[str, list[dict]] = {s: [] for s in SOURCES}
    truth: list[dict] = []
    counter = [9_000_000]
    n_existing = round(n_records * (1 - new_share))

    def add(p: Person) -> None:
        for rec in g.records_for(p, counter):
            row = rec["row"]
            for k in ("visit_date", "sample_date", "fill_date", "claim_date"):
                if k in row:
                    row[k] = date(2026, g.rng.randint(1, 11), g.rng.randint(1, 28)).isoformat()
            rows[rec["source"]].append(row)
            truth.append({k: rec[k] for k in TRUTH_KEYS})

    while len(truth) < n_existing:
        add(g.rng.choice(dev_people))
    while len(truth) < n_records:
        hh += 1
        for p in g.household(hh):
            p.household_id = f"HL{hh:06d}"
            p.entity_id = "L" + p.entity_id
            add(p)
    _renumber(g, rows, truth, lambda old, n: f"{old[:3]}-L{n:06d}")
    t = _write(rows, truth, out_dir / "late" / "raw", out_dir / "late" / "truth.parquet")
    t = t.with_columns(pl.col("entity_id").str.starts_with("L").alias("new_person"))
    return {
        "records": t.height,
        "for_existing_people": int((~t["new_person"]).sum()),
        "for_new_people": int(t["new_person"].sum()),
        **{f"records_{s}": len(r) for s, r in rows.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-records", type=int, default=settings.n_records)
    ap.add_argument("--seed", type=int, default=settings.seed)
    ap.add_argument("--out", type=Path, default=settings.data_dir)
    ap.add_argument(
        "--late-batch",
        type=int,
        metavar="N",
        help="instead of the main data, write a late batch of N records (data/late/)",
    )
    ap.add_argument(
        "--unseen-noise",
        action="store_true",
        help="inject unseen nicknames and out-of-distribution errors for robustness checks",
    )
    a = ap.parse_args()
    if a.late_batch:
        stats = generate_late(a.late_batch, a.seed, a.out, base_records=a.n_records)
    else:
        stats = generate(a.n_records, a.seed, a.out, unseen_noise=a.unseen_noise)
    print(stats)


if __name__ == "__main__":
    main()

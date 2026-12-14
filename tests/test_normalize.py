from datetime import date

from prl.adapters import clinic, parse_date, pharmacy
from prl.normalize import clean_address, clean_name, clean_phone, member_suffix


def test_clean_name_strips_titles_accents_and_punctuation():
    assert clean_name("Mr. Rāhul") == "rahul"
    assert clean_name("Smt. LAKSHMI") == "lakshmi"
    assert clean_name("  ") is None
    assert clean_name(None) is None


def test_clean_phone_keeps_last_ten_digits():
    assert clean_phone("+91 98765 43210") == "9876543210"
    assert clean_phone("09876543210") == "9876543210"
    assert clean_phone("98765-43210") == "9876543210"
    assert clean_phone("12345") is None


def test_address_abbreviations_expand():
    assert clean_address("H.No. 12, Sharma Rd") == "12 sharma road"
    assert clean_address("#5, Gupta Ngr") == "5 gupta nagar"


def test_member_suffix_from_full_or_masked():
    assert member_suffix("******123456") == "3456"
    assert member_suffix("614356427610") == "7610"
    assert member_suffix("XX") is None


def test_parse_date_formats_and_two_digit_pivot():
    assert parse_date("25/09/1946", "dmy") == "1946-09-25"
    assert parse_date("09-25-46", "mdy2") == "1946-09-25"
    assert parse_date("03-01-21", "mdy2") == "2021-03-01"
    assert parse_date("31/02/2001", "dmy") is None  # impossible date -> missing, not a crash
    assert parse_date("", "iso") is None


def test_source_adapters_map_to_common_schema():
    c = clinic(
        {
            "clinic_patient_id": "CLI-1",
            "patient_name": "Mrs. Amaira Chaudry",
            "dob": "25/09/1946",
            "sex": "F",
            "mobile": "+91 66469 36664",
            "address": "H.No. 145, Raj Marg, Kamarhati, Tripura - 819177",
            "insurance_ref": "XXXXXXXX6100",
            "visit_date": "2023-01-31",
        }
    )
    assert c["last_name"] == "Chaudry" and c["dob"] == "1946-09-25"
    assert c["pincode"] == "819177" and c["city"] == "Kamarhati"
    p = pharmacy(
        {
            "rx_customer_id": "PHA-1",
            "customer_name": "CHAUDRY, AMAIRA",
            "dob": "09-25-46",
            "contact": "06646936664",
            "address": "x 819177",
            "member_ref": "******056100",
            "gender": "F",
            "fill_date": "2015-09-07",
        }
    )
    assert (p["first_name"], p["last_name"]) == ("AMAIRA", "CHAUDRY")


def test_normalize_record_nickname_and_metaphone(make_rec):
    r = make_rec("a", "Venky", "Iyer")
    assert r["first_canon"] == "venkatesh"
    assert r["first_meta"] and r["last_meta"]
    assert r["dob"] == date(1990, 5, 17) and r["birth_year"] == 1990

import pytest

from prl.normalize import normalize_record


def rec(
    rid,
    first,
    last,
    dob="1990-05-17",
    gender="M",
    phone="9876543210",
    address="H.No. 12, Sharma Road",
    pincode="560001",
    member=None,
    source="lab",
):
    return normalize_record(
        {
            "record_id": rid,
            "source": source,
            "first_name": first,
            "last_name": last,
            "dob": dob,
            "gender": gender,
            "phone": phone,
            "address": address,
            "city": None,
            "pincode": pincode,
            "member_id": member,
            "record_date": "2020-01-01",
        }
    )


@pytest.fixture
def make_rec():
    return rec

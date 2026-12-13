"""PII masking: the Ukrainian rules (phone, ІПН), the checksums that keep amounts and ids alone, the round trip."""

import json

import pytest

from hr_compass.shared.paths import ROOT
from hr_compass.shared.pii import (
    PiiVault,
    StreamUnmasker,
    contains_pii,
    iban_ok,
    luhn_ok,
    mask_data,
    mask_text,
    redact_data,
    redact_messages,
    redact_text,
    taxid_ok,
)

TAXID = "3012345670"                      # a valid check digit
TAXID_BAD = "3012345671"
CARD = "4111 1111 1111 1111"              # passes Luhn
IBAN = "UA213223130000026007233566001"    # passes mod-97


@pytest.mark.parametrize("phone", ["+380671234567", "+380 67 123 45 67", "+38 (067) 123-45-67", "380671234567",
                                   "067 123 45 67", "(067) 123-45-67", "0671234567", "067.123.45.67"])
def test_ukrainian_phone_in_any_spelling(phone):
    assert mask_text(f"мій номер {phone}, дякую") == "мій номер <PHONE_1>, дякую"


@pytest.mark.parametrize("phone", ["+506 8888 8888", "+1 (555) 123-4567", "(555) 123-4567", "555-123-4567"])
def test_foreign_phones(phone):
    assert "<PHONE_1>" in mask_text(f"call {phone}")


def test_taxid_with_a_valid_check_digit_is_masked():
    assert taxid_ok(TAXID) and not taxid_ok(TAXID_BAD)
    assert mask_text(f"номер {TAXID} у заяві") == "номер <TAXID_1> у заяві"


def test_an_invalid_taxid_is_masked_only_after_a_word_like_ipn():
    assert mask_text(f"ІПН: {TAXID_BAD}") == "ІПН: <TAXID_1>"
    assert mask_text(f"мой ИНН {TAXID_BAD}") == "мой ИНН <TAXID_1>"
    assert mask_text(f"рахунок {TAXID_BAD}") == f"рахунок {TAXID_BAD}"


def test_email_card_iban():
    assert luhn_ok("4111111111111111") and iban_ok(IBAN)
    masked = mask_text(f"пишіть на Olena.K+hr@mail.example.com, картка {CARD}, рахунок {IBAN}")
    assert masked == "пишіть на <EMAIL_1>, картка <CARD_1>, рахунок <IBAN_1>"


@pytest.mark.parametrize("text", [
    "Замовлення UA-10277, сума 18999 грн", "дата 2026-12-13, з 09:00 до 18:00", "працівник UA-001 і CR-002",
    "відпустка 24 дні, 1 500 USD на рік", "бюджет 1234567890 грн",       # 10 digits, a bad check digit, no ІПН word
    "4111 1111 1111 1112",                                               # fails Luhn
    "UA213223130000026007233566002",                                     # fails mod-97
    "Martin 3012345671",                                                 # "tin" inside a word is not "TIN"
])
def test_amounts_dates_ids_stay(text):
    assert mask_text(text) == text


def test_the_same_value_gets_one_placeholder_and_comes_back_as_first_seen():
    vault = PiiVault()
    masked = vault.mask("+380 67 123 45 67 або 0671234567, а ще 0501112233")
    assert masked == "<PHONE_1> або <PHONE_1>, а ще <PHONE_2>"
    assert vault.unmask("Подзвоніть на <PHONE_1> чи <PHONE_2>; <TAXID_9> лишається") == \
        "Подзвоніть на +380 67 123 45 67 чи 0501112233; <TAXID_9> лишається"
    assert vault.found == {"PHONE": 2}


def test_mask_messages_masks_a_copy_including_tool_arguments():
    messages = [{"role": "user", "content": f"ІПН {TAXID}"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "1", "type": "function", "function": {"name": "remember",
                                                                 "arguments": '{"value": "+380671234567"}'}}]},
                {"role": "user", "content": [{"type": "text", "text": "моя пошта a.b@example.com"}]}]
    vault = PiiVault()
    out = vault.mask_messages(messages)
    assert out[0]["content"] == "ІПН <TAXID_1>"
    assert out[1]["tool_calls"][0]["function"]["arguments"] == '{"value": "<PHONE_1>"}'
    assert out[2]["content"][0]["text"] == "моя пошта <EMAIL_1>"
    assert messages[0]["content"] == f"ІПН {TAXID}"            # the original is untouched
    assert vault.unmask(out[1]["tool_calls"][0]["function"]["arguments"]) == '{"value": "+380671234567"}'


def test_mask_data_walks_a_trace_and_survives_json():
    trace = {"question": f"ІПН {TAXID}", "steps": [{"content": f"ваш ІПН {TAXID}", "tokens": 5}], "usd": 0.1,
             "tool_calls": ({"result": "+380671234567"},)}
    masked = mask_data(trace)
    dumped = json.dumps(masked, ensure_ascii=False)
    assert TAXID not in dumped and "671234567" not in dumped
    assert masked["question"] == masked["steps"][0]["content"].replace("ваш ", "") == "ІПН <TAXID_1>"
    assert masked["usd"] == 0.1 and masked["tool_calls"][0]["result"] == "<PHONE_1>"


def test_streamed_pieces_of_a_placeholder_come_back_whole():
    vault = PiiVault()
    vault.mask("+380671234567")
    unmasker = StreamUnmasker(vault)
    shown = [unmasker.feed(p) for p in ("Ваш номер <PH", "ONE_", "1>, а", " x < y")] + [unmasker.flush()]
    assert "".join(shown) == "Ваш номер +380671234567, а x < y"
    assert shown[1] == ""                                # held until its ">"


def test_empty_and_none_like_values():
    assert mask_text("") == "" and PiiVault().unmask("") == ""
    assert redact_text("") == "" and not contains_pii("")


def test_redaction_keeps_the_kind_and_drops_the_value_and_its_number():
    text = f"ІПН {TAXID}, телефони +380 67 123 45 67 і 0501112233, пошта a.b@example.com; <PHONE_7> з моделі"
    assert redact_text(text) == "ІПН <TAXID>, телефони <PHONE> і <PHONE>, пошта <EMAIL>; <PHONE> з моделі"
    assert contains_pii(text) and not contains_pii("24 дні відпустки, UA-001, 2026-12-13")


def test_redact_messages_and_data_leave_roles_ids_and_numbers_alone():
    messages = [{"role": "user", "content": f"ІПН {TAXID}"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_1234567890", "type": "function",
                     "function": {"name": "remember", "arguments": '{"value": "+380671234567"}'}}]}]
    out = redact_messages(messages)
    assert out[0] == {"role": "user", "content": "ІПН <TAXID>"}
    assert out[1]["tool_calls"][0]["id"] == "call_1234567890"
    assert out[1]["tool_calls"][0]["function"]["arguments"] == '{"value": "<PHONE>"}'
    assert redact_data({"answer": f"ІПН {TAXID}", "cached": False, "n": 3}) == \
        {"answer": "ІПН <TAXID>", "cached": False, "n": 3}


def test_no_chunk_id_of_the_corpus_is_mistaken_for_personal_data():
    """Answers cite chunk ids ("...-071126-120916.pdf#0"); a stored answer must keep them whole."""
    chunks = ROOT / "data" / "data_clean" / "chunks.jsonl"
    ids = [json.loads(line)["chunk_id"] for line in chunks.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert ids and [i for i in ids if redact_text(f"[{i}]") != f"[{i}]"] == []

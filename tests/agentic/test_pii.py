"""PII of a question never reaches the model, the logs or a trace file: only masks there. The employee still gets
the real values back, and a tool gets them in its arguments."""

from __future__ import annotations

import json
import logging

from hr_compass.agentic.memory import MemoryStore
from hr_compass.shared.logging import configure_logging, context_filter, remove_handlers
from hr_compass.shared.pii import mask_data
from tests.agentic.test_agent import make_agent
from tests.agents.scripted import ScriptedLLM, answer, call, calls

TAXID = "3012345670"                                   # a valid check digit
PHONE = "+380 67 123 45 67"
RAW = (TAXID, "67 123 45 67", "671234567")
QUESTION = f"Мій ІПН {TAXID}, телефон {PHONE}. Скільки днів відпустки?"


def raw_in(text: str) -> list[str]:
    return [v for v in RAW if v in text]


def vacation_llm(reply="Записала ваш номер <PHONE_1>. 24 календарні дні [UA/vacation.pdf#0]."):
    return ScriptedLLM([calls(call("search_docs", {"query": "paid vacation days per year"})), answer(reply)])


def test_the_model_sees_only_masks_and_the_employee_gets_the_values_back():
    llm = vacation_llm()

    trace = make_agent(llm).turn(QUESTION, history := [])

    sent = json.dumps([a["messages"] for a in llm.asked], ensure_ascii=False)
    assert raw_in(sent) == [] and "<TAXID_1>" in sent and "<PHONE_1>" in sent
    assert trace["answer"] == f"Записала ваш номер {PHONE}. 24 календарні дні [UA/vacation.pdf#0]."
    assert trace["pii"] == {"TAXID": 1, "PHONE": 1}
    assert history[0]["content"] == QUESTION            # the conversation keeps what the employee typed (decision)


def test_a_tool_gets_the_real_value_the_model_passed_as_a_placeholder():
    """`remember` refuses a phone number; it can only see one if the placeholder came back as the real value (a bare
    "<PHONE_1>" holds no PII and would have been saved)."""
    store = MemoryStore()
    llm = ScriptedLLM([calls(call("remember", {"key": "preference", "value": "дзвонити на <PHONE_1>"})),
                       answer("Номер не зберігаю: контакти є у вашому HR-записі.")])

    trace = make_agent(llm, store=store).turn(f"Запам'ятай: дзвонити мені на {PHONE}.", [])

    assert trace["tool_calls"][0]["status"] == "error"
    assert "phone numbers" in json.dumps(trace["tool_calls"][0], ensure_ascii=False)
    assert store.profile("UA-001") == {} and PHONE not in json.dumps(store.data, ensure_ascii=False)
    assert raw_in(json.dumps(llm.asked, ensure_ascii=False, default=str)) == []


def test_the_log_file_and_the_trace_file_hold_only_masks(tmp_path, caplog):
    log_file = tmp_path / "agentic.log"
    configure_logging("agentic", log_file=log_file, file_level=logging.DEBUG)
    caplog.handler.addFilter(context_filter())
    try:
        with caplog.at_level(logging.DEBUG, logger="hr_compass"):
            trace = make_agent(vacation_llm()).turn(QUESTION, [])
    finally:
        remove_handlers()

    logged = log_file.read_text(encoding="utf-8")
    assert "turn question=" in logged                   # the DEBUG line with the question and the answer is there
    assert raw_in(logged) == [] and "<TAXID_1>" in logged and "<PHONE_1>" in logged
    assert raw_in(caplog.text) == []
    # what an eval writes for a trace (agentic/tasks.py, agentic/evaluate.py)
    written = json.dumps(mask_data(trace), ensure_ascii=False, default=str)
    assert raw_in(written) == [] and "<TAXID_1>" in written


def test_a_log_record_whose_masking_fails_is_still_written(monkeypatch, caplog):
    import hr_compass.shared.logging as log_module

    def broken(text):
        raise RuntimeError("bad mask")
    monkeypatch.setattr(log_module, "mask_text", broken)
    caplog.handler.addFilter(context_filter())
    with caplog.at_level(logging.INFO, logger="hr_compass"):
        logging.getLogger("hr_compass.test").info("ІПН %s", TAXID)

    assert [r.getMessage() for r in caplog.records] == ["[masking failed]"]

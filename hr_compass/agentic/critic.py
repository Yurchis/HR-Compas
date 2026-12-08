"""The critic: a code check of the answer before the employee sees it. No second model.

    1. every [chunk id] in the answer was shown to the model in this turn (search_docs or read_document)
    2. an answer after a search with relevant results cites at least one chunk, unless it says it found nothing
       (a rule without its source is not an HR answer)
    3. no number >= 10 that no tool, message or memory gave (loop.unverified_numbers): computed in the head

A verdict goes back to the model as a system message for one more try; the second answer goes out either way and
the trace keeps what the critic said. The verdict names every problem at once: in the first run of v5 (eval f05) it
stopped at a citation remark, and a total computed in the head (396) went out unremarked.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from hr_compass.agents.loop import NOT_FOUND, norm, unverified_numbers

# [ai_course/UA/HR-Paid Vacation-071126.pdf#0] or [a.pdf#1, b.pdf#2]; ids hold spaces, &, parentheses
_BRACKET = re.compile(r"\[([^\[\]]*#\d+[^\[\]]*)\]")
_ID = re.compile(r"[^,;\[\]]+?#\d+")
_LABEL = re.compile(r"^(chunk[ _]?id|chunk|source|джерело|источник)\s*:\s*", re.IGNORECASE)   # [chunk_id: a.pdf#2]
_DOC_ID = re.compile(r"\[[^\[\]]*\b[0-9a-f]{12}\b[^\[\]]*\]")                                     # [57087e43b037]


def cited_ids(answer: str) -> list[str]:
    out: list[str] = []
    for inner in _BRACKET.findall(answer):
        out += [_LABEL.sub("", m.strip()) for m in _ID.findall(inner)]
    return list(dict.fromkeys(out))


def critic(answer: str, retrieved: Iterable[str], searched: bool, sources: list[str] | None = None) -> str | None:
    """None if the answer may go out, otherwise what to fix (short instructions for the model, every problem)."""
    retrieved = set(retrieved)
    cited = cited_ids(answer)
    unknown = [c for c in cited if c not in retrieved]
    remarks: list[str] = []
    if unknown:
        remarks.append(f"The answer cites {', '.join(unknown[:3])}, which was not in the search results of this "
                       "turn. Cite only chunk ids you were shown, or search for the source first.")
    elif searched and retrieved and not cited and not any(m in norm(answer) for m in NOT_FOUND):
        example = sorted(retrieved)[0]
        hint = (" A 12-character doc_id is a document, not a source: cite the chunk_id of the result"
                if _DOC_ID.search(answer) else " Cite the chunk_id of the result")
        remarks.append("The answer gives no source. Add the chunk id of every company rule you used in square "
                       f"brackets, or say the documents do not contain it.{hint}, for example [{example}].")
    if sources is not None and (numbers := unverified_numbers(_BRACKET.sub("", answer), sources)):
        remarks.append(f"The numbers {', '.join(numbers[:4])} come from no tool result, message or memory. Compute "
                       "them with calculate / days_between / business_days, or remove them; if that tool failed, "
                       "say the number could not be checked instead of giving it.")
    return " ".join(remarks) or None

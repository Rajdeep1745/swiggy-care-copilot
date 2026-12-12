"""D4: fixed prescribed questions, keyword baseline and measured retrieval tables."""

import re
from typing import Any

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.embeddings import encode_texts
from src.policy_chunks import overlapping_policies, section_chunks, read_handbook
from src.rag import rank_vector, validate_store

QUESTIONS = (
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
)

# Explanations refer to vocabulary in the supplied question/handbook, never scores.
VOCABULARY_GAPS = (
    "reached after an hour / wait versus late delivery, ETA and compensation",
    "bank account / cancelling versus original payment method and refund timelines",
    "forgot / raita versus missing item and replacement",
    "stone cold / soggy versus food-quality complaints",
    "debited / did not go through versus deducted / not confirmed",
    "rupee / pay by cash versus INR / Cash on Delivery",
    "changed my mind versus order cancellation",
    "two coupons together versus one promo code / not combinable",
    "new SIM versus registered mobile number and account settings",
    "freezes / cart versus freezing / app problems",
    "small orders / fee versus free delivery above 199 INR",
    "nobody solved / three days versus unresolved for 48 hours / escalation",
)


def keyword_tokens(text: str) -> set[str]:
    """Unique lowercase ASCII word/number tokens, no stemming, English stops removed."""
    return set(re.findall(r"[a-z0-9]+", text.lower())) - ENGLISH_STOP_WORDS


def keyword_retrieve(
    query: str, chunks: list[dict[str, Any]], k: int = 3
) -> list[dict[str, Any]]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a nonempty string")
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    tokens = keyword_tokens(query)
    results = [
        {**chunk, "score": len(tokens & keyword_tokens(chunk["text"]))}
        for chunk in chunks
    ]
    return sorted(results, key=lambda chunk: (-chunk["score"], chunk["id"]))[:k]


def evaluate_retrieval(
    section_store: dict[str, Any], fixed_store: dict[str, Any]
) -> dict[str, Any]:
    """Measure both semantic methods and keyword sections on all twelve labels."""
    source = read_handbook()
    for store in (section_store, fixed_store):
        validate_store(store, source=source)
    if section_store["revision"] != fixed_store["revision"]:
        raise ValueError("Retrieval methods must use the same embedding revision")
    sections = section_chunks(source)
    queries = encode_texts(
        [question for question, _ in QUESTIONS], revision=section_store["revision"]
    )
    rows, analyses = [], []
    methods = ("semantic_section", "semantic_fixed", "keyword_section")
    totals = {method: {"hit1": 0, "hit3": 0} for method in methods}
    for index, ((question, expected), vector) in enumerate(
        zip(QUESTIONS, queries, strict=True)
    ):
        rankings = {
            "semantic_section": rank_vector(vector, section_store),
            "semantic_fixed": rank_vector(vector, fixed_store),
            "keyword_section": keyword_retrieve(question, sections),
        }
        row: dict[str, Any] = {
            "number": index + 1,
            "question": question,
            "expected": expected,
        }
        for method, results in rankings.items():
            matched = [
                (
                    expected in overlapping_policies(result, sections)
                    if method == "semantic_fixed"
                    else result["id"] == expected
                )
                for result in results
            ]
            top = results[0]
            row[f"{method}_top1"] = top["id"]
            row[f"{method}_policies"] = ", ".join(overlapping_policies(top, sections))
            row[f"{method}_score"] = top["score"]
            row[f"{method}_hit1"] = matched[0]
            row[f"{method}_hit3"] = any(matched)
            row[f"{method}_top3"] = [result["id"] for result in results]
            totals[method]["hit1"] += int(matched[0])
            totals[method]["hit3"] += int(any(matched))
        for method in methods[:2]:
            for rank in (1, 3):
                if not row[f"keyword_section_hit{rank}"] and row[f"{method}_hit{rank}"]:
                    analyses.append(
                        {
                            "number": index + 1,
                            "method": method,
                            "rank": rank,
                            "kind": "vocabulary gap",
                            "explanation": VOCABULARY_GAPS[index],
                        }
                    )
                if not row[f"{method}_hit{rank}"]:
                    retrieved = rankings[method][0]
                    reason = (
                        "A 200-character boundary loses policy context; topical overlap favours "
                        if method == "semantic_fixed"
                        else "Shared care/order vocabulary or indirect wording favours "
                    )
                    analyses.append(
                        {
                            "number": index + 1,
                            "method": method,
                            "rank": rank,
                            "kind": "likely semantic failure cause",
                            "explanation": reason
                            + retrieved["id"]
                            + " over "
                            + expected
                            + "; this is an interpretation, not a causal test.",
                        }
                    )
        rows.append(row)
    summary = [
        {
            "method": method,
            "questions": len(QUESTIONS),
            "hit1_count": total["hit1"],
            "hit1_percent": 100 * total["hit1"] / len(QUESTIONS),
            "hit3_count": total["hit3"],
            "hit3_percent": 100 * total["hit3"] / len(QUESTIONS),
        }
        for method, total in totals.items()
    ]
    return {"summary": summary, "questions": rows, "analysis": analyses}

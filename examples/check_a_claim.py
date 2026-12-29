"""Check individual claims against evidence with the lexical verifier.

Run from the repository root, no installation or API key needed:

    PYTHONPATH=src python examples/check_a_claim.py

Each claim below is verified against the same evidence chunk. Watch how
word coverage alone would accept the signed-number claim, while the
number hard check rejects it: -5 is not 5.
"""

from citation_verified_rag_api import Chunk, LexicalClaimVerifier

EVIDENCE = Chunk(
    id="weather::chunk-000",
    document_id="weather",
    title="Valley weather station",
    text=(
        "The night temperature fell to 5 degrees in the valley. "
        "Daytime temperatures stayed between 12-18 degrees all week."
    ),
    start_offset=0,
    end_offset=112,
    index=0,
)

CLAIMS = [
    "The night temperature fell to 5 degrees in the valley.",
    "The night temperature fell to -5 degrees in the valley.",
    "Daytime temperatures stayed between 12-18 degrees.",
    "The valley recorded heavy snowfall during the night.",
]


def main() -> None:
    verifier = LexicalClaimVerifier()
    for claim in CLAIMS:
        result = verifier.verify(claim, [EVIDENCE])
        verdict = "supported" if result.supported else "unsupported"
        print(f"{verdict:11s} score={result.score:.2f}  {claim}")
        for reason in result.reasons:
            print(f"            reason: {reason}")


if __name__ == "__main__":
    main()

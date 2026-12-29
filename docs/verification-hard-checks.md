# Verification hard checks: numbers and negation

Coverage scoring is forgiving by design: a paraphrase that keeps most
content words scores well. Two checks are deliberately not forgiving,
because they catch the errors that do the most damage in a cited answer
while being cheap to check exactly.

## Numbers must match exactly

Every number in a claim must appear in the cited evidence after
normalisation, or the claim is capped at `NUMBER_MISMATCH_CAP` (0.2) and
classified unsupported regardless of word coverage. Normalisation only
removes thousands separators (`3,180` and `3180` are the same number) and
folds the Unicode minus sign (U+2212, common in copied text) to `-`.

The sign is part of the number. A claim that a temperature fell to
`-5 degrees` is not supported by evidence saying `5 degrees`, and a
change of `-3.5%` is not a change of `3.5%`. A dash between two numbers
is a range, not a sign: `5-10 degrees` yields the two positive numbers
`5` and `10`, so range claims still verify against range evidence.

What this does not do: unit conversion (`3.18 km` versus `3180 m`),
rounding (`about 3,200` versus `3,180`), or spelled-out numbers
(`nineteen seventy-six`). Those claims fail the number check or skip it
entirely, which is the safe direction for a verifier, but it means
answers that restate figures in different units will be dropped or
flagged under the drop/flag policies. If your corpus mixes units,
normalise units at ingestion time rather than relaxing this check.

## Negation must agree with the best evidence sentence

If a claim is negated ("the dam does not store floodwater") and the
evidence sentence sharing the most content words with it is not, or the
reverse, the score is capped at `NEGATION_MISMATCH_CAP` (0.4). The cap
is higher than the number cap because negation detection is lexical:
words such as `without`, `fails`, and `unable` count as negation, so an
occasional false alarm is expected. A capped claim is still unsupported
at the default 0.6 threshold; the higher cap only matters if you lower
the threshold, in which case number mismatches stay rejected while
negation flips become borderline instead of impossible.

## Reading a rejection

`VerificationResult.reasons` names the check that fired, and
`missing_numbers` lists the exact claim numbers absent from the
evidence, sign included. When a true claim is rejected, check in this
order: the cited chunk actually contains the figure, the figure uses
the same sign, unit, and precision as the claim, and only then consider
whether coverage or negation is the real cause. See
`examples/check_a_claim.py` for a runnable demonstration.

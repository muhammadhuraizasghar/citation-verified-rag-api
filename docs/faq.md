# Frequently asked questions

## Why verify citations instead of trusting the model to cite?

A model can produce plausible-looking citations that do not support, or do not even contain, the claim attached to them. Verification checks each cited source against the claim, so an unsupported statement is caught before it reaches the user.

## What happens when no source supports an answer?

The correct behavior is to say the available sources do not answer the question, rather than filling the gap from general knowledge while keeping the citations. An honest no-answer preserves trust in the answers that are given.

## How should chunk size be chosen?

Chunks must be large enough to contain a complete claim with its qualifiers, but small enough that retrieval is precise and citations point at the relevant passage. If citations routinely include irrelevant text, chunks are too large; if claims lose their context, they are too small.

## How do I evaluate answer quality?

Measure citation precision (does each citation support its claim), citation recall (are claims that need support cited), and answer correctness separately. A single blended score hides whether failures come from retrieval, generation, or citation attachment.

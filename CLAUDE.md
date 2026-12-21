# ecdlp-lab

An educational repository that builds elliptic curve cryptography from first
principles, one lesson per module. Code is written to be read by someone
learning the math, so explanations are part of the deliverable.

## Review guidelines

- Docstrings and comments are reviewed like code. A mathematically wrong,
  incomplete or overstated claim is a finding, even when the code is correct.
  Examples: a proof that shows only one direction, "always" where "can" is
  true, a cost or performance number with no basis.
- Every claim the code relies on should be checked by a test where a test can
  check it. Flag tests that would still pass if the behavior they name were
  broken.
- Attack modules run only at toy sizes or against keys the tests generate
  themselves. Never against real keys, real addresses or on-chain data.
- Pure Python 3.10+, no runtime dependencies. Tests run with `pytest` from
  the repository root.
- Everything in the repository is in English.

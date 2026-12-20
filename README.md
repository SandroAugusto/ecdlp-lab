# ecdlp-lab

Elliptic curve cryptography built from first principles, one concept at a time.
The later lessons cover the classic attacks studied in cryptography courses
(nonce reuse on self-generated keys, generic discrete-log algorithms, a
state-level simulation of Shor's algorithm), run at toy sizes, and show which
of them scale to 256 bits, which do not, and why.

Every module is written to be read. The math is explained where it is used,
and the claims the code relies on are checked by tests wherever a test can
check them.

## Roadmap

| # | Topic | Module |
|---|-------|--------|
| 1 | Modular arithmetic and finite fields | `ecdlp/field.py` |
| 2 | Groups: order, generators, subgroups | |
| 3 | The discrete log problem in the multiplicative group mod p | |
| 4 | Elliptic curves over finite fields: point addition | |
| 5 | Scalar multiplication (double-and-add) | |
| 6 | secp256k1 | |
| 7 | ECDSA | |
| 8 | Nonce-reuse attack on ECDSA | |
| 9 | Pollard's rho and the cost of a 256-bit discrete log | |
| 10 | Shor's algorithm for the ECDLP (state-vector simulation) | |

## Running

```bash
python -m pip install pytest
pytest
```

Pure Python 3.10+, no dependencies outside the test runner.

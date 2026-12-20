"""Lesson 1: modular arithmetic and finite fields.

Everything an elliptic curve does reduces to four operations on integers
modulo a prime p: addition, subtraction, multiplication and division.
The first three are ordinary integer operations followed by a reduction
(`% p`). Division is the interesting one: there is no division mod p,
only multiplication by an inverse.

The inverse of a mod n is the number b such that (a * b) % n == 1.

    mod 7:  3 * 5 = 15 = 2*7 + 1   ->  inverse of 3 is 5
    mod 8:  2 * b is always even, and an even number is never 1 mod 8
            ->  2 has no inverse

The general rule: a has an inverse mod n if and only if gcd(a, n) == 1.
When n is prime, every a in 1..n-1 satisfies that, so every nonzero element
is invertible. A set where you can add, subtract, multiply and divide
(by anything nonzero) is called a field. Integers mod a prime p form the
finite field F_p. Bitcoin's curve lives over F_p with p close to 2**256.
"""

from __future__ import annotations


def egcd(a: int, b: int) -> tuple[int, int, int]:
    """Extended Euclidean algorithm.

    Returns (g, x, y) such that a*x + b*y == g == gcd(a, b).

    Plain Euclid computes gcd(a, b) by repeatedly replacing the pair
    (a, b) with (b, a mod b) until the second value is 0. It works because
    any common divisor of a and b also divides a - q*b, so the set of
    common divisors never changes, and the remainders shrink until one is 0.

    The extended version also tracks how each remainder is written as a
    combination a*x + b*y. The loop keeps two invariants:

        old_r == a*old_x + b*old_y
        r     == a*x     + b*y

    Both hold at the start (a = a*1 + b*0, b = a*0 + b*1). Each step
    computes new_r = old_r - q*r, and because both sides are linear,
    the same q applied to the coefficients keeps the invariant true.
    When r reaches 0, old_r is the gcd, and old_x, old_y are its
    coefficients.

    Cost: O(log min(a, b)) iterations. The remainders shrink at least as
    fast as Fibonacci numbers grow backwards (Lame's theorem), so a 256-bit
    input takes a few hundred steps at most.
    """
    old_r, r = a, b
    old_x, x = 1, 0
    old_y, y = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_x, x = x, old_x - q * x
        old_y, y = y, old_y - q * y
    return old_r, old_x, old_y


def inv_mod(a: int, n: int) -> int:
    """Inverse of a modulo n, via the extended Euclidean algorithm.

    If gcd(a, n) == 1, egcd gives a*x + n*y == 1. Reducing both sides mod n,
    the n*y term vanishes, leaving a*x == 1 (mod n): x is the inverse.

    Raises ValueError when the inverse does not exist (gcd(a, n) != 1).

    Why not Fermat's little theorem, a**(p-2) % p?
    - Fermat only holds when the modulus is prime. With a composite modulus
      it does not raise; it silently returns a wrong answer. egcd works for
      any modulus and detects non-invertibility on its own.
    - egcd is also cheaper in plain Python: a few hundred divisions versus
      about 256 squarings plus multiplications of 256-bit numbers.
    Production crypto libraries weigh a third factor that this lab ignores:
    timing. The number of loop iterations here depends on the input, and in
    a signing routine that can leak bits of a secret. Fermat with a fixed
    exponent runs the same sequence of operations for every input, which is
    why constant-time libraries have historically used it, or constant-time
    gcd variants such as Bernstein-Yang "safegcd".
    """
    if n <= 1:
        raise ValueError("modulus must be greater than 1")
    g, x, _ = egcd(a % n, n)
    if g != 1:
        raise ValueError(f"{a} has no inverse mod {n} (gcd = {g})")
    return x % n


class FieldElement:
    """An element of the finite field F_p.

    Wrapping integers in a class lets later lessons write curve formulas
    as plain math, e.g. `(y2 - y1) / (x2 - x1)`, while every operation is
    reduced mod p behind the scenes.

    The modulus p is assumed to be prime and is not checked: primality
    testing is a separate topic. With a composite p, division by a
    non-invertible element raises ValueError through inv_mod.
    """

    __slots__ = ("value", "p")

    def __init__(self, value: int, p: int):
        if p <= 1:
            raise ValueError("modulus must be greater than 1")
        self.value = value % p
        self.p = p

    def _check(self, other: FieldElement) -> None:
        # Adding an element of F_7 to an element of F_11 is meaningless.
        if not isinstance(other, FieldElement) or other.p != self.p:
            raise TypeError("operands must be elements of the same field")

    def __add__(self, other: FieldElement) -> FieldElement:
        self._check(other)
        return FieldElement(self.value + other.value, self.p)

    def __sub__(self, other: FieldElement) -> FieldElement:
        self._check(other)
        return FieldElement(self.value - other.value, self.p)

    def __mul__(self, other: FieldElement) -> FieldElement:
        self._check(other)
        return FieldElement(self.value * other.value, self.p)

    def __truediv__(self, other: FieldElement) -> FieldElement:
        # a / b is defined as a * b^-1.
        self._check(other)
        if other.value == 0:
            raise ZeroDivisionError("division by zero in F_p")
        return FieldElement(self.value * inv_mod(other.value, self.p), self.p)

    def __neg__(self) -> FieldElement:
        return FieldElement(-self.value, self.p)

    def __pow__(self, exponent: int) -> FieldElement:
        # Python's three-argument pow does square-and-multiply internally:
        # O(log exponent) multiplications instead of exponent - 1 of them.
        # Lesson 5 implements the same idea by hand for curve points.
        # A negative exponent means a power of the inverse: a^-k = (a^-1)^k.
        if exponent < 0:
            if self.value == 0:
                raise ZeroDivisionError("zero has no inverse")
            base = inv_mod(self.value, self.p)
            return FieldElement(pow(base, -exponent, self.p), self.p)
        return FieldElement(pow(self.value, exponent, self.p), self.p)

    def inverse(self) -> FieldElement:
        return self ** -1

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FieldElement):
            return NotImplemented
        return self.value == other.value and self.p == other.p

    def __hash__(self) -> int:
        return hash((self.value, self.p))

    def __repr__(self) -> str:
        return f"FieldElement({self.value}, {self.p})"

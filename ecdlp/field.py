"""Lesson 1: modular arithmetic and finite fields.

Everything an elliptic curve over a prime field does reduces to four
operations on integers modulo a prime p: addition, subtraction,
multiplication and division. The first three are ordinary integer
operations followed by a reduction (`% p`). Division is the interesting
one: there is no division mod p, only multiplication by an inverse.

The inverse of a mod n is the number b such that (a * b) % n == 1.

    mod 7:  3 * 5 = 15 = 2*7 + 1   ->  inverse of 3 is 5
    mod 8:  2 * b is always even, and an even number is never 1 mod 8
            ->  2 has no inverse

The general rule: a has an inverse mod n if and only if gcd(a, n) == 1.
When n is prime, every a in 1..n-1 satisfies that, so every nonzero element
is invertible.

A field is a set with addition and multiplication where both operations are
associative and commutative, multiplication distributes over addition,
there are identities 0 and 1 with 0 != 1, every element has an additive
inverse, and every nonzero element has a multiplicative inverse. Integers
mod a prime p satisfy all of that: they form the finite field F_p.

The 0 != 1 condition is not a formality. Without it, the one-element set
{0} would qualify, since "every nonzero element has an inverse" is vacuously
true when there are no nonzero elements. That set is the integers mod 1,
which is why a modulus must be greater than 1. Bitcoin's curve lives
over F_p with p close to 2**256.
"""

from __future__ import annotations


def _require_int(name: str, value: object) -> None:
    # bool is a subclass of int in Python, so it has to be excluded by hand.
    # Accepting floats would silently lose precision on large values
    # (float(2**200 + 1) == float(2**200)) and produce results outside F_p.
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")


def egcd(a: int, b: int) -> tuple[int, int, int]:
    """Extended Euclidean algorithm.

    Returns (g, x, y) such that a*x + b*y == g == gcd(a, b), with g >= 0.

    Plain Euclid computes gcd(a, b) by repeatedly replacing the pair
    (a, b) with (b, a mod b) until the second value is 0. It works because
    the pairs (a, b) and (b, a - q*b) have exactly the same common divisors:
    anything that divides a and b also divides a - q*b, and anything that
    divides b and a - q*b also divides a = (a - q*b) + q*b. The set of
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

    With negative inputs the loop can end with old_r negative, e.g.
    egcd(4, -6) reaches -2. The gcd is defined as non-negative, so the
    final step flips the sign of all three values; the identity still holds
    because a*(-x) + b*(-y) == -(a*x + b*y).

    Cost, for nonzero inputs: O(log min(|a|, |b|)) iterations. Lame's
    theorem says the worst case is two consecutive Fibonacci numbers, which
    for 256-bit inputs means at most 369 iterations. Random 256-bit inputs
    take about 150 on average.
    """
    _require_int("a", a)
    _require_int("b", b)
    old_r, r = a, b
    old_x, x = 1, 0
    old_y, y = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_x, x = x, old_x - q * x
        old_y, y = y, old_y - q * y
    if old_r < 0:
        old_r, old_x, old_y = -old_r, -old_x, -old_y
    return old_r, old_x, old_y


def inv_mod(a: int, n: int) -> int:
    """Inverse of a modulo n, via the extended Euclidean algorithm.

    If gcd(a, n) == 1, egcd gives a*x + n*y == 1. Reducing both sides mod n,
    the n*y term vanishes, leaving a*x == 1 (mod n): x is the inverse.

    Raises ValueError when the inverse does not exist (gcd(a, n) != 1).

    Why not Fermat's little theorem, a**(p-2) % p?
    - Fermat's theorem only guarantees the result when the modulus is prime.
      With a composite modulus it does not raise, and it can silently
      return a wrong answer (for n = 15 it is wrong for half of the
      invertible elements). It happens to be right for every invertible
      element when n is a Carmichael number such as 561, which is exactly
      why it can't be used to detect a composite modulus either.
    - Even with p prime, Fermat does not detect the one non-invertible
      element: pow(0, p - 2, p) returns a value without any error. For an
      odd prime the value is 0; for p = 2 the exponent is 0 and the result
      is 1, which even looks like a valid inverse.
    - egcd works for any modulus and detects non-invertibility on its own.
      It is also cheaper here: at secp256k1 size this function takes less
      than half the time of pow(a, p - 2, p), even though the loop runs in
      Python and pow runs in C. Python's built-in pow(a, -1, p) runs the
      same extended Euclid in C and is faster than both; this module writes
      it out only to show how it works.
    Production crypto libraries weigh a third factor that this lab ignores:
    timing. The number of loop iterations here depends on the input, and in
    a signing routine that can leak bits of a secret. A fixed exponent gives
    a fixed sequence of squarings and multiplications, which is why
    constant-time libraries have historically used Fermat, or constant-time
    gcd variants such as Bernstein-Yang "safegcd". Python's own pow is not
    constant-time either, so none of the code in this lab is.
    """
    _require_int("a", a)
    _require_int("n", n)
    if n <= 1:
        raise ValueError("modulus must be greater than 1")
    g, x, _ = egcd(a % n, n)
    if g != 1:
        raise ValueError(f"{a} has no inverse mod {n} (gcd = {g})")
    return x % n


class FieldElement:
    """An element of the finite field F_p.

    Wrapping integers in a class lets later lessons write curve formulas
    as plain math, e.g. `(3 * x**2 + a) / (2 * y)`, while every operation is
    reduced mod p behind the scenes.

    Plain ints are accepted on either side of an operator and are read as
    elements of the same field (3 means 3 mod p). Without this, every
    constant in a formula would have to be wrapped by hand.

    Instances cannot be changed through normal attribute assignment or
    deletion. They define __hash__ so they can live in sets and dict keys,
    and a hash is only safe if the value behind it does not change after
    the object is stored. Python has no way to make an object truly
    read-only (the slot descriptors can still be called directly), so this
    protects against mistakes, not against deliberate tampering.

    The modulus p is assumed to be prime and is not checked: primality
    testing is a separate topic. With a composite p, inverting a nonzero
    non-invertible element raises ValueError through inv_mod. Zero raises
    ZeroDivisionError for any modulus, prime or not.
    """

    __slots__ = ("p", "value")
    # Annotations only, no values: they tell type checkers that instances
    # have these attributes, which are created by __slots__ and written in
    # __init__ through object.__setattr__.
    value: int
    p: int

    def __init__(self, value: int, p: int):
        _require_int("value", value)
        _require_int("p", p)
        if p <= 1:
            raise ValueError("modulus must be greater than 1")
        # __setattr__ is blocked below, so the constructor writes through
        # object.__setattr__, which skips the class's override.
        object.__setattr__(self, "value", value % p)
        object.__setattr__(self, "p", p)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("FieldElement is immutable")

    def __delattr__(self, name: str) -> None:
        # Without this, `del x.value` would leave a broken object behind:
        # hash, repr and == would all fail on it.
        raise AttributeError("FieldElement is immutable")

    def __reduce__(self):
        # copy, deepcopy and pickle rebuild an object by restoring its
        # attributes one by one, which would hit the blocked __setattr__.
        # Telling them to call the constructor instead avoids that.
        return (FieldElement, (self.value, self.p))

    def __copy__(self) -> FieldElement:
        return self  # an immutable object can be shared instead of copied

    def __deepcopy__(self, memo: dict) -> FieldElement:
        return self

    def _coerce(self, other: object) -> int | None:
        """Return the other operand's value mod p, or None if unsupported.

        None makes the operator return NotImplemented, which tells Python
        to try the reflected method on the other operand (e.g. int * x
        first tries int.__mul__, gets NotImplemented, then calls
        FieldElement.__rmul__). Raising TypeError directly would cut that
        protocol short, and a third-party type that knows how to combine
        itself with a FieldElement would never get the chance.
        """
        if isinstance(other, FieldElement):
            if other.p != self.p:
                # Elements of F_7 and F_11 can't be combined: an error,
                # not "unsupported type".
                raise TypeError("operands must be elements of the same field")
            return other.value
        if isinstance(other, int) and not isinstance(other, bool):
            return other % self.p
        return None

    def __add__(self, other: object) -> FieldElement:
        v = self._coerce(other)
        if v is None:
            return NotImplemented
        return FieldElement(self.value + v, self.p)

    __radd__ = __add__  # addition commutes

    def __sub__(self, other: object) -> FieldElement:
        v = self._coerce(other)
        if v is None:
            return NotImplemented
        return FieldElement(self.value - v, self.p)

    def __rsub__(self, other: object) -> FieldElement:
        # Called for `other - self` when other is an int: order matters.
        v = self._coerce(other)
        if v is None:
            return NotImplemented
        return FieldElement(v - self.value, self.p)

    def __mul__(self, other: object) -> FieldElement:
        v = self._coerce(other)
        if v is None:
            return NotImplemented
        return FieldElement(self.value * v, self.p)

    __rmul__ = __mul__  # multiplication commutes

    def __truediv__(self, other: object) -> FieldElement:
        # a / b is defined as a * b^-1.
        v = self._coerce(other)
        if v is None:
            return NotImplemented
        if v == 0:
            raise ZeroDivisionError("division by zero in F_p")
        return FieldElement(self.value * inv_mod(v, self.p), self.p)

    def __rtruediv__(self, other: object) -> FieldElement:
        # Called for `other / self` when other is an int.
        v = self._coerce(other)
        if v is None:
            return NotImplemented
        if self.value == 0:
            raise ZeroDivisionError("division by zero in F_p")
        return FieldElement(v * inv_mod(self.value, self.p), self.p)

    def __neg__(self) -> FieldElement:
        return FieldElement(-self.value, self.p)

    def __pow__(self, exponent: object) -> FieldElement:
        # The exponent is an ordinary integer, not a field element: x**3
        # means x*x*x, and "3 mod p" would be the wrong reading.
        if not isinstance(exponent, int) or isinstance(exponent, bool):
            return NotImplemented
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
        return self**-1

    def __bool__(self) -> bool:
        # Without this every instance is truthy, including zero, and a check
        # like `if not y:` (the special case in point doubling) would never
        # fire.
        return self.value != 0

    def __eq__(self, other: object) -> bool:
        # Equality is only defined between field elements. If
        # FieldElement(1, 7) == 1 were true, then by the same rule
        # 1 == FieldElement(1, 11), and transitivity would force
        # FieldElement(1, 7) == FieldElement(1, 11), two elements of
        # different fields. Equality would stop being transitive.
        if not isinstance(other, FieldElement):
            return NotImplemented
        return self.value == other.value and self.p == other.p

    def __hash__(self) -> int:
        return hash((self.value, self.p))

    def __repr__(self) -> str:
        return f"FieldElement({self.value}, {self.p})"

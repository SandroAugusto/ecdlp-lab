import math
import random

import pytest

from ecdlp.field import FieldElement, egcd, inv_mod

# secp256k1's field prime, used to show the code works at real size.
SECP256K1_P = 2**256 - 2**32 - 977


# --- egcd -------------------------------------------------------------------


def test_egcd_small_example():
    g, x, y = egcd(240, 46)
    assert g == 2
    assert 240 * x + 46 * y == 2


def test_egcd_identity_holds_for_random_inputs():
    rng = random.Random(0)
    for _ in range(1000):
        a, b = rng.randrange(1, 10**12), rng.randrange(1, 10**12)
        g, x, y = egcd(a, b)
        assert g == math.gcd(a, b)
        assert a * x + b * y == g


# --- inv_mod ----------------------------------------------------------------


def test_inverse_of_3_mod_7_is_5():
    assert inv_mod(3, 7) == 5


def test_2_has_no_inverse_mod_8():
    with pytest.raises(ValueError):
        inv_mod(2, 8)


def test_every_nonzero_element_is_invertible_mod_a_prime():
    p = 101
    for a in range(1, p):
        assert a * inv_mod(a, p) % p == 1


def test_only_coprime_elements_are_invertible_mod_a_composite():
    n = 12
    for a in range(1, n):
        if math.gcd(a, n) == 1:
            assert a * inv_mod(a, n) % n == 1
        else:
            with pytest.raises(ValueError):
                inv_mod(a, n)


def test_matches_fermat_and_builtin_for_a_prime():
    p = 101
    for a in range(1, p):
        assert inv_mod(a, p) == pow(a, p - 2, p) == pow(a, -1, p)


def test_fermat_silently_fails_for_a_composite_modulus():
    # 5 is invertible mod 12 (5 * 5 = 25 = 2*12 + 1), but Fermat's formula
    # assumes a prime modulus and returns a wrong value without any error.
    n = 12
    assert inv_mod(5, n) == 5
    assert pow(5, n - 2, n) != 5


def test_inverse_at_secp256k1_size():
    rng = random.Random(1)
    for _ in range(100):
        a = rng.randrange(1, SECP256K1_P)
        assert a * inv_mod(a, SECP256K1_P) % SECP256K1_P == 1


# --- FieldElement -----------------------------------------------------------


def test_arithmetic_wraps_around():
    a, b = FieldElement(5, 7), FieldElement(4, 7)
    assert a + b == FieldElement(2, 7)
    assert b - a == FieldElement(6, 7)
    assert a * b == FieldElement(6, 7)


def test_division_is_multiplication_by_the_inverse():
    a, b = FieldElement(1, 7), FieldElement(3, 7)
    assert a / b == FieldElement(5, 7)
    assert (a / b) * b == a


def test_negative_exponent_is_a_power_of_the_inverse():
    a = FieldElement(3, 7)
    assert a**-1 == FieldElement(5, 7)
    assert a**-2 * a**2 == FieldElement(1, 7)


def test_division_by_zero_raises():
    with pytest.raises(ZeroDivisionError):
        FieldElement(1, 7) / FieldElement(0, 7)


def test_mixing_fields_raises():
    with pytest.raises(TypeError):
        FieldElement(1, 7) + FieldElement(1, 11)


def test_field_axioms_hold_exhaustively_in_f7():
    p = 7
    elements = [FieldElement(v, p) for v in range(p)]
    zero, one = FieldElement(0, p), FieldElement(1, p)
    for a in elements:
        assert a + zero == a
        assert a * one == a
        assert a + (-a) == zero
        if a != zero:
            assert a * a.inverse() == one
        for b in elements:
            assert a + b == b + a
            assert a * b == b * a
            for c in elements:
                assert (a + b) + c == a + (b + c)
                assert (a * b) * c == a * (b * c)
                assert a * (b + c) == a * b + a * c


def test_integers_mod_8_are_not_a_field():
    two = FieldElement(2, 8)
    with pytest.raises(ValueError):
        FieldElement(1, 8) / two

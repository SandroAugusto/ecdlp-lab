import copy
import math
import pickle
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


def test_egcd_identity_holds_for_random_signed_inputs():
    rng = random.Random(2)
    for _ in range(1000):
        a, b = rng.randrange(-(10**12), 10**12), rng.randrange(-(10**12), 10**12)
        g, x, y = egcd(a, b)
        assert g == math.gcd(a, b)
        assert a * x + b * y == g


def _euclid_steps(a, b):
    # Same remainder sequence as the loop in egcd, without the coefficients.
    steps = 0
    while b != 0:
        a, b = b, a % b
        steps += 1
    return steps


def test_lame_worst_case_below_2_to_the_256_is_369_steps():
    # Lame's theorem: consecutive Fibonacci numbers are the worst case for
    # Euclid. F(370) is the largest Fibonacci number below 2**256.
    fib = [0, 1]
    while fib[-1] < 2**256:
        fib.append(fib[-1] + fib[-2])
    assert fib[-1] >= 2**256 > fib[-2]
    big, small = fib[-2], fib[-3]
    assert _euclid_steps(small, big) == 369  # smaller first: one extra swap
    assert _euclid_steps(big, small) == 368


def test_egcd_of_zero_and_zero():
    assert egcd(0, 0)[0] == 0


def test_egcd_gcd_is_non_negative_for_negative_inputs():
    for a, b in [(4, -6), (-4, 6), (-4, -6), (0, -5), (-5, 0)]:
        g, x, y = egcd(a, b)
        assert g == math.gcd(a, b)
        assert a * x + b * y == g


# --- inv_mod ----------------------------------------------------------------


def test_inverse_of_3_mod_7_is_5():
    assert inv_mod(3, 7) == 5


def test_inverse_of_a_negative_number():
    # -3 is 4 mod 7, and 4 * 2 = 8 = 1 mod 7.
    assert inv_mod(-3, 7) == 2


def test_zero_has_no_inverse():
    with pytest.raises(ValueError):
        inv_mod(0, 7)


@pytest.mark.parametrize("n", [1, 0, -7])
def test_inv_mod_rejects_modulus_below_2(n):
    # Without the guard, inv_mod(3, 1) would return 0 and inv_mod(3, -7)
    # would return -2, both silently wrong.
    with pytest.raises(ValueError):
        inv_mod(3, n)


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


def test_fermat_can_silently_fail_for_a_composite_modulus():
    # 5 is invertible mod 12 (5 * 5 = 25 = 2*12 + 1), but Fermat's formula
    # assumes a prime modulus and returns a wrong value without any error.
    n = 12
    assert inv_mod(5, n) == 5
    assert pow(5, n - 2, n) != 5


def test_fermat_is_wrong_for_half_of_the_units_mod_15():
    # The docstring of inv_mod states this figure; this test pins it.
    n = 15
    units = [a for a in range(1, n) if math.gcd(a, n) == 1]
    wrong = [a for a in units if pow(a, n - 2, n) != inv_mod(a, n)]
    assert len(units) == 8
    assert len(wrong) == 4


def test_fermat_happens_to_work_for_a_carmichael_number():
    # 561 = 3 * 11 * 17 is composite, yet Fermat's formula gives the right
    # inverse for every invertible element. Getting the right answer says
    # nothing about whether the modulus is prime.
    n = 561
    for a in range(1, n):
        if math.gcd(a, n) == 1:
            assert pow(a, n - 2, n) == inv_mod(a, n)


def test_fermat_does_not_detect_zero():
    p = 7
    assert pow(0, p - 2, p) == 0  # no error, just a meaningless 0
    assert pow(0, 2 - 2, 2) == 1  # for p = 2 it even looks like an inverse
    with pytest.raises(ValueError):
        inv_mod(0, p)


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


def test_ints_are_read_as_field_elements_on_either_side():
    x = FieldElement(3, 7)
    assert x + 5 == 5 + x == FieldElement(1, 7)
    assert x - 5 == FieldElement(5, 7)
    assert 5 - x == FieldElement(2, 7)
    assert 2 * x == x * 2 == FieldElement(6, 7)
    assert x / 2 == FieldElement(5, 7)  # 2^-1 = 4 mod 7, and 3 * 4 = 12 = 5
    assert 1 / x == x.inverse() == FieldElement(5, 7)
    assert 2 / x == FieldElement(3, 7)  # 3^-1 = 5 mod 7, and 2 * 5 = 10 = 3


def test_curve_style_formula_reads_like_math():
    # The point-doubling slope from lesson 4, on y^2 = x^3 + 7 over F_17.
    p = 17
    x, y = FieldElement(15, p), FieldElement(13, p)
    assert y**2 == x**3 + 7  # (15, 13) is on the curve
    slope = (3 * x**2) / (2 * y)
    # 3 * 15^2 = 675 = 12 mod 17; 2 * 13 = 26 = 9; 9^-1 = 2; 12 * 2 = 24 = 7.
    assert slope == FieldElement(7, p)


def test_unsupported_operand_types_raise_type_error():
    x = FieldElement(3, 7)
    for bad in (1.5, "3", None, True):
        with pytest.raises(TypeError):
            x + bad
        with pytest.raises(TypeError):
            bad * x


def test_field_elements_are_immutable():
    x = FieldElement(3, 7)
    with pytest.raises(AttributeError):
        x.value = 5
    with pytest.raises(AttributeError):
        del x.value
    with pytest.raises(AttributeError):
        x.extra = 1
    assert x == FieldElement(3, 7)


def test_copy_deepcopy_and_pickle_round_trip():
    x = FieldElement(3, 7)
    assert copy.copy(x) == x
    assert copy.deepcopy([x])[0] == x
    assert pickle.loads(pickle.dumps(x)) == x


def test_field_elements_stay_findable_in_sets():
    s = {FieldElement(3, 7)}
    assert FieldElement(3, 7) in s
    assert FieldElement(10, 7) in s  # 10 = 3 mod 7


@pytest.mark.parametrize(
    "value, p",
    [(3.5, 7), (3, 7.0), (True, 7), (3, True), ("3", 7), (None, 7)],
)
def test_constructor_accepts_only_ints(value, p):
    with pytest.raises(TypeError):
        FieldElement(value, p)


@pytest.mark.parametrize("p", [1, 0, -7])
def test_constructor_rejects_modulus_below_2(p):
    with pytest.raises(ValueError):
        FieldElement(3, p)


def test_egcd_and_inv_mod_accept_only_ints():
    with pytest.raises(TypeError):
        egcd(4.5, 6)
    with pytest.raises(TypeError):
        egcd(4, 6.0)
    with pytest.raises(TypeError):
        inv_mod(3, 7.0)
    with pytest.raises(TypeError):
        inv_mod(True, 7)


@pytest.mark.parametrize("bad", [1.0, -1.0, True, FieldElement(2, 7), "2"])
def test_exponent_must_be_an_int(bad):
    with pytest.raises(TypeError):
        FieldElement(3, 7) ** bad


def test_zero_is_falsy_and_everything_else_is_truthy():
    assert not FieldElement(0, 7)
    assert not FieldElement(7, 7)  # 7 = 0 mod 7
    assert all(FieldElement(v, 7) for v in range(1, 7))


def test_unknown_types_get_a_chance_to_handle_the_operation():
    # If FieldElement raised TypeError instead of returning NotImplemented,
    # Python would never call Foreign's reflected methods.
    class Foreign:
        def __radd__(self, other):
            return "radd"

        def __rsub__(self, other):
            return "rsub"

        def __rmul__(self, other):
            return "rmul"

        def __rtruediv__(self, other):
            return "rtruediv"

    x, f = FieldElement(3, 7), Foreign()
    assert x + f == "radd"
    assert x - f == "rsub"
    assert x * f == "rmul"
    assert x / f == "rtruediv"


def test_equality_with_other_types_and_fields_is_false_not_an_error():
    assert FieldElement(3, 7) != 3
    assert 3 != FieldElement(3, 7)
    assert FieldElement(3, 7) != FieldElement(3, 11)


def test_mixing_fields_raises_for_every_operator():
    a, b = FieldElement(1, 7), FieldElement(1, 11)
    for op in (lambda: a + b, lambda: a - b, lambda: a * b, lambda: a / b):
        with pytest.raises(TypeError):
            op()


def test_every_form_of_division_by_zero_raises():
    x, zero = FieldElement(3, 7), FieldElement(0, 7)
    cases = [
        lambda: x / zero,
        lambda: x / 0,
        lambda: x / 7,  # 7 = 0 mod 7
        lambda: 1 / zero,
        lambda: zero**-1,
        lambda: zero.inverse(),
    ]
    for case in cases:
        with pytest.raises(ZeroDivisionError):
            case()


def test_non_invertible_elements_of_a_composite_modulus_raise():
    two = FieldElement(2, 8)
    for case in (lambda: two**-1, lambda: two.inverse(), lambda: 1 / two):
        with pytest.raises(ValueError):
            case()

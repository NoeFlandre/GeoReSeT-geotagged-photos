from recovery import index_renumber


def test_platform_parts_keep_their_numbers_and_inat_parts_follow_them_in_order():
    numbers = [0, 1, 62, 1000, 1002, 1001]
    assert index_renumber.plan(numbers) == [(1000, 3), (1001, 4), (1002, 5)]


def test_after_the_plan_the_numbers_are_contiguous_from_zero():
    numbers = list(range(63)) + list(range(1000, 1473))
    moved = dict(index_renumber.plan(numbers))
    after = sorted(n if n < 1000 else moved[n] for n in numbers)
    assert after == list(range(536))


def test_nothing_moves_when_there_are_no_inat_parts():
    assert index_renumber.plan([0, 1, 2]) == []

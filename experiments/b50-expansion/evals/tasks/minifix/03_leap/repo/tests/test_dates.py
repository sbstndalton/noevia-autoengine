from dates import is_leap_year

def test_century():
    assert not is_leap_year(1900)
    assert is_leap_year(2000)

from dates import is_leap_year, days_in_month
def test_h():
    assert is_leap_year(2024) and not is_leap_year(2023) and not is_leap_year(2100) and is_leap_year(2400)
    assert days_in_month(1900, 2) == 28 and days_in_month(2000, 2) == 29 and days_in_month(2023, 4) == 30 and days_in_month(2023, 12) == 31

import math
from shapes import Circle, Rectangle
def test_h():
    assert math.isclose(Circle(2.5).area(), math.pi * 6.25)
    assert Rectangle(4, 5).area() == 20 and Rectangle(4, 5).perimeter() == 18

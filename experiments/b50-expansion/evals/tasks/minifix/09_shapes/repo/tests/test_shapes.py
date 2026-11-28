import math
from shapes import Circle, Rectangle

def test_circle():
    assert math.isclose(Circle(1).area(), math.pi)

def test_rect():
    assert Rectangle(2, 3).perimeter() == 10

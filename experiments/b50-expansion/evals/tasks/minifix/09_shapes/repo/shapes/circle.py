import math


class Circle:
    def __init__(self, r):
        self.r = r

    def area(self):
        return math.pi * (2 * self.r) ** 2

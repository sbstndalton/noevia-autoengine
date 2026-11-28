class Inventory:
    def __init__(self):
        self.stock = {}

    def add(self, item, qty):
        if qty <= 0:
            raise ValueError("qty must be positive")
        self.stock[item] = self.stock.get(item, 0) + qty

    def remove(self, item, qty):
        self.stock[item] = self.stock.get(item, 0) - qty

    def count(self, item):
        return self.stock.get(item, 0)

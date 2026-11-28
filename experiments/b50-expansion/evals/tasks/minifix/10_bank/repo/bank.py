class Bank:
    def __init__(self):
        self.balances = {}

    def open(self, name, amount=0):
        self.balances[name] = amount

    def transfer(self, src, dst, amount):
        self.balances[src] -= amount
        if self.balances[src] < 0:
            raise ValueError("insufficient funds")
        self.balances[dst] += amount

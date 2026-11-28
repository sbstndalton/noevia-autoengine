class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = {}
        self.order = []

    def get(self, key, default=None):
        return self.data.get(key, default)

    def put(self, key, value):
        if key not in self.data:
            self.order.append(key)
        self.data[key] = value
        if len(self.data) > self.capacity:
            victim = self.order.pop()
            del self.data[victim]

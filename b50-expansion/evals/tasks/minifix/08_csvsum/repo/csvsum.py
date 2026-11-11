import csv
import sys


def column_sum(path, column):
    total = 0
    with open(path) as f:
        rows = csv.reader(f)
        for row in rows:
            total += float(row[column])
    return total


if __name__ == "__main__":
    print(column_sum(sys.argv[1], sys.argv[2]))

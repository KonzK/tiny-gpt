from collections import Counter, defaultdict
import random

with open("data/input.txt", 'r', encoding='utf-8') as file:
    text = file.read()

counts = defaultdict(Counter)
for a, b in zip(text, text[1:]):
    counts[a][b] += 1

current = "\n"
output = ""
for i in range(500):
    pick = random.choices(list(counts[current].keys()), weights = list(counts[current].values()))
    current = pick[0]
    output += current

print(output)
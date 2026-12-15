with open('data/input.txt', 'r', encoding='utf-8') as file:
    data = file.read()

characters = set(data)
print(len(characters))
print(sorted(characters))
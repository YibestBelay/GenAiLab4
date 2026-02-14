from collections import Counter
from llm import generate

prompt = "Classify this support ticket: 'My internet is not working.'"

outputs = []
for _ in range(7):
    outputs.append(generate(prompt, temperature=0.9))

counts = Counter(outputs)
final = counts.most_common(1)[0]

print("All outputs:", outputs)
print("Chosen:", final)

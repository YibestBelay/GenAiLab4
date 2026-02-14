from llm import generate
from pathlib import Path
import json

system_prompt = Path("data/system_prompt.txt").read_text()

task = {
    "name": "structured_extraction",
    "input": "John met the team on Jan 12 and agreed to deliver the report by Jan 20."
}

prompt = f"""
{system_prompt}

USER INPUT:
{task['input']}
"""

output = generate(prompt)
print(output)

"""Tokenise the test prompts once (HF tokenizer) so that every implementation
is fed identical token ids. Run in the lmcache env.
usage: python make_prompts.py <model_dir> <out.json>"""
import json
import sys

from transformers import AutoTokenizer

PROMPTS = [
    "The capital of France is",
    "Question: Tom has 12 apples. He gives 5 to Anna and buys 9 more. How many apples does Tom have now?\nAnswer: Let's think step by step.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Once upon a time, in a small village by the sea, there lived an old fisherman who",
    "The three laws of thermodynamics can be summarised as follows. First,",
    "Translate to French: 'I would like a cup of coffee, please.'\nFrench:",
    "In 1969, the Apollo 11 mission",
    "Here is a list of prime numbers below 50: 2, 3, 5, 7,",
]

model_dir, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
ids = [tok(p)["input_ids"] for p in PROMPTS]
json.dump({"prompts": PROMPTS, "prompt_token_ids": ids}, open(out, "w"), indent=1)
print([len(x) for x in ids])

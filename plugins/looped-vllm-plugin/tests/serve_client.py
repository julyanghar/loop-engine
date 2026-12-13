"""Send token-id prompts to a running vLLM OpenAI-compatible server, greedy, and save the
generated token ids and top log-probabilities in the format of gen_vllm.py (for compare.py).

usage: python serve_client.py <base_url> <model_name> <prompts.json> <out.json> [max_tokens]
All prompts are sent at once (concurrently), so a server with several data-parallel ranks
spreads them over its ranks.
"""
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def complete(base_url, model, ids, max_tokens):
    body = {"model": model, "prompt": ids, "max_tokens": max_tokens, "temperature": 0.0, "logprobs": 5,
            "ignore_eos": True, "return_tokens_as_token_ids": True}
    request = urllib.request.Request(base_url + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        choice = json.loads(response.read())["choices"][0]
    logprobs = choice["logprobs"]
    token_ids = [int(t.split(":", 1)[1]) for t in logprobs["tokens"]]
    tops = [
        sorted(((int(t.split(":", 1)[1]), float(lp)) for t, lp in step.items()), key=lambda x: -x[1])
        for step in logprobs["top_logprobs"]
    ]
    return {"token_ids": token_ids, "top_logprobs": tops}


if __name__ == "__main__":
    base_url, model, prompts_json, out = sys.argv[1:5]
    max_tokens = int(sys.argv[5]) if len(sys.argv) > 5 else 64
    prompts = json.load(open(prompts_json))["prompt_token_ids"]
    with ThreadPoolExecutor(len(prompts)) as pool:
        results = list(pool.map(lambda ids: complete(base_url, model, ids, max_tokens), prompts))
    json.dump({"impl": "vllm-serve", "dtype": "float32", "results": results}, open(out, "w"))
    print("done", len(results))

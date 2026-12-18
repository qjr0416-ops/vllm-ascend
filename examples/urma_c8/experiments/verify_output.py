"""Check all four rank outputs, including request IDs and generated lengths."""
import json
import sys
from pathlib import Path


def verify(reference, candidate):
    requests = tokens = 0
    for rank in range(4):
        file = Path(f"rank{rank}") / "output.json"
        expected = json.loads((reference / file).read_text())
        actual = json.loads((candidate / file).read_text())
        if not expected or expected.keys() != actual.keys():
            raise ValueError(f"Request mismatch for rank {rank}")
        for key, ids in expected.items():
            if not ids or ids != actual[key]:
                raise ValueError(f"Token mismatch for rank {rank}, request {key}")
            requests += 1
            tokens += len(ids)
    print(candidate, requests, "requests,", tokens, "tokens identical")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))

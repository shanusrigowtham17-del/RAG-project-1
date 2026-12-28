"""Run a small, reproducible offline retrieval benchmark (not LLM evaluation)."""

import json
from pathlib import Path
from repolens.core import Index, chunk_files, eligible

root = Path(__file__).resolve().parents[1] / "repolens/sample"
files = {
    p.relative_to(root).as_posix(): p.read_text()
    for p in root.rglob("*")
    if p.is_file() and eligible(p.relative_to(root).as_posix())
}
index = Index(chunk_files(files))
cases = [
    ("How are discounts calculated?", "shop/cart.py"),
    ("How does reserve_stock validate inventory?", "shop/inventory.py"),
    ("Where is the checkout function implemented?", "shop/orders.py"),
    ("What happens when the cart is empty?", "shop/orders.py"),
    ("Where is the subtotal calculated?", "shop/cart.py"),
    ("How is insufficient inventory handled?", "shop/inventory.py"),
]
results = []
for question, expected in cases:
    ranked = [chunk.path for chunk, score in index.search(question, 3)]
    rank = ranked.index(expected) + 1 if expected in ranked else None
    results.append(
        {"question": question, "expected": expected, "top_3": ranked, "rank": rank}
    )
print(
    json.dumps(
        {
            "queries": len(cases),
            "hit_at_1": sum(r["rank"] == 1 for r in results) / len(cases),
            "hit_at_3": sum(r["rank"] is not None for r in results) / len(cases),
            "mrr_at_3": sum(1 / r["rank"] if r["rank"] else 0 for r in results)
            / len(cases),
            "results": results,
        },
        indent=2,
    )
)

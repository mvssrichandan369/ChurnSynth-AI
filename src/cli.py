"""Headless runner:  python -m src.cli --scenario price_hike --customers 5000 --out data/run1

Generates the dataset, prints a validation summary, optionally trains baseline models and
writes every table to CSV (+ Parquet if pyarrow is installed).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import default_price, product_family, SCENARIO_TYPES, ScenarioConfig
from src.evaluation import fidelity, model_eval, quality_checks
from src.generator.pipeline import generate_dataset
from src.llm.client import get_client
from src.llm.scenario_parser import parse_scenario
from src.llm.text_gen import TextGenerator


def save_tables(ds, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, df in ds.tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
        written.append(f"{name}.csv")
        try:
            df.to_parquet(out / f"{name}.parquet", index=False)
            written.append(f"{name}.parquet")
        except Exception:
            pass  # pyarrow missing -> CSV only
    (out / "scenario_config.json").write_text(json.dumps(ds.cfg.to_dict(), indent=2, default=str))
    return written


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ChurnSynth AI generator")
    ap.add_argument("--customers", type=int, default=5000)
    ap.add_argument("--months", type=int, default=18)
    ap.add_argument("--churn", type=float, default=0.15, help="base churn rate (label positive share)")
    ap.add_argument("--scenario", choices=SCENARIO_TYPES, default="baseline")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--product", type=str, default="Snack Box", help="e.g. 'Movie Streaming', 'SaaS Platform'")
    ap.add_argument("--market", choices=["US", "India"], default="US", help="city set and currency (USD / INR)")
    ap.add_argument("--prompt", type=str, default=None, help="natural-language scenario")
    ap.add_argument("--llm-text", action="store_true", help="use LLM for ticket text if a key is set")
    ap.add_argument("--no-models", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    a = ap.parse_args(argv)

    currency = "INR" if a.market == "India" else "USD"
    base = ScenarioConfig(n_customers=a.customers, n_months=a.months, base_churn_rate=a.churn,
                          scenario_type=a.scenario, seed=a.seed, product_name=a.product, market=a.market,
                          currency=currency,
                          base_price=default_price(product_family(a.product), currency))
    client = get_client()
    if a.prompt:
        parsed = parse_scenario(a.prompt, client, base)
        cfg = parsed.config
        print(f"[scenario parser: {parsed.mode}] {parsed.updates.get('scenario_type', cfg.scenario_type)}",
              *parsed.notes, sep="\n  ")
    else:
        cfg = base
    tg = TextGenerator(client if a.llm_text else None, cfg.product_name, family=cfg.family, cache_path="data/text_cache.json")
    tg.build_pool()
    ds = generate_dataset(cfg, tg)

    print(f"\n=== ChurnSynth AI | scenario={cfg.scenario_type} | product={cfg.product_name} | seed={cfg.seed}")
    for name, df in ds.tables.items():
        print(f"  {name:<18} {df.shape[0]:>8,} rows x {df.shape[1]:>2} cols")
    m = ds.meta
    print(f"  baseline churn target={cfg.base_churn_rate:.1%} calibrated={m['calibrated_baseline_rate']:.1%} "
          f"| achieved in this scenario={m['achieved_rate']:.1%} | text mode={m['text_mode']}")
    q = quality_checks.run_all(ds.tables)
    print(f"  quality: leakage suspects={q['leakage_suspects']} | range issues={len(q['range_issues'])} | "
          f"integrity issues={len(q['integrity_issues'])} | exact dup rows={q['duplicates_flat']['exact_duplicate_rows']}")
    print("  directional checks passed:",
          f"{int(fidelity.directional_checks(ds.flat)['passed'].sum())}/{len(fidelity.directional_checks(ds.flat))}")
    if not a.no_models:
        res = model_eval.train_and_evaluate(ds.flat, seed=cfg.seed)
        print(f"\n  Baseline models (train {res['n_train']:,} / test {res['n_test']:,}, "
              f"test positive rate {res['test_pos_rate']:.1%})")
        print(res["metrics"].to_string(index=False))
    if a.out:
        print("\n  wrote:", ", ".join(save_tables(ds, Path(a.out))), "->", a.out)


if __name__ == "__main__":
    main()

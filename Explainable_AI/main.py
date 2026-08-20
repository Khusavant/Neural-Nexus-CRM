"""
main.py
-------
CLI for the SHAP explainability layer.

Examples:
    python main.py --mode global --model xgboost
    python main.py --mode global --model mlp
    python main.py --mode local  --model xgboost --customer-index 17
    python main.py --mode local  --model mlp     --customer-index 17
"""

import argparse
import json
import sys

from analysis.global_explanation import get_global_feature_importance
from analysis.local_explanation import explain_prediction


def main():
    parser = argparse.ArgumentParser(description="Churn model SHAP explainability CLI")
    parser.add_argument("--mode", choices=["global", "local"], required=True)
    parser.add_argument("--model", choices=["xgboost", "mlp", "logistic"], required=True)
    parser.add_argument("--customer-index", type=int, default=None,
                         help="Row index into data/Cleaned_dataset.csv (required for --mode local)")
    parser.add_argument("--sample-size", type=int, default=None,
                         help="Background sample size for --mode global (default: config.BACKGROUND_SAMPLE_SIZE)")
    args = parser.parse_args()

    if args.mode == "global":
        result = get_global_feature_importance(args.model, sample_size=args.sample_size)
        print(result.head(15).to_string(index=False))

    elif args.mode == "local":
        if args.customer_index is None:
            print("Error: --customer-index is required for --mode local", file=sys.stderr)
            sys.exit(1)
        result = explain_prediction(args.model, customer_index=args.customer_index)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

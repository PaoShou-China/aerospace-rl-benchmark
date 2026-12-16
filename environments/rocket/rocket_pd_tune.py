"""The scaled-plant tuning grid was retired with the scaled task.

Use the registered full-scale baseline through the shared first-episode
evaluator. Historical tuning data remain available in the earlier revision.
"""

if __name__ == "__main__":
    raise SystemExit(
        "The scaled tuning grid is retired. For the full-scale baseline run "
        "python scripts/baseline_eval.py rocket --baseline pd_landing"
    )

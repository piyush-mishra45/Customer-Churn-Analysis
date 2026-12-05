"""Run the Customer Churn Analysis pipeline.

  python main.py                      # run every step
  python main.py --step clean eda     # run selected steps
  python main.py --quick              # fast smoke run (tiny tuning grids)
  python main.py --db mysql           # also use MySQL instead of SQLite for the SQL step

Steps (in order): validate, clean, eda, database, train, evaluate, powerbi, report
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback

import config
from src import data_cleaning

logger = logging.getLogger("main")
STEPS = ["validate", "clean", "eda", "database", "train", "evaluate", "powerbi", "report"]


def run_step(step: str, args: argparse.Namespace) -> None:
    """Dispatch one pipeline step (imports are lazy so a missing optional package only hurts its own step)."""
    if step == "validate":
        report = data_cleaning.validate_raw(data_cleaning.load_raw())
        logger.info("Validation OK: %d rows, %d columns, %d warnings", report["rows"], report["columns"], len(report["warnings"]))
    elif step == "clean":
        data_cleaning.run()
    elif step == "eda":
        from src import eda
        eda.run()
    elif step == "database":
        from src import database
        database.build_database(args.db)
    elif step == "train":
        from src import train_model
        train_model.train(quick=args.quick)
    elif step == "evaluate":
        from src import model_evaluation
        model_evaluation.evaluate()
    elif step == "powerbi":
        from src import powerbi_export
        powerbi_export.export()
    elif step == "report":
        from src import report_generator
        report_generator.generate()
    else:  # pragma: no cover
        raise ValueError(f"Unknown step '{step}'")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Customer Churn Analysis & Prediction pipeline")
    ap.add_argument("--step", nargs="+", choices=STEPS + ["all"], default=["all"], help="steps to run (default: all)")
    ap.add_argument("--quick", action="store_true", help="tiny hyper-parameter grids for a fast smoke run")
    ap.add_argument("--db", choices=["sqlite", "mysql"], default="sqlite", help="database backend for the SQL step")
    args = ap.parse_args(argv)

    config.ensure_directories()
    config.setup_logging()
    steps = STEPS if "all" in args.step else [s for s in STEPS if s in args.step]
    logger.info("Pipeline starting: %s", ", ".join(steps))
    t_start = time.time()
    for step in steps:
        t0 = time.time()
        logger.info("=== STEP: %s ===", step)
        try:
            run_step(step, args)
        except data_cleaning.DatasetValidationError as exc:
            logger.error("Dataset problem: %s", exc)
            return 2
        except Exception as exc:  # noqa: BLE001 - top-level guard: log, then fail cleanly
            logger.error("Step '%s' failed: %s", step, exc)
            logger.debug("%s", traceback.format_exc())
            return 1
        logger.info("=== %s finished in %.1fs ===", step, time.time() - t0)
    logger.info("Pipeline finished in %.1fs. Outputs: reports/, outputs/, models/, powerbi/data/", time.time() - t_start)
    return 0


if __name__ == "__main__":
    sys.exit(main())

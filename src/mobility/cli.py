"""Single entry point: `mobility <command> [--config configs/dev.yaml]`."""

from __future__ import annotations

import argparse
import json
import logging


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mobility")
    parser.add_argument(
        "--config", default=None, help="YAML config (default: $MOBILITY_CONFIG or configs/dev.yaml)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("data", help="download, validate and build processed tables")
    sub.add_parser("train-demand", help="train demand baseline + LightGBM, log to MLflow")
    sub.add_parser("train-eta", help="train ETA baselines, LightGBM and Transformer, log to MLflow")
    abl = sub.add_parser("ablation", help="ETA Transformer ablation study")
    abl.add_argument("--epochs", type=int, default=None)
    abl.add_argument(
        "--train-sample", type=int, default=None, help="subsample training rows (same for all variants)"
    )
    sub.add_parser("report", help="rebuild reports/results.md from the latest metrics")

    sim = sub.add_parser("simulate", help="replay test-period trips into the online feature store")
    sim.add_argument("--start", default=None, help="replay start (default: first day of test period)")
    sim.add_argument("--hours", type=int, default=48)
    sim.add_argument("--speed", type=float, default=3600.0, help="simulated seconds per wall-clock second")
    sim.add_argument(
        "--inject", choices=["none", "surge"], default="none", help="inject a demand shock halfway"
    )
    sim.add_argument(
        "--api", default=None, help="if set, also call the API for every zone each simulated hour"
    )

    mon = sub.add_parser("monitor", help="drift + live performance job")
    mon.add_argument("--once", action="store_true")
    mon.add_argument("--interval", type=int, default=30)
    mon.add_argument("--port", type=int, default=9108)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from mobility.config import load_config

    cfg = load_config(args.config)

    if args.command == "data":
        from mobility.data.build import build_dataset

        print(json.dumps({k: v for k, v in build_dataset(cfg).items() if k != "per_file"}, indent=2))
    elif args.command == "train-demand":
        from mobility.training.train_demand import train_demand

        print(json.dumps(train_demand(cfg), indent=2))
    elif args.command == "train-eta":
        from mobility.training.train_eta import train_eta

        print(json.dumps(train_eta(cfg), indent=2))
    elif args.command == "ablation":
        from mobility.training.ablation import run_ablation

        print(json.dumps(run_ablation(cfg, epochs=args.epochs, train_sample=args.train_sample), indent=2))
    elif args.command == "report":
        from mobility.training.report import write_report

        print(write_report(cfg))
    elif args.command == "simulate":
        from mobility.streaming.simulator import run_simulation

        run_simulation(
            cfg, start=args.start, hours=args.hours, speed=args.speed, inject=args.inject, api=args.api
        )
    elif args.command == "monitor":
        from mobility.monitoring.job import run_monitor

        run_monitor(cfg, once=args.once, interval=args.interval, port=args.port)


if __name__ == "__main__":
    main()

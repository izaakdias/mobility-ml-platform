"""MLflow tracking, registry and a promotion gate.

A new model version is registered on every training run, but the `production`
alias only moves when the candidate (1) beats its baseline on validation and
(2) is not worse than the current production version by more than `tolerance`.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from mobility.config import Config

log = logging.getLogger(__name__)
PRODUCTION = "production"


def _flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def log_and_register(
    cfg: Config,
    model_name: str,
    run_name: str,
    bundle_dir: Path,
    params: dict,
    metrics: dict[str, float],
    gate_metric: str,
    baseline_metric: str,
    tolerance: float = 0.01,
    extra_files: list[Path] | None = None,
) -> dict:
    """Log a run, register its bundle, and promote it if it passes the gate. Lower metric = better."""
    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    client = MlflowClient()

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: str(v)[:500] for k, v in _flatten(params).items()})
        mlflow.log_metrics({k.replace("@", "_at_"): float(v) for k, v in metrics.items()})
        mlflow.log_artifacts(str(bundle_dir), artifact_path="bundle")
        for f in extra_files or []:
            mlflow.log_artifact(str(f))
        run_id = run.info.run_id
        artifact_uri = run.info.artifact_uri

    try:
        client.get_registered_model(model_name)
    except Exception:
        client.create_registered_model(model_name)
    mv = client.create_model_version(model_name, source=f"{artifact_uri}/bundle", run_id=run_id)

    candidate = metrics[gate_metric]
    reasons = []
    promote = True
    if candidate >= metrics[baseline_metric]:
        promote = False
        reasons.append(f"{gate_metric}={candidate:.4f} does not beat baseline {metrics[baseline_metric]:.4f}")
    try:
        current = client.get_model_version_by_alias(model_name, PRODUCTION)
        current_metric = client.get_run(current.run_id).data.metrics.get(gate_metric)
        if current_metric is not None and candidate > current_metric * (1 + tolerance):
            promote = False
            reasons.append(f"worse than production v{current.version} ({current_metric:.4f})")
    except Exception:
        pass  # no production version yet

    if promote:
        client.set_registered_model_alias(model_name, PRODUCTION, mv.version)
        reasons.append("promoted")
    client.set_model_version_tag(model_name, mv.version, "gate", "; ".join(reasons))
    log.info("%s v%s: %s", model_name, mv.version, "; ".join(reasons))

    # Mirror the promoted bundle locally so the API can also run without an MLflow server.
    local_root = cfg.artifacts_dir / "bundles" / model_name
    local = local_root / f"v{mv.version}"
    shutil.copytree(bundle_dir, local, dirs_exist_ok=True)
    if promote:
        (local_root / "PRODUCTION").write_text(f"v{mv.version}\n")
    return {
        "model": model_name,
        "version": int(mv.version),
        "promoted": promote,
        "gate": reasons,
        "run_id": run_id,
    }


def resolve_bundle(
    model_name: str, tracking_uri: str | None, local_root: Path, dst: Path
) -> tuple[Path, str]:
    """Find the production bundle: MLflow registry first, local mirror as fallback.

    Returns the bundle directory and its version label ("v3").
    """
    if tracking_uri:
        try:
            mlflow.set_tracking_uri(tracking_uri)
            client = MlflowClient()
            mv = client.get_model_version_by_alias(model_name, PRODUCTION)
            path = mlflow.artifacts.download_artifacts(artifact_uri=mv.source, dst_path=str(dst / model_name))
            log.info("loaded %s v%s from MLflow", model_name, mv.version)
            return Path(path), f"v{mv.version}"
        except Exception as exc:  # registry unreachable or empty
            log.warning("MLflow lookup for %s failed (%s); using local mirror", model_name, exc)
    pointer = local_root / model_name / "PRODUCTION"
    if not pointer.exists():
        raise FileNotFoundError(f"no production bundle for {model_name}: run training first")
    version = pointer.read_text().strip()
    log.info("loaded %s %s from local mirror", model_name, version)
    return local_root / model_name / version, version


def write_metrics(cfg: Config, name: str, payload: dict) -> Path:
    out = cfg.artifacts_dir / "metrics" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=float))
    return out

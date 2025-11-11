"""Memory experiment script for SWE-Bench evaluation.

This script implements three modes:
1. checkpoint: Run agent with automatic checkpointing
2. replay: Load checkpoint and resume from specific turn
3. branch: Load checkpoint and explore multiple branches
"""

import json
import traceback
from pathlib import Path

import typer
import yaml
from datasets import load_dataset

from minisweagent import global_config_dir
from minisweagent.agents.memory import MemoryAgent, explore_branches
from minisweagent.config import builtin_config_dir, get_config_path
from minisweagent.models import get_model
from minisweagent.run.extra.swebench import DATASET_MAPPING, get_sb_environment
from minisweagent.run.utils.load import (
    create_checkpoint_from_trajectory,
    load_checkpoint,
    print_checkpoint_summary,
    print_trajectory_summary,
    save_checkpoint,
)
from minisweagent.run.utils.save import save_traj
from minisweagent.utils.log import logger

app = typer.Typer(add_completion=False)


def run_checkpoint_mode(
    instance: dict,
    model_name: str,
    config: dict,
    output_dir: Path,
) -> None:
    """Run agent in checkpoint mode - saves state at each turn.

    Args:
        instance: SWE-Bench instance dict
        model_name: Model name to use
        config: Config dict
        output_dir: Output directory for results
    """
    instance_id = instance["instance_id"]
    logger.info(f"Running in CHECKPOINT mode for instance {instance_id}")

    # Setup environment and agent
    env = get_sb_environment(config, instance)
    agent = MemoryAgent(
        get_model(model_name, config.get("model", {})),
        env,
        checkpoint_interval=1,  # Save checkpoint every turn
        **config.get("agent", {}),
    )

    # Run agent
    exit_status, result, extra_info = None, None, None
    try:
        exit_status, result = agent.run(instance["problem_statement"])
    except Exception as e:
        logger.error(f"Error processing instance {instance_id}: {e}", exc_info=True)
        exit_status, result = type(e).__name__, str(e)
        extra_info = {"traceback": traceback.format_exc()}

    # Save main trajectory
    traj_path = output_dir / f"{instance_id}.traj.json"
    save_traj(agent, traj_path, exit_status=exit_status, result=result, extra_info=extra_info)

    # Save all checkpoints
    checkpoints_dir = output_dir / f"{instance_id}_checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving {len(agent.checkpoints)} checkpoints...")
    for i, checkpoint in enumerate(agent.checkpoints):
        checkpoint_path = checkpoints_dir / f"turn_{checkpoint['turn']}.json"
        save_checkpoint(checkpoint, checkpoint_path)

    logger.info(f"Saved trajectory to {traj_path}")
    logger.info(f"Saved {len(agent.checkpoints)} checkpoints to {checkpoints_dir}")

    # Print summary
    traj = json.loads(traj_path.read_text())
    print_trajectory_summary(traj)


def run_replay_mode(
    instance: dict,
    model_name: str,
    config: dict,
    output_dir: Path,
    checkpoint_turn: int,
) -> None:
    """Run agent in replay mode - resume from a checkpoint.

    Args:
        instance: SWE-Bench instance dict
        model_name: Model name to use
        config: Config dict
        output_dir: Output directory for results
        checkpoint_turn: Turn to resume from
    """
    instance_id = instance["instance_id"]
    logger.info(f"Running in REPLAY mode for instance {instance_id} from turn {checkpoint_turn}")

    # Load checkpoint from previous run
    checkpoint_path = output_dir / f"{instance_id}_checkpoints" / f"turn_{checkpoint_turn}.json"
    if not checkpoint_path.exists():
        # Try loading from trajectory if checkpoint doesn't exist
        traj_path = output_dir / f"{instance_id}.traj.json"
        if traj_path.exists():
            logger.info(f"Checkpoint not found, creating from trajectory at turn {checkpoint_turn}")
            checkpoint = create_checkpoint_from_trajectory(traj_path, checkpoint_turn)
        else:
            raise FileNotFoundError(
                f"Neither checkpoint {checkpoint_path} nor trajectory {traj_path} found. "
                "Run in checkpoint mode first."
            )
    else:
        checkpoint = load_checkpoint(checkpoint_path)

    print_checkpoint_summary(checkpoint)

    # Setup environment and agent
    env = get_sb_environment(config, instance)
    agent = MemoryAgent(
        get_model(model_name, config.get("model", {})),
        env,
        checkpoint_interval=1,  # Continue saving checkpoints
        **config.get("agent", {}),
    )

    # Resume from checkpoint
    agent.resume_from_messages(checkpoint["messages"], checkpoint["turn"])

    # Continue execution
    exit_status, result, extra_info = None, None, None
    try:
        exit_status, result = agent.run_continued()
    except Exception as e:
        logger.error(f"Error during replay: {e}", exc_info=True)
        exit_status, result = type(e).__name__, str(e)
        extra_info = {"traceback": traceback.format_exc()}

    # Save replayed trajectory
    replay_path = output_dir / f"{instance_id}_replay_from_{checkpoint_turn}.traj.json"
    save_traj(
        agent,
        replay_path,
        exit_status=exit_status,
        result=result,
        extra_info=extra_info,
        replay_info={"checkpoint_turn": checkpoint_turn, "checkpoint_path": str(checkpoint_path)},
    )

    logger.info(f"Saved replayed trajectory to {replay_path}")

    # Print summary
    traj = json.loads(replay_path.read_text())
    print_trajectory_summary(traj)


def run_branch_mode(
    instance: dict,
    model_name: str,
    config: dict,
    output_dir: Path,
    checkpoint_turn: int,
    num_branches: int,
    max_turns_per_branch: int,
) -> None:
    """Run agent in branch mode - explore multiple paths from checkpoint.

    Args:
        instance: SWE-Bench instance dict
        model_name: Model name to use
        config: Config dict
        output_dir: Output directory for results
        checkpoint_turn: Turn to branch from
        num_branches: Number of branches to explore
        max_turns_per_branch: Maximum turns per branch
    """
    instance_id = instance["instance_id"]
    logger.info(
        f"Running in BRANCH mode for instance {instance_id} "
        f"from turn {checkpoint_turn} with {num_branches} branches"
    )

    # Load checkpoint
    checkpoint_path = output_dir / f"{instance_id}_checkpoints" / f"turn_{checkpoint_turn}.json"
    if not checkpoint_path.exists():
        traj_path = output_dir / f"{instance_id}.traj.json"
        if traj_path.exists():
            logger.info(f"Creating checkpoint from trajectory at turn {checkpoint_turn}")
            checkpoint = create_checkpoint_from_trajectory(traj_path, checkpoint_turn)
        else:
            raise FileNotFoundError(
                f"Neither checkpoint {checkpoint_path} nor trajectory {traj_path} found. "
                "Run in checkpoint mode first."
            )
    else:
        checkpoint = load_checkpoint(checkpoint_path)

    print_checkpoint_summary(checkpoint)

    # Setup shared environment and model
    env = get_sb_environment(config, instance)
    model = get_model(model_name, config.get("model", {}))

    # Explore branches
    logger.info(f"Exploring {num_branches} branches (max {max_turns_per_branch} turns each)...")
    branches = explore_branches(
        MemoryAgent,
        model,
        env,
        checkpoint,
        num_branches,
        max_turns_per_branch=max_turns_per_branch,
        checkpoint_interval=0,  # Don't save checkpoints in branches
        **config.get("agent", {}),
    )

    # Save branch results
    branches_dir = output_dir / f"{instance_id}_branches_from_{checkpoint_turn}"
    branches_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving {len(branches)} branch results...")
    for i, (exit_status, result, messages, stats) in enumerate(branches):
        branch_path = branches_dir / f"branch_{i}.json"
        branch_data = {
            "info": {
                "branch_id": i,
                "exit_status": exit_status,
                "submission": result,
                "stats": stats,
                "checkpoint_turn": checkpoint_turn,
            },
            "messages": messages,
            "trajectory_format": "mini-swe-agent-1",
        }
        branch_path.write_text(json.dumps(branch_data, indent=2))
        logger.info(
            f"Branch {i}: {exit_status} "
            f"({stats['turns_taken']} turns, "
            f"${stats['model_cost']:.4f})"
        )

    # Save summary
    summary = {
        "checkpoint_turn": checkpoint_turn,
        "num_branches": num_branches,
        "max_turns_per_branch": max_turns_per_branch,
        "branches": [
            {
                "branch_id": i,
                "exit_status": exit_status,
                "stats": stats,
            }
            for i, (exit_status, result, messages, stats) in enumerate(branches)
        ],
    }
    summary_path = branches_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    logger.info(f"Saved branch results to {branches_dir}")
    logger.info(f"Saved summary to {summary_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("Branch Exploration Summary")
    print("=" * 60)
    print(f"Checkpoint Turn: {checkpoint_turn}")
    print(f"Branches Explored: {num_branches}")
    print(f"Max Turns per Branch: {max_turns_per_branch}")
    print("\nBranch Results:")
    for i, (exit_status, result, messages, stats) in enumerate(branches):
        print(f"  Branch {i}: {exit_status} ({stats['turns_taken']} turns, ${stats['model_cost']:.4f})")
    print("=" * 60 + "\n")


# fmt: off
@app.command()
def main(
    mode: str = typer.Option("checkpoint", "--mode", help="Mode: checkpoint, replay, or branch"),
    subset: str = typer.Option("lite", "--subset", help="SWEBench subset to use"),
    split: str = typer.Option("dev", "--split", help="Dataset split"),
    instance_spec: str = typer.Option("0", "-i", "--instance", help="Instance ID or index"),
    model_name: str = typer.Option("gpt-4o-nano", "-m", "--model", help="Model to use"),
    config_path: Path = typer.Option(builtin_config_dir / "extra" / "swebench.yaml", "-c", "--config", help="Config file"),
    output: Path = typer.Option("./results/memory", "-o", "--output", help="Output directory"),
    checkpoint_turn: int | None = typer.Option(None, "-t", "--checkpoint-turn", help="Turn to checkpoint/branch from"),
    num_branches: int = typer.Option(3, "-n", "--num-branches", help="Number of branches (branch mode)"),
    max_turns: int = typer.Option(10, "--max-turns", help="Max turns per branch (branch mode)"),
) -> None:
    # fmt: on
    """Memory experiment for SWE-Bench evaluation."""

    # Load dataset
    dataset_path = DATASET_MAPPING.get(subset, subset)
    logger.info(f"Loading dataset from {dataset_path}, split {split}...")
    instances = {inst["instance_id"]: inst for inst in load_dataset(dataset_path, split=split)}  # type: ignore

    if instance_spec.isnumeric():
        instance_spec = sorted(instances.keys())[int(instance_spec)]
    instance: dict = instances[instance_spec]  # type: ignore

    # Load config
    config_path = get_config_path(config_path)
    logger.info(f"Loading config from {config_path}")
    config = yaml.safe_load(config_path.read_text())

    # Create output directory
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run appropriate mode
    if mode == "checkpoint":
        run_checkpoint_mode(instance, model_name, config, output_dir)
    elif mode == "replay":
        if checkpoint_turn is None:
            raise ValueError("--checkpoint-turn required for replay mode")
        run_replay_mode(instance, model_name, config, output_dir, checkpoint_turn)
    elif mode == "branch":
        if checkpoint_turn is None:
            raise ValueError("--checkpoint-turn required for branch mode")
        run_branch_mode(
            instance, model_name, config, output_dir, checkpoint_turn, num_branches, max_turns
        )
    else:
        raise ValueError(f"Unknown mode: {mode}. Use checkpoint, replay, or branch")


if __name__ == "__main__":
    app()

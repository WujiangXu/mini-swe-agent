"""Utilities for loading trajectories and creating checkpoints."""

import json
from pathlib import Path
from typing import Any

from minisweagent.utils.log import logger


def load_trajectory(path: Path) -> dict[str, Any]:
    """Load a trajectory file.

    Args:
        path: Path to .traj.json file

    Returns:
        Trajectory dict with 'info', 'messages', etc.
    """
    with open(path) as f:
        traj = json.load(f)
    logger.info(f"Loaded trajectory from {path}")
    return traj


def extract_messages_at_turn(traj: dict[str, Any], turn: int) -> list[dict]:
    """Extract messages up to a specific turn from a trajectory.

    Args:
        traj: Trajectory dict
        turn: Turn number (0-indexed)

    Returns:
        List of messages up to and including the specified turn

    Note:
        Turn structure: system(1) + user_task(1) + (assistant + user) * turn
        - Turn 0: system + user_task
        - Turn 1: system + user_task + assistant_1 + user_obs_1
        - Turn 2: system + user_task + assistant_1 + user_obs_1 + assistant_2 + user_obs_2
    """
    messages = traj["messages"]

    if turn == 0:
        # Return just system + user task (before any action)
        return messages[:2]

    # Calculate message index: 2 initial messages + turn * 2 (assistant + user per turn)
    max_idx = 2 + turn * 2
    return messages[:max_idx]


def calculate_turn_from_messages(messages: list[dict]) -> int:
    """Calculate the turn number from a message list.

    Args:
        messages: List of messages

    Returns:
        Turn number (0 = before first action, 1 = after first action, etc.)
    """
    # Turn = (total_messages - 2 initial) / 2 messages per turn
    return max(0, (len(messages) - 2) // 2)


def create_checkpoint_from_trajectory(
    traj_path: Path, turn: int | None = None
) -> dict[str, Any]:
    """Create a checkpoint dict from a trajectory file.

    Args:
        traj_path: Path to trajectory file
        turn: Turn to checkpoint at (None = end of trajectory)

    Returns:
        Checkpoint dict with messages, turn, cost, calls
    """
    traj = load_trajectory(traj_path)

    if turn is None:
        messages = traj["messages"]
        actual_turn = calculate_turn_from_messages(messages)
    else:
        messages = extract_messages_at_turn(traj, turn)
        actual_turn = turn

    checkpoint = {
        "turn": actual_turn,
        "messages": messages,
        "model_cost": traj.get("info", {}).get("model_stats", {}).get("instance_cost", 0.0),
        "model_calls": traj.get("info", {}).get("model_stats", {}).get("api_calls", 0),
        "original_trajectory": str(traj_path),
        "exit_status": traj.get("info", {}).get("exit_status"),
    }

    logger.info(
        f"Created checkpoint from {traj_path} at turn {actual_turn} "
        f"({len(messages)} messages)"
    )
    return checkpoint


def save_checkpoint(checkpoint: dict[str, Any], path: Path) -> None:
    """Save a checkpoint to a file.

    Args:
        checkpoint: Checkpoint dict
        path: Path to save to
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(checkpoint, f, indent=2)
    logger.info(f"Saved checkpoint to {path}")


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load a checkpoint from a file.

    Args:
        path: Path to checkpoint file

    Returns:
        Checkpoint dict
    """
    with open(path) as f:
        checkpoint = json.load(f)
    logger.info(f"Loaded checkpoint from {path}")
    return checkpoint


def print_trajectory_summary(traj: dict[str, Any]) -> None:
    """Print a summary of a trajectory.

    Args:
        traj: Trajectory dict
    """
    info = traj.get("info", {})
    messages = traj["messages"]
    total_turns = calculate_turn_from_messages(messages)

    print("\n" + "=" * 60)
    print("Trajectory Summary")
    print("=" * 60)
    print(f"Exit Status: {info.get('exit_status', 'Unknown')}")
    print(f"Total Turns: {total_turns}")
    print(f"Total Messages: {len(messages)}")

    model_stats = info.get("model_stats", {})
    print(f"Model Cost: ${model_stats.get('instance_cost', 0.0):.4f}")
    print(f"API Calls: {model_stats.get('api_calls', 0)}")

    if "submission" in info and info["submission"]:
        print(f"\nSubmission (first 200 chars):")
        print(f"  {str(info['submission'])[:200]}...")

    print("=" * 60 + "\n")


def print_checkpoint_summary(checkpoint: dict[str, Any]) -> None:
    """Print a summary of a checkpoint.

    Args:
        checkpoint: Checkpoint dict
    """
    print("\n" + "=" * 60)
    print("Checkpoint Summary")
    print("=" * 60)
    print(f"Turn: {checkpoint['turn']}")
    print(f"Messages: {len(checkpoint['messages'])}")
    print(f"Model Cost: ${checkpoint.get('model_cost', 0.0):.4f}")
    print(f"API Calls: {checkpoint.get('model_calls', 0)}")

    if "original_trajectory" in checkpoint:
        print(f"Source: {checkpoint['original_trajectory']}")
    if "exit_status" in checkpoint:
        print(f"Original Exit Status: {checkpoint['exit_status']}")

    print("=" * 60 + "\n")

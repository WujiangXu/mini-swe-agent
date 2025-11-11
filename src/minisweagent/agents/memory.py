"""Memory agent with checkpoint/resume and branching capabilities.

This agent extends DefaultAgent to support:
1. Saving checkpoints at any turn
2. Resuming from checkpoints
3. Branching to explore different actions from the same state
4. Trying different context/prompts from stored states
"""

import json
from pathlib import Path
from typing import Any

from minisweagent.agents.default import DefaultAgent
from minisweagent.utils.log import logger


class MemoryAgent(DefaultAgent):
    """Agent with memory/checkpoint capabilities for replay and branching."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.checkpoints: list[dict[str, Any]] = []  # Store checkpoints
        self.checkpoint_interval: int = kwargs.get("checkpoint_interval", 1)  # Save every N turns
        self.current_turn: int = 0

    def step(self) -> dict:
        """Execute one step and optionally save checkpoint."""
        result = super().step()
        self.current_turn += 1

        # Auto-save checkpoint if interval is set
        if self.checkpoint_interval > 0 and self.current_turn % self.checkpoint_interval == 0:
            self.save_checkpoint()

        return result

    def save_checkpoint(self) -> dict[str, Any]:
        """Save current state as a checkpoint.

        Returns:
            Checkpoint dict with messages, turn number, and metadata
        """
        checkpoint = {
            "turn": self.current_turn,
            "messages": self.messages.copy(),
            "model_cost": self.model.cost,
            "model_calls": self.model.n_calls,
        }
        self.checkpoints.append(checkpoint)
        logger.info(f"Saved checkpoint at turn {self.current_turn} ({len(self.messages)} messages)")
        return checkpoint

    def load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Load state from a checkpoint.

        Args:
            checkpoint: Checkpoint dict with messages and metadata
        """
        self.messages = checkpoint["messages"].copy()
        self.current_turn = checkpoint["turn"]
        logger.info(f"Loaded checkpoint from turn {self.current_turn} ({len(self.messages)} messages)")

    def resume_from_messages(self, messages: list[dict], turn: int = 0) -> None:
        """Resume execution from a list of messages.

        Args:
            messages: Message history to resume from
            turn: Turn number (for tracking purposes)
        """
        self.messages = messages.copy()
        self.current_turn = turn
        logger.info(f"Resumed from turn {turn} with {len(messages)} messages")

    def run_continued(self, max_turns: int | None = None) -> tuple[str, str]:
        """Continue running from current state without resetting messages.

        Args:
            max_turns: Maximum number of additional turns to run (None = unlimited)

        Returns:
            Tuple of (exit_status, result)
        """
        start_turn = self.current_turn
        logger.info(f"Continuing execution from turn {start_turn}")

        from minisweagent.agents.default import NonTerminatingException, TerminatingException

        while True:
            # Check turn limit
            if max_turns is not None and (self.current_turn - start_turn) >= max_turns:
                logger.info(f"Reached max_turns limit ({max_turns})")
                return "MaxTurnsReached", f"Reached {max_turns} additional turns"

            try:
                self.step()
            except NonTerminatingException as e:
                self.add_message("user", str(e))
            except TerminatingException as e:
                self.add_message("user", str(e))
                return type(e).__name__, str(e)

    def run(self, task: str, **kwargs) -> tuple[str, str]:
        """Override run to initialize turn counter."""
        self.current_turn = 0
        self.checkpoints = []
        return super().run(task, **kwargs)

    def get_checkpoint_at_turn(self, turn: int) -> dict[str, Any] | None:
        """Get checkpoint at specific turn.

        Args:
            turn: Turn number to retrieve

        Returns:
            Checkpoint dict or None if not found
        """
        for cp in self.checkpoints:
            if cp["turn"] == turn:
                return cp
        return None

    def save_checkpoint_to_file(self, path: Path, checkpoint: dict[str, Any] | None = None) -> None:
        """Save checkpoint to a JSON file.

        Args:
            path: Path to save checkpoint
            checkpoint: Checkpoint to save (defaults to current state)
        """
        if checkpoint is None:
            checkpoint = self.save_checkpoint()

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(checkpoint, f, indent=2)
        logger.info(f"Saved checkpoint to file: {path}")

    @classmethod
    def load_checkpoint_from_file(cls, path: Path) -> dict[str, Any]:
        """Load checkpoint from a JSON file.

        Args:
            path: Path to checkpoint file

        Returns:
            Checkpoint dict
        """
        with open(path) as f:
            checkpoint = json.load(f)
        logger.info(f"Loaded checkpoint from file: {path}")
        return checkpoint

    @classmethod
    def load_from_trajectory(cls, traj_path: Path, turn: int | None = None) -> dict[str, Any]:
        """Load checkpoint from a trajectory file.

        Args:
            traj_path: Path to trajectory (.traj.json) file
            turn: Specific turn to extract (None = latest/full trajectory)

        Returns:
            Checkpoint dict with messages and metadata
        """
        with open(traj_path) as f:
            traj = json.load(f)

        messages = traj["messages"]

        # If turn is specified, truncate messages to that turn
        # Each turn typically has 2 messages: assistant (action) + user (observation)
        # Plus initial system + user (task) messages
        if turn is not None:
            # Calculate message index: system(1) + user_task(1) + turn * 2 (assistant + user per turn)
            max_idx = 2 + turn * 2
            messages = messages[:max_idx]
            actual_turn = turn
        else:
            # Calculate turn from messages
            # (total_messages - 2 initial) / 2 messages per turn
            actual_turn = max(0, (len(messages) - 2) // 2)

        checkpoint = {
            "turn": actual_turn,
            "messages": messages,
            "model_cost": traj.get("info", {}).get("model_stats", {}).get("instance_cost", 0.0),
            "model_calls": traj.get("info", {}).get("model_stats", {}).get("api_calls", 0),
            "original_trajectory": str(traj_path),
        }

        logger.info(f"Loaded checkpoint from trajectory {traj_path} at turn {actual_turn}")
        return checkpoint


def explore_branches(
    agent_class,
    model,
    env,
    checkpoint: dict[str, Any],
    num_branches: int,
    max_turns_per_branch: int | None = None,
    **agent_kwargs,
) -> list[tuple[str, str, list[dict], dict[str, Any]]]:
    """Explore multiple branches from a checkpoint.

    Creates multiple agent instances from the same checkpoint and runs them
    to explore different possible trajectories (requires model with temperature > 0).

    Args:
        agent_class: Agent class to instantiate
        model: Model instance (will be reused across branches)
        env: Environment instance (will be reused across branches)
        checkpoint: Checkpoint dict to branch from
        num_branches: Number of branches to explore
        max_turns_per_branch: Max turns to run each branch (None = unlimited)
        **agent_kwargs: Additional kwargs for agent initialization

    Returns:
        List of (exit_status, result, messages, stats) tuples for each branch
    """
    branches = []
    logger.info(f"Exploring {num_branches} branches from turn {checkpoint['turn']}")

    for i in range(num_branches):
        logger.info(f"Starting branch {i+1}/{num_branches}")

        # Create new agent instance
        branch_agent = agent_class(model, env, **agent_kwargs)
        branch_agent.resume_from_messages(checkpoint["messages"], checkpoint["turn"])

        # Run from checkpoint
        try:
            exit_status, result = branch_agent.run_continued(max_turns=max_turns_per_branch)
        except Exception as e:
            logger.error(f"Branch {i+1} failed: {e}")
            exit_status, result = "Error", str(e)

        # Collect stats
        stats = {
            "branch_id": i,
            "exit_status": exit_status,
            "turns_taken": branch_agent.current_turn - checkpoint["turn"],
            "total_turns": branch_agent.current_turn,
            "model_cost": branch_agent.model.cost - checkpoint.get("model_cost", 0),
            "model_calls": branch_agent.model.n_calls - checkpoint.get("model_calls", 0),
        }

        branches.append((exit_status, result, branch_agent.messages.copy(), stats))
        logger.info(f"Branch {i+1} completed: {exit_status} ({stats['turns_taken']} turns)")

    return branches

# Memory Experiments for SWE-Bench

This directory contains experimental scripts for SWE-Bench evaluation with **checkpoint/replay/branching** capabilities using the **MemoryAgent**.

## Overview

The MemoryAgent extends the base DefaultAgent with the ability to:

1. **Save checkpoints** at any turn during execution
2. **Resume/replay** from any saved checkpoint
3. **Branch and explore** multiple possible trajectories from the same state
4. **Try different contexts** and see how different LLM actions affect outcomes

This enables experiments like:
- Analyzing agent behavior at specific decision points
- Comparing different action sequences from the same state
- Understanding the impact of different prompts/contexts on agent success

## Scripts

### `run_baseline.sh`

Runs standard SWE-Bench evaluation without memory features.

```bash
./experiments/run_baseline.sh --instance 0 --model gpt-4o-nano
```

**Options:**
- `--subset SUBSET` - SWE-Bench subset (default: lite)
- `--split SPLIT` - Dataset split (default: dev)
- `--instance, -i ID` - Instance ID or index (default: 0)
- `--model, -m MODEL` - Model to use (default: claude-3-5-sonnet-20241022)
- `--output, -o DIR` - Output directory (default: ./results/baseline)
- `--config, -c CONFIG` - Config file (default: extra/swebench.yaml)

### `run_memory.sh`

Runs SWE-Bench evaluation with memory features in three modes.

#### Mode 1: Checkpoint

Save checkpoints at every turn:

```bash
./experiments/run_memory.sh --mode checkpoint --instance 0
```

This creates:
- `{instance_id}.traj.json` - Full trajectory
- `{instance_id}_checkpoints/turn_{N}.json` - Checkpoint at each turn N

#### Mode 2: Replay

Resume execution from a specific turn:

```bash
./experiments/run_memory.sh --mode replay --instance 0 --checkpoint-turn 5
```

This:
- Loads the state at turn 5
- Continues execution from that point
- Creates a new trajectory: `{instance_id}_replay_from_5.traj.json`

#### Mode 3: Branch

Explore multiple trajectories from a checkpoint:

```bash
./experiments/run_memory.sh --mode branch --instance 0 --checkpoint-turn 3 --num-branches 5
```

This:
- Loads the state at turn 3
- Runs 5 different branches (with sampling to get different actions)
- Saves all branches to `{instance_id}_branches_from_3/`
- Creates a summary showing which branches succeeded

**Options:**
- `--mode MODE` - Operation mode: checkpoint, replay, or branch
- `--checkpoint-turn, -t N` - Turn to checkpoint/branch from
- `--num-branches, -n N` - Number of branches (branch mode, default: 3)
- `--max-turns N` - Max turns per branch (branch mode, default: 10)
- All options from `run_baseline.sh`

## Architecture

### MemoryAgent

Located in `src/minisweagent/agents/memory.py`

Key methods:
- `save_checkpoint()` - Save current state
- `load_checkpoint(checkpoint)` - Load saved state
- `resume_from_messages(messages, turn)` - Resume from message list
- `run_continued(max_turns)` - Continue from current state

### Checkpoint Format

```json
{
  "turn": 5,
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."},
    {"role": "user", "content": "Observation: ..."}
  ],
  "model_cost": 0.123,
  "model_calls": 5,
  "original_trajectory": "/path/to/trajectory.traj.json"
}
```

### Utilities

`src/minisweagent/run/utils/load.py` provides:
- `load_trajectory(path)` - Load trajectory file
- `create_checkpoint_from_trajectory(path, turn)` - Extract checkpoint
- `save_checkpoint(checkpoint, path)` - Save checkpoint
- `load_checkpoint(path)` - Load checkpoint
- Helper functions for message manipulation

## Example Workflows

### Workflow 1: Find where agent fails and retry

```bash
# 1. Run with checkpoints
./experiments/run_memory.sh --mode checkpoint --instance 42

# 2. Inspect trajectory to find where it went wrong (e.g., turn 7)
#    (use the inspector or check the trajectory file)

# 3. Explore different actions from that turn
./experiments/run_memory.sh --mode branch --instance 42 --checkpoint-turn 7 --num-branches 10
```

### Workflow 2: Compare different models from same state

```bash
# 1. Run with one model and save checkpoints
./experiments/run_memory.sh --mode checkpoint --instance 0 --model gpt-4o-nano

# 2. Continue from turn 5 with a different model
./experiments/run_memory.sh --mode replay --instance 0 --checkpoint-turn 5 --model gpt-4o

# 3. Compare the trajectories
```

### Workflow 3: Programmatic branching in Python

```python
from pathlib import Path
from minisweagent.agents.memory import MemoryAgent, explore_branches
from minisweagent.run.utils.load import create_checkpoint_from_trajectory
from minisweagent.models import get_model
from minisweagent.environments import get_environment

# Load checkpoint from trajectory
checkpoint = create_checkpoint_from_trajectory(
    Path("results/memory/instance_0.traj.json"),
    turn=5
)

# Setup model and environment
model = get_model("gpt-4o-nano", {"temperature": 0.7})
env = get_environment("docker", {...})

# Explore 10 branches
branches = explore_branches(
    MemoryAgent,
    model,
    env,
    checkpoint,
    num_branches=10,
    max_turns_per_branch=20
)

# Analyze results
for i, (exit_status, result, messages, stats) in enumerate(branches):
    print(f"Branch {i}: {exit_status} - {stats['turns_taken']} turns")
```

## Understanding Turn Structure

Messages are organized as:

```
Turn 0: system + user_task (before any action)
Turn 1: + assistant_action_1 + user_observation_1
Turn 2: + assistant_action_2 + user_observation_2
...
```

Each turn after 0 adds 2 messages:
- Assistant message (with bash command)
- User message (with observation/result)

## Configuration

The experiments use the same config as standard SWE-Bench evaluation:
- Default: `src/minisweagent/config/extra/swebench.yaml`
- Key settings: `step_limit`, `cost_limit`, system/instance templates

For branching experiments, ensure your model config includes:
- `temperature > 0` to get different actions on each branch
- Otherwise all branches will produce identical results

## Output Structure

```
results/memory/
├── instance_0.traj.json                    # Full trajectory
├── instance_0_checkpoints/                 # Checkpoints directory
│   ├── turn_1.json
│   ├── turn_2.json
│   └── ...
├── instance_0_replay_from_5.traj.json      # Replayed trajectory
└── instance_0_branches_from_3/             # Branch exploration
    ├── branch_0.json
    ├── branch_1.json
    ├── branch_2.json
    └── summary.json
```

## Use Cases

1. **Debugging**: Find exactly where the agent makes wrong decisions
2. **Analysis**: Compare how different actions from the same state lead to different outcomes
3. **Optimization**: Test different prompts/contexts without running from scratch
4. **Research**: Study agent decision-making and action sequences
5. **Ensemble**: Combine results from multiple branches

## Notes

- **Model temperature**: For branching, use temperature > 0 to get diverse actions
- **Environment state**: Current implementation reuses the same environment; for true independence, create separate environments per branch
- **Costs**: Branching can be expensive; use `--max-turns` to limit cost per branch
- **Checkpoints**: Auto-saved every turn by default; customize with `checkpoint_interval` parameter

## Future Enhancements

Possible additions:
- [ ] Best-first search / beam search from checkpoints
- [ ] Automatic scoring/ranking of branches
- [ ] Environment state snapshotting (not just message history)
- [ ] Multi-step lookahead planning
- [ ] Checkpoint-based reinforcement learning

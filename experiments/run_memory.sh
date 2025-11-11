#!/bin/bash
# Memory Agent SWE-Bench evaluation with checkpoint/replay/branching
# This script demonstrates:
# 1. Running with checkpoints saved at each turn
# 2. Loading a checkpoint and replaying from a specific turn
# 3. Branching to explore different actions from the same state

set -e

# Default parameters
MODE="checkpoint"  # checkpoint, replay, or branch
SUBSET="lite"
SPLIT="dev"
INSTANCE="0"
MODEL="gpt-4o-nano"  # Using gpt5-nano as requested
OUTPUT_DIR="./results/memory"
CONFIG="extra/swebench.yaml"
CHECKPOINT_TURN=""
NUM_BRANCHES=3
MAX_TURNS_PER_BRANCH=10

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --mode)
            MODE="$2"
            shift 2
            ;;
        --subset)
            SUBSET="$2"
            shift 2
            ;;
        --split)
            SPLIT="$2"
            shift 2
            ;;
        --instance|-i)
            INSTANCE="$2"
            shift 2
            ;;
        --model|-m)
            MODEL="$2"
            shift 2
            ;;
        --output|-o)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --config|-c)
            CONFIG="$2"
            shift 2
            ;;
        --checkpoint-turn|-t)
            CHECKPOINT_TURN="$2"
            shift 2
            ;;
        --num-branches|-n)
            NUM_BRANCHES="$2"
            shift 2
            ;;
        --max-turns)
            MAX_TURNS_PER_BRANCH="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Modes:"
            echo "  checkpoint - Run agent and save checkpoints at each turn"
            echo "  replay     - Load checkpoint and replay from specific turn"
            echo "  branch     - Load checkpoint and explore multiple branches"
            echo ""
            echo "Options:"
            echo "  --mode MODE              Operation mode: checkpoint, replay, or branch (default: checkpoint)"
            echo "  --subset SUBSET          SWE-Bench subset (default: lite)"
            echo "  --split SPLIT            Dataset split (default: dev)"
            echo "  --instance, -i ID        Instance ID or index (default: 0)"
            echo "  --model, -m MODEL        Model to use (default: gpt-4o-nano)"
            echo "  --output, -o DIR         Output directory (default: ./results/memory)"
            echo "  --config, -c CONFIG      Config file (default: extra/swebench.yaml)"
            echo "  --checkpoint-turn, -t N  Turn to checkpoint/branch from (for replay/branch modes)"
            echo "  --num-branches, -n N     Number of branches to explore (for branch mode, default: 3)"
            echo "  --max-turns N            Max turns per branch (for branch mode, default: 10)"
            echo "  --help, -h               Show this help message"
            echo ""
            echo "Examples:"
            echo "  # Run with checkpoints"
            echo "  $0 --mode checkpoint --instance 0"
            echo ""
            echo "  # Replay from turn 5"
            echo "  $0 --mode replay --instance 0 --checkpoint-turn 5"
            echo ""
            echo "  # Explore 5 branches from turn 3"
            echo "  $0 --mode branch --instance 0 --checkpoint-turn 3 --num-branches 5"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "================================"
echo "Memory Agent SWE-Bench Evaluation"
echo "================================"
echo "Mode: $MODE"
echo "Subset: $SUBSET"
echo "Split: $SPLIT"
echo "Instance: $INSTANCE"
echo "Model: $MODEL"
echo "Output: $OUTPUT_DIR"
echo "Config: $CONFIG"
if [ -n "$CHECKPOINT_TURN" ]; then
    echo "Checkpoint Turn: $CHECKPOINT_TURN"
fi
if [ "$MODE" = "branch" ]; then
    echo "Num Branches: $NUM_BRANCHES"
    echo "Max Turns per Branch: $MAX_TURNS_PER_BRANCH"
fi
echo "================================"

# Run the appropriate mode
case $MODE in
    checkpoint)
        echo "Running in CHECKPOINT mode - saving state at each turn..."
        python experiments/memory_experiment.py \
            --mode checkpoint \
            --subset "$SUBSET" \
            --split "$SPLIT" \
            --instance "$INSTANCE" \
            --model "$MODEL" \
            --config "$CONFIG" \
            --output "$OUTPUT_DIR"
        ;;
    replay)
        if [ -z "$CHECKPOINT_TURN" ]; then
            echo "Error: --checkpoint-turn required for replay mode"
            exit 1
        fi
        echo "Running in REPLAY mode - resuming from turn $CHECKPOINT_TURN..."
        python experiments/memory_experiment.py \
            --mode replay \
            --subset "$SUBSET" \
            --split "$SPLIT" \
            --instance "$INSTANCE" \
            --model "$MODEL" \
            --config "$CONFIG" \
            --output "$OUTPUT_DIR" \
            --checkpoint-turn "$CHECKPOINT_TURN"
        ;;
    branch)
        if [ -z "$CHECKPOINT_TURN" ]; then
            echo "Error: --checkpoint-turn required for branch mode"
            exit 1
        fi
        echo "Running in BRANCH mode - exploring $NUM_BRANCHES branches from turn $CHECKPOINT_TURN..."
        python experiments/memory_experiment.py \
            --mode branch \
            --subset "$SUBSET" \
            --split "$SPLIT" \
            --instance "$INSTANCE" \
            --model "$MODEL" \
            --config "$CONFIG" \
            --output "$OUTPUT_DIR" \
            --checkpoint-turn "$CHECKPOINT_TURN" \
            --num-branches "$NUM_BRANCHES" \
            --max-turns "$MAX_TURNS_PER_BRANCH"
        ;;
    *)
        echo "Error: Unknown mode '$MODE'"
        echo "Valid modes: checkpoint, replay, branch"
        exit 1
        ;;
esac

echo "================================"
echo "Memory agent evaluation completed!"
echo "Results saved to: $OUTPUT_DIR"
echo "================================"

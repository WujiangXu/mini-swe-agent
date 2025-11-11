#!/bin/bash
# Baseline SWE-Bench evaluation script
# Runs standard agent without memory/checkpoint features

set -e

# Default parameters
SUBSET="lite"
SPLIT="dev"
INSTANCE="0"
MODEL="claude-3-5-sonnet-20241022"
OUTPUT_DIR="./results/baseline"
CONFIG="extra/swebench.yaml"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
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
        --help|-h)
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --subset SUBSET      SWE-Bench subset (default: lite)"
            echo "  --split SPLIT        Dataset split (default: dev)"
            echo "  --instance, -i ID    Instance ID or index (default: 0)"
            echo "  --model, -m MODEL    Model to use (default: claude-3-5-sonnet-20241022)"
            echo "  --output, -o DIR     Output directory (default: ./results/baseline)"
            echo "  --config, -c CONFIG  Config file (default: extra/swebench.yaml)"
            echo "  --help, -h           Show this help message"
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

# Run evaluation
echo "================================"
echo "Running Baseline SWE-Bench Evaluation"
echo "================================"
echo "Subset: $SUBSET"
echo "Split: $SPLIT"
echo "Instance: $INSTANCE"
echo "Model: $MODEL"
echo "Output: $OUTPUT_DIR"
echo "Config: $CONFIG"
echo "================================"

python -m minisweagent.run.extra.swebench_single \
    --subset "$SUBSET" \
    --split "$SPLIT" \
    --instance "$INSTANCE" \
    --model "$MODEL" \
    --config "$CONFIG" \
    --output "$OUTPUT_DIR/instance_${INSTANCE}.traj.json" \
    --exit-immediately

echo "================================"
echo "Baseline evaluation completed!"
echo "Trajectory saved to: $OUTPUT_DIR/instance_${INSTANCE}.traj.json"
echo "================================"

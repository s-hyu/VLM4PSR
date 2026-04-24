# VLM4PSR

VLM4PSR is a visual-language-model pipeline for PSR pallet structure recognition, including:
- raw VLM inference (zero-shot / few-shot)
- split-image inference and merge strategy
- RAG-assisted inference
- evaluation, comparison, and report generation

## Repository Structure

- `VLM_scripts/`: core inference scripts (few-shot, RAG, split-and-merge, Gemini, etc.)
- `experiments/`: reproducible evaluation/analysis pipeline and prompts
- `data/json/`: structure GT/index JSON files and additional annotation JSON
- `docs/images/`: lightweight figures used by this README

## Metrics Comparison

The following figure shows component-wise and structure accuracy across several model settings:

![Component-wise and Structure Accuracy](docs/images/metrics.png)

## Example (viz_cropped)

Input image (`viz_cropped`):

![viz_cropped](docs/images/viz_cropped.png)

Ground truth:
- rows: `4`
- cols: `2`
- layers: `3`

## Quick Start

For runnable experiment commands and evaluation workflow, see:
- `experiments/README.md`

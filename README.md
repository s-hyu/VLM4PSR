# VLM4PSR

VLM4PSR is a visual-language-model pipeline for PSR pallet structure recognition, including:
- raw VLM inference (zero-shot / few-shot)
- split-image inference and merge strategy
- RAG-assisted inference
- evaluation, comparison, and report generation

## Repository Structure

- `VLM_scripts/`: core inference scripts (few-shot, RAG, split-and-merge, Gemini, etc.)
- `experiments/`: reproducible evaluation/analysis pipeline and prompts
- `cropped_images_structure_*.json`, `full_images_structure_*.json`: structure GT/index files
- `docs/images/`: lightweight figures used by this README

## Metrics Comparison

The following figure shows component-wise and structure accuracy across several model settings:

![Component-wise and Structure Accuracy](docs/images/metrics.png)

## Quick Start

For runnable experiment commands and evaluation workflow, see:
- `experiments/README.md`

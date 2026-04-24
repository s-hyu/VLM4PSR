# VLM4PSR GitHub 上传清单（不上传原始/批量图片）

## 目标
只上传可复现实验流程所需的代码与配置，不上传大规模图片与本地环境文件。

## 建议上传（核心）
- `VLM_scripts/`
  - `VLM_scripts/Few_shots/run_qwen_fewshot.py`
  - `VLM_scripts/RAG/embed_images.py`
  - `VLM_scripts/RAG/rag_infer_qwen.py`
  - `VLM_scripts/collect_eval_cropped_images.py`
  - `VLM_scripts/run_gemini_vlm.py`
  - `VLM_scripts/run_qwen3_halves_and_merge.py`
  - `VLM_scripts/split_eval_cropped_images.py`
- `experiments/`
  - `experiments/README.md`
  - `experiments/*.py`
  - `experiments/prompts/psr_structure_zero_shot.txt`
  - `experiments/requirements.txt`
- 结构标注/索引（小体积 JSON，可用于复现实验）
  - `data/json/cropped_images_structure_*.json`
  - `data/json/full_images_structure_*.json`
- 如你希望保留历史结果对比，可上传：
  - `vlm_anno/*.json`
  - `data/json/gemini_vlm_anno.json`

## 不建议上传（本次重点排除）
- 全量图片数据（非常大）
  - `psr_v2/cropped_images/images/`
  - `psr_v2/cropped_images/train_images/`
  - `psr_v2/cropped_images/validate_images/`
  - `psr_v2/cropped_images/evaluate_images/`
  - `psr_v2/cropped_images/halves/`
  - `psr_v2/full_images/images/`
- 另一个数据副本
  - `psr_data-master/psr_data/data/`
- 本地环境与缓存
  - `.venv/`
  - `.hf_cache/`
  - `**/__pycache__/`
  - `*.pyc`

## 可选上传（README示意图）
建议新建一个轻量目录：`docs/images/`，仅放 3~8 张用于流程说明的小图。
- 例如：
  - 1 张数据流程图（手动画或导出图）
  - 2~4 张样例输入图片
  - 1~2 张结果可视化截图（指标表/错误样例）

不要把 `psr_v2` 下成千上万张原图直接放进仓库。

## 建议新增根目录 .gitignore（下一步执行）
建议至少包含：
- `.venv/`
- `.hf_cache/`
- `.vscode/`
- `**/__pycache__/`
- `*.pyc`
- `psr_v2/cropped_images/images/`
- `psr_v2/cropped_images/train_images/`
- `psr_v2/cropped_images/validate_images/`
- `psr_v2/cropped_images/evaluate_images/`
- `psr_v2/cropped_images/halves/`
- `psr_v2/full_images/images/`
- `psr_data-master/psr_data/data/`

## 当前体量复盘（用于决策）
- `.venv` 约 `7.2G`
- `psr_v2` 约 `1.2G`
- `psr_data-master` 约 `1.1G`
- 图片总数约 `5614` 张

## 推荐上传策略
1. 先提交代码与配置（不含数据图像）。
2. README 中用 `docs/images/` 的少量示意图说明流程。
3. 如果未来要共享数据，改用外部下载链接（网盘/数据仓库），不要直接入 Git。

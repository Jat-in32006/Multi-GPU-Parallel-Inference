# Real-weight run (R1)

- Operator: Gauree Hatkar
- Kaggle account: `gaureehatkar2`
- Session start/end (UTC): 2026-12-08 05:05 to 05:26 (as recorded by the run handoff)
- Hardware: Kaggle GPU T4 x2, torch 2.11.0+cu130, NCCL 2.28.9
- Repository revision: exact Kaggle checkout SHA was not captured; available checkout is `beaafe6d885abb1ca91c0ed2507a748022b96418`
- Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, fp16, downloaded from Hugging Face
- Command:

  ```bash
  python bench/run_all.py --gpus 2 --arch llama --model-path TinyLlama/TinyLlama-1.1B-Chat-v1.0 --dtype fp16 --batch 8 --seq 512 --batch-sweep 1 8 16 --seq-sweep 128 512 --micro 1 2 4 --new-tokens 32 --skip tests libs --out results/realmodel --label realmodel
  ```

- Shapes present in the records: b1 s512, b8 s128, b8 s512, b16 s512; TP/PP micro-batch configurations vary by shape.
- Not present: b1 s128 and b16 s128.
- Session log: not saved as a separate file; the downloaded Kaggle notebook contains the visible run output.


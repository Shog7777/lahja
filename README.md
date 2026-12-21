# لهجة · Lahja

Arabic banking-intent classification (77 intents). Trained on MSA and Palestinian, tested on five varieties, three of them never seen in training.

**Status: in progress.** The LoRA model, the Saudi adaptation curve, repeated seeds and the ONNX export are not reported yet.

| Accuracy, % | MSA | Palestinian | Saudi | Moroccan | Tunisian |
|---|---|---|---|---|---|
| Qwen3-4B, prompt only (250 messages per test) | 45.2 | 34.4 | 40.4 | 31.2 | 37.2 |
| TF-IDF + linear SVM | 87.8 | 85.9 | 72.9 | 61.9 | 44.2 |
| CAMeLBERT, fine-tuned (one seed) | 90.7 | 88.9 | 81.6 | 71.8 | 49.8 |

In the released validation file, 96.6% of the source questions also appear in the training file as a paraphrase or translation. Training and validation are therefore split again by source question (`src/lahja/data.py`). The same SVM drops from 92.9% to 88.8% on validation, close to its test accuracy.

Data: [ArBanking77](https://github.com/SinaLab/ArBanking77), Sina Lab, Birzeit University, CC BY-SA 4.0 (Jarrar et al., 2023). Base model: CAMeLBERT-mix (Apache-2.0). Code: MIT.

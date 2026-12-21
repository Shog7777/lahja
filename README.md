# لهجة · Lahja

[![CI](https://github.com/Shog7777/lahja/actions/workflows/ci.yml/badge.svg)](https://github.com/Shog7777/lahja/actions/workflows/ci.yml)

A bank's customer writes «وين بطاقتي؟ طلبتها من أسبوع». Which of 77 requests is it? Lahja fine-tunes Arabic models for this task and measures the part that usually goes unreported: what happens when customers write in a dialect the model never saw.

![Accuracy of four models on five varieties of Arabic](docs/results.png)

## Results

All models are trained on Modern Standard Arabic (MSA) and Palestinian. Saudi, Moroccan and Tunisian appear only in the tests.

| Accuracy, % | MSA | Palestinian | Saudi | Moroccan | Tunisian |
|---|---|---|---|---|---|
| Qwen3-4B, prompt only | 45.2 | 34.4 | 40.4 | 31.2 | 37.2 |
| TF-IDF + linear SVM | 87.8 | 85.9 | 72.9 | 61.9 | 44.2 |
| Qwen3-0.6B + LoRA | 88.3 | 84.0 | 73.7 | 61.7 | 41.3 |
| **CAMeLBERT fine-tuned** | **90.8** | **88.8** | **81.3** | **71.5** | **46.5** |

- **Test on dialects, not only on the training varieties.** On MSA the SVM is 3 points behind CAMeLBERT. On Saudi it is 8 behind.
- **Bigger was not better.** Qwen3-0.6B has 5.5 times the parameters of CAMeLBERT and took 44 minutes to train against 7, and it only matched the SVM.
- **Tunisian does not work.** No model reaches 50% on average, and CAMeLBERT varies from 43 to 50 between seeds.

CAMeLBERT is the mean of three seeds, which stay within one point everywhere except Tunisian. The other models are one run. The prompt-only model saw 250 messages per test, so its numbers carry about ±6 points. Macro F1 and intervals are in [results/](results).

### How many Saudi examples close the gap?

![Accuracy on Saudi messages against the number of Saudi training examples](docs/saudi_curve.png)

Five labelled Saudi messages per intent (385 in total) lift accuracy on unseen Saudi messages from 82.2% to 84.8%, and twenty lift it to 86.6%. Training for the same time without Saudi messages gives 82.5%, so the gain comes from the dialect data.

### When should a person take over?

Messages with confidence below 0.92 go to a person. The threshold was picked on validation data, aiming for 97% accuracy on what is handled automatically.

| | Handled automatically | Accuracy on those |
|---|---|---|
| MSA | 77% | 97.5% |
| Palestinian | 73% | 97.3% |
| Saudi | 62% | 94.9% |
| Moroccan | 50% | 94.8% |
| Tunisian | 25% | 87.1% |

The 97% target holds only for the varieties in the training data. On new dialects the model is overconfident, so each dialect needs its own check.

## The released validation file leaks

[ArBanking77](https://github.com/SinaLab/ArBanking77) translates each English question into several Arabic versions. 96.6% of the source questions in the validation file also have a version in the training file, so validation accuracy mostly measures recall of known questions.

I pooled the two files and split them again by source question. The same SVM fell from 92.9% to 88.8% on validation, close to its 87.8% on the MSA test. The test files do not have this problem: 0.4% of their source questions appear in training. The few messages that repeat word for word are removed. Code: [data.py](src/lahja/data.py), full counts: [results/data.json](results/data.json).

## Use it

The [release](https://github.com/Shog7777/lahja/releases/latest) has the model as an 8-bit ONNX file: 110 MB instead of 437, about 12 ms per message on a laptop CPU, and no PyTorch.

```bash
pip install -e .
# unzip lahja-onnx.zip into models/lahja-onnx, then:
uvicorn lahja.api:app
```

```bash
curl -s localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"texts": ["وين بطاقتي؟ طلبتها من اسبوع وما وصلت"]}'
```

Each reply has the intent, the confidence, the top three intents and `needs_review`. With Docker:

```bash
docker build -t lahja .
docker run -p 8000:8000 -v "$PWD/models/lahja-onnx:/model:ro" lahja
```

Quantizing with one scale per weight matrix cost about 3 points on a sample of 1,000 Saudi messages and almost nothing on MSA. One scale per channel removed the loss (82.7% after, 82.5% before). It would have been missed if only MSA had been checked.

## Reproduce

Runs on one 4 GB GPU.

```bash
pip install -e ".[train,dev]"
python scripts/prepare_data.py       # downloads ArBanking77
python scripts/train_baseline.py
python scripts/train.py camelbert    # also: --seed 1, --seed 2, qwen-lora
python scripts/analyze.py            # review threshold, common confusions
python scripts/saudi_curve.py
python scripts/export.py
python scripts/zero_shot.py --per-test 250   # needs a llama.cpp server with Qwen3-4B
python scripts/plot.py
pytest
```

## Limits

- The messages are translations of English bank questions, not real customer messages. Real ones have more typos, longer text and mixed languages.
- The model always picks one of the 77 intents. A greeting or an unrelated message also gets a label, so `needs_review` matters.
- Some intents overlap. "Change PIN" labelled as "forgot passcode" is the most common Saudi error.
- Hyperparameters were common defaults, not searched. A tuned Qwen could do better.
- The Saudi adaptation test uses one fixed set of 1,386 messages. Distinct source questions are inferred from the order of the file, because the dataset does not publish them for Saudi.

## Sources and licenses

- **Data:** ArBanking77, Sina Lab, Birzeit University, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Jarrar et al., [ArBanking77: Intent Detection Neural Model and a New Dataset in Modern and Dialectical Arabic](http://www.jarrar.info/publications/JBKEG23.pdf), ArabicNLP 2023. The files in `results/*_predictions.csv` contain its messages and keep that license.
- **Base models:** [CAMeLBERT-mix](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-mix) and [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B), both Apache-2.0.
- **Code:** [MIT](LICENSE). The released model is trained on ArBanking77 and is shared under CC BY-SA 4.0.

# Veridian: Real-Time Neural Confabulation Radar

A live "hallucination meter" for a language model. Veridian reads the model's **internal activations while it writes an answer**, scores every token, and can pause generation to retrieve or abstain, instead of checking the text after the fact.

![Veridian interface](assets/interface.png)

*Top: a well-known fact with steady, high confidence. Bottom: an answer that accepts a false premise ("the capital of Kochi"). Tokens are shaded red (low confidence) to green (high). The bottom example also shows that the monitor does not catch every wrong answer.*

## How it works

1. A small open-weight LLM (Qwen2.5-1.5B-Instruct) writes an answer one token at a time.
2. At each token we read the hidden states of selected layers (16, 18, 20).
3. Linear probes, trained on short factual questions labeled correct or wrong, score the hidden states.
4. Platt scaling calibrates the score, and a moving average turns it into a live confidence trace.
5. A threshold-and-patience policy pauses generation when confidence stays low, then retrieves from Wikipedia or abstains.
6. A Gradio page shows the trace as a colored overlay under the streaming text.

No extra generations are needed: the probe only reads activations the model already computes.

## Results so far

| Measurement | Value |
|---|---|
| Ensemble probe AUROC (layers 16, 18, 20) | 0.736 |
| ECE, raw probe output | 0.181 |
| ECE, after Platt scaling | 0.103 |
| Comparison with softmax / entropy baselines | Pending |
| Wrong answers stopped vs. correct answers stopped | Pending |
| Answer correctness, monitoring ON vs. OFF | Pending |

**The end-to-end ON-versus-OFF evaluation is not finished, so this repository does not claim that Veridian improves answer correctness.** See the paper in `docs/` for details and limitations.

## Repository layout

```
veridian.py                      importable module (stream scores, ask with stop policy)
notebooks/veridian_train.ipynb   builds the dataset, trains probes, calibrates, evaluates
notebooks/veridian_demo.ipynb    loads the saved probe and launches the live Gradio demo
probe/                           put veridian_probe.joblib here
docs/                            research paper (PDF + LaTeX source) and project guide
assets/                          screenshots
requirements.txt
```

## Quick start

**Option A: Google Colab (free T4 GPU).** Open `notebooks/veridian_demo.ipynb`, set Runtime > T4 GPU, put `veridian_probe.joblib` in your Drive at `MyDrive/veridian/`, and run the cells.

**Option B: as a Python module** (GPU recommended):

```bash
pip install -r requirements.txt
```

```python
from veridian import Veridian

v = Veridian("probe/veridian_probe.joblib")

for token, raw, smooth in v.stream("Who wrote Hamlet?"):
    print(f"{token!r:15} confidence={smooth:.2f}")

print(v.ask("Which river flows through Ulm?", mode="retrieve"))   # or mode="abstain"
```

Use `device="cpu"` if you have no GPU (slow).

## Retraining

Run `notebooks/veridian_train.ipynb` on a GPU runtime. It samples TriviaQA questions, splits them **by question** (not by token) into train, validation and test, runs a layer sweep, calibrates, and saves `veridian_probe.joblib`.

## Limitations

- One small model and one domain (short factual questions); a probe is tied to the model, layer and prompt it was trained on.
- Answer labels come from alias matching, which is noisy.
- The probe may partly learn question difficulty rather than token-level fabrication.
- A readable signal is not proof that the model "knows" it is wrong; this is not a causal claim.
- Retrieval uses the first Wikipedia hit and can be irrelevant.

## References

1. Azaria & Mitchell, *The Internal State of an LLM Knows When It's Lying*, 2023. https://arxiv.org/abs/2304.13734
2. Marks & Tegmark, *The Geometry of Truth*, 2023. https://arxiv.org/abs/2310.06824
3. Kadavath et al., *Language Models (Mostly) Know What They Know*, 2022. https://arxiv.org/abs/2207.05221

## Team

Prince Agarwal, Aniket Hedde, Soham Khochare, Nived Mohan
Guided by Ms. Ashwini Biradar, Department of Computer Science and Engineering (AIML), PCET's Pimpri Chinchwad University.

## License

Add a license of your choice (for example MIT) via GitHub: Add file > Create new file > `LICENSE`.

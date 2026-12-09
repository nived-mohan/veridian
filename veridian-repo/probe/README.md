# Trained probe

Put `veridian_probe.joblib` in this folder (created by `notebooks/veridian_train.ipynb`).

The file holds the linear probe, the Platt calibrator, the layer choice, and the threshold and patience.
It only works with **Qwen/Qwen2.5-1.5B-Instruct** and the same system prompt used in training.
It is stored with scikit-learn's joblib, so load it with a compatible scikit-learn version
(record the version you trained with, for example `import sklearn; print(sklearn.__version__)`).

Do not commit `data.pkl`. It is large and is only needed to retrain.

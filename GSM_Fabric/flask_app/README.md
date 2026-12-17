# GSM Flask app — retired

The standalone Flask GSM app (`app.py`, `templates/index.html`, `static/style.css`) and its HTTP clients
(`model_switch_utility.py`, `model_comparison.py`, `../test/test_flask_model.py`) were removed when GSM estimation was
integrated into the BWorth Streamlit app. Local copies are kept in `backups/gsm_flask_ui_removed/` (gitignored).

GSM inference now lives in `inference/gsm/` and runs inside the main app:

```bash
streamlit run app/streamlit_app.py           # one photo -> composition + GSM
python -m inference.gsm.predict IMAGE        # GSM only, from the command line
```

The integrated module reproduces the Flask app's PyTorch path exactly (EfficientNet-B3, `../Model/best_model (1).pt`,
352×352 bilinear resize, ImageNet normalisation, raw g/m² output). The CatBoost path was not carried over.

Still here: the checkpoint/scaler inspection scripts, `extract_fabric_features.py` (hand-crafted features, kept for
experiments; not used by the CNN), `config.json` / `requirements.txt` / `RUN_WITH_UV_VENV.md` / `ARCHITECTURE_DIAGRAMS.md`
(they describe the retired app), and `uploads/` (images uploaded through the old app).

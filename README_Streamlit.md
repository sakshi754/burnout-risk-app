# Burnout-Aware Assistant (Streamlit)

This app predicts burnout risk and explains the prediction with SHAP.

## Repo structure

```
.
├── app.py
├── BurnoutProject.py
├── train_model.py
├── burnout_model.pkl
└── requirements.txt
```

> If you do not want to commit `burnout_model.pkl`, run `python train_model.py` on Streamlit Cloud by using **"Deploy → Advanced settings → Post deploy script"** or by using a small **"Rebuild model"** button in the app.

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Push this folder to a **new public GitHub repo**.
2. Go to **share.streamlit.io** → **New app**.
3. Connect your GitHub and pick: `repo` / `main` branch / `app.py`.
4. In **Advanced settings**:
   - **Python version**: 3.11 (or 3.10).
   - **Dependencies file**: `requirements.txt`.
   - (Optional) **Post deploy script**: `python train_model.py` to recreate the model on the server.
5. Click **Deploy**.

### Keeping the model file

- If your app loads `burnout_model.pkl` with:
  ```python
  import pathlib
  model = joblib.load(pathlib.Path(__file__).with_name("burnout_model.pkl"))
  ```
  make sure the file is in the repo root (same level as `app.py`).

### Common fixes

- **No module named X** → add it to `requirements.txt`.
- **File not found: burnout_model.pkl** → either commit the file or run `train_model.py` on deploy.
- **SHAP plots not showing** → call `st.pyplot(plt.gcf())` right after generating the plot.


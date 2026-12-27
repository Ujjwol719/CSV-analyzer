# DataLens AI (Streamlit)

Python 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then add your Gemini key
streamlit run app.py
```

The key is optional. Without it, everything works except AI analysis and free-form chat.
To try the app, upload `sample_data/test_dataset.csv`.

Contributors: Ujjwol Parajuli and Krishal Karna.

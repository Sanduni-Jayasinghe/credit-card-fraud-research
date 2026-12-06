# Credit Card Fraud Detection — Research Dashboard

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Create and activate a virtual environment (recommended):

   **Windows**
   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

5. Start Streamlit:
   ```bash
   streamlit run app.py
   ```

Streamlit will print a local URL, normally http://localhost:8501.

## Deploy with GitHub + Streamlit Community Cloud

1. Create a GitHub repository for this dashboard.
2. Upload `app.py` and `requirements.txt` to the repository root.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Select **Create app**, choose your repository, branch, and `app.py`.
5. Deploy. Streamlit Cloud will install packages from `requirements.txt`.

## Important research-data check

The dashboard uses the experimental values supplied in the conversation. Before publishing or presenting, cross-check every number, threshold, label-refinement round, and test-set definition against the final notebook and report. In particular, ensure the later-test fraud total and the false-alert operating points are described consistently.

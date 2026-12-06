## Run locally

1. Install Python 3.10 or newer.
2. Open Command Prompt (CMD) in the project folder.
3. Create a virtual environment:

   ```cmd
   py -m venv .venv
   ```

4. Activate the virtual environment:

   ```cmd
   .venv\Scripts\activate.bat
   ```

5. Install the required dependencies:

   ```cmd
   pip install -r requirements.txt
   ```

6. Run the Streamlit dashboard:

   ```cmd
   streamlit run app.py
   ```

7. Open the local URL printed in CMD, normally:

   http://localhost:8501

## Deploy with GitHub + Streamlit Community Cloud

1. Create a GitHub repository for this dashboard.
2. Upload `app.py` and `requirements.txt` to the repository root.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Select **Create app**, choose your repository, branch, and `app.py`.
5. Deploy. Streamlit Cloud will install packages from `requirements.txt`.

## Important research-data check

The dashboard uses the experimental values supplied in the conversation. Before publishing or presenting, cross-check every number, threshold, label-refinement round, and test-set definition against the final notebook and report. In particular, ensure the later-test fraud total and the false-alert operating points are described consistently.
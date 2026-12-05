
# Product Review Tagging Pipeline (Streamlit + spaCy)

A rule-based, pattern-driven NLP pipeline and interactive Streamlit dashboard for tagging Indian e-commerce product reviews (mobile phones & electronics).

## Repository Structure
- `app.py` — Full Streamlit web application (single review tester, batch CSV/scraper tagging, live dictionary editor, pie/bar charts, and 100-sample precision audit).
- `tag_dictionary.json` — Customizable JSON mapping between attribute tags and keyword phrases.
- `requirements.txt` — Python dependencies including `spaCy` and `en_core_web_sm`.

## Deploy on Streamlit Community Cloud
1. Push `app.py`, `tag_dictionary.json`, and `requirements.txt` to a GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **Create app**, select your repository, branch (`main`), and main file (`app.py`), then click **Deploy!**.

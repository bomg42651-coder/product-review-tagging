import json
import re
import time
import pandas as pd
import requests
import seaborn as sns
import matplotlib.pyplot as plt
import spacy
from bs4 import BeautifulSoup
from spacy.matcher import Matcher, PhraseMatcher
from nltk.stem import PorterStemmer
import streamlit as st

st.set_page_config(
    page_title="Product Review Tagging Dashboard",
    page_icon="🏷️",
    layout="wide",
)

EMOJI_AND_SYMBOL_RE = re.compile(
    r"["
    r"\U0001F300-\U0001FAFF"
    r"\U00002600-\U000027BF"
    r"₹$€£¥•★☆✓✗→←↑↓~^`|\\/<>={}\[\]()\"+*#@&%_"
    r"]+",
    flags=re.UNICODE,
)

NEGATION_WORDS = {"not", "no", "never", "hardly", "barely", "scarcely", "without", "n't"}

POLARITY_FLIP = {
    "Good Packaging": None,
    "Fast Delivery": "Late Delivery",
    "Late Delivery": "Fast Delivery",
    "Bad Sound Quality": None,
    "Battery Issue": None,
}

SAMPLE_REVIEWS = [
    {"review_text": "Phone arrived super fast in 2 days! Packaging was bubble wrapped and neat.", "rating": 5},
    {"review_text": "Delivery delayed by 6 days and battery drains very fast while gaming.", "rating": 2},
    {"review_text": "Sound quality is terrible at high volume, distortion is noticeable.", "rating": 2},
    {"review_text": "Not good battery backup, barely lasts half a day on 5G.", "rating": 2},
    {"review_text": "Good battery life and crisp sound quality, though box came slightly dented.", "rating": 4},
    {"review_text": "Came late than promised, earbuds battery doesn't last more than 2 hours.", "rating": 2},
    {"review_text": "Not a bad sound quality for this budget, fast delivery too!", "rating": 4},
]


@st.cache_resource
def load_nlp_tools():
    try:
        nlp_model = spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download
        download("en_core_web_sm")
        nlp_model = spacy.load("en_core_web_sm")
    return nlp_model, PorterStemmer()


nlp, stemmer = load_nlp_tools()


def load_default_dictionary(filepath: str = "tag_dictionary.json") -> dict[str, list[str]]:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def preprocess_review(text: str) -> dict[str, str]:
    text = str(text).lower()
    text = EMOJI_AND_SYMBOL_RE.sub(" ", text)
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    clean_text = re.sub(r"\s+", " ", text).strip()

    tokens = [tok.strip("'") for tok in clean_text.split() if tok.strip("'")]
    stemmed_text = " ".join(stemmer.stem(tok) for tok in tokens)
    return {"clean_text": clean_text, "stemmed_text": stemmed_text}


class ReviewTagger:
    def __init__(self, tag_dict: dict[str, list[str]], nlp_model):
        self.nlp = nlp_model
        self.tag_dict = tag_dict
        self.phrase_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self.dep_matcher = Matcher(self.nlp.vocab)

        for tag, phrases in self.tag_dict.items():
            patterns = [self.nlp.make_doc(p.lower()) for p in phrases if p.strip()]
            if patterns:
                self.phrase_matcher.add(tag, patterns)

        self.dep_matcher.add(
            "NEGATED_ATTR",
            [[{"DEP": "neg"}, {"OP": "*"}, {"POS": {"IN": ["ADJ", "NOUN", "VERB"]}}]],
        )

    def _is_negated(self, doc, start_idx: int, end_idx: int) -> bool:
        window_start = max(0, start_idx - 4)
        for tok in doc[window_start:start_idx]:
            if tok.lower_ in NEGATION_WORDS or tok.dep_ == "neg":
                return True

        for tok in doc[start_idx:end_idx]:
            if any(child.dep_ == "neg" or child.lower_ in NEGATION_WORDS for child in tok.children):
                return True
            if tok.head.dep_ == "neg" or tok.head.lower_ in NEGATION_WORDS:
                return True

        return False

    def predict_tags(self, clean_text: str) -> list[str]:
        if not clean_text:
            return []

        doc = self.nlp(clean_text)
        matches = self.phrase_matcher(doc)
        predicted: set[str] = set()

        for match_id, start, end in matches:
            raw_tag = self.nlp.vocab.strings[match_id]
            explicit_neg_phrase = any(
                w in doc[start:end].text.lower().split()
                for w in {"not", "poor", "bad", "terrible", "late", "delayed"}
            )
            negated = False if explicit_neg_phrase else self._is_negated(doc, start, end)

            if negated:
                flipped = POLARITY_FLIP.get(raw_tag)
                if flipped:
                    predicted.add(flipped)
            else:
                predicted.add(raw_tag)

        return sorted(predicted)


def scrape_flipkart_reviews(product_review_url: str, max_reviews: int = 100) -> pd.DataFrame:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }
    records = []
    page = 1
    max_reviews = min(max_reviews, 1000)

    while len(records) < max_reviews:
        sep = "&" if "?" in product_review_url else "?"
        url = f"{product_review_url}{sep}page={page}"
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code != 200:
            break

        soup = BeautifulSoup(resp.text, "html.parser")
        review_blocks = soup.select("div.col.EPCmJX, div._27M-vq, div.t-ZTKy")
        if not review_blocks:
            break

        found_on_page = 0
        for block in review_blocks:
            if len(records) >= max_reviews:
                break
            text_el = (
                block.select_one("div.ZmyHeo > div > div, div.t-ZTKy > div > div")
                or block.select_one("div.t-ZTKy")
            )
            rating_el = block.select_one("div.XQDdHH, div._3LWZlK")
            review_text = text_el.get_text(" ", strip=True) if text_el else ""
            rating_raw = rating_el.get_text(strip=True) if rating_el else ""

            if review_text:
                rating_match = re.search(r"[1-5]", rating_raw)
                rating = int(rating_match.group()) if rating_match else None
                records.append({"review_text": review_text, "rating": rating})
                found_on_page += 1

        if found_on_page == 0:
            break
        page += 1
        time.sleep(0.8)

    df = pd.DataFrame(records).drop_duplicates(subset=["review_text"]).head(max_reviews)
    return df[["review_text", "rating"]] if not df.empty else pd.DataFrame(columns=["review_text", "rating"])


def evaluate_precision(df: pd.DataFrame, pred_col: str = "predicted_tags", truth_col: str = "true_tags") -> dict:
    def parse_truth(val):
        if isinstance(val, list):
            return [t.strip() for t in val if str(t).strip()]
        if pd.isna(val) or not str(val).strip():
            return []
        sep = "|" if "|" in str(val) else ","
        return [t.strip() for t in str(val).split(sep) if t.strip()]

    tp = fp = fn = 0
    fp_rows = []
    for idx, row in df.iterrows():
        preds = set(row[pred_col] or [])
        truths = set(parse_truth(row[truth_col]))
        row_fp = sorted(preds - truths)
        tp += len(preds & truths)
        fp += len(preds - truths)
        fn += len(truths - preds)
        if row_fp:
            fp_rows.append({
                "index": idx,
                "review_text": row["review_text"],
                "predicted_tags": sorted(preds),
                "true_tags": sorted(truths),
                "false_positives": row_fp,
            })

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "false_positives_df": pd.DataFrame(fp_rows),
    }


def render_charts(df: pd.DataFrame):
    exploded = df.explode("predicted_tags").dropna(subset=["predicted_tags"])
    counts = exploded["predicted_tags"].value_counts()

    if counts.empty:
        st.info("No matching tags were detected in the current dataset.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    bar_df = counts.reset_index()
    bar_df.columns = ["Tag", "Count"]
    sns.barplot(data=bar_df, x="Count", y="Tag", hue="Tag", palette="viridis", legend=False, ax=axes[0])
    axes[0].set_title("Tag Frequency (Bar Chart)")
    axes[0].set_xlabel("Number of Mentions")
    axes[0].set_ylabel("Attribute Tag")

    axes[1].pie(
        counts.values,
        labels=[f"{t} ({c})" for t, c in zip(counts.index, counts.values)],
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    axes[1].set_title("Tag Distribution Share (Pie Chart)")

    plt.tight_layout()
    st.pyplot(fig)


# ---------------- SESSION STATE & SIDEBAR DICTIONARY EDITOR ----------------
if "tag_dict" not in st.session_state:
    st.session_state.tag_dict = load_default_dictionary()

st.sidebar.header("Customizable Tag Dictionary")
selected_tag = st.sidebar.selectbox("Select existing tag", list(st.session_state.tag_dict.keys()))
new_phrases_input = st.sidebar.text_input("Add phrases (comma-separated)", placeholder="e.g., heating issue, battery swelling")
if st.sidebar.button("Add Phrases to Tag") and new_phrases_input.strip():
    existing = set(st.session_state.tag_dict[selected_tag])
    existing.update(p.strip().lower() for p in new_phrases_input.split(",") if p.strip())
    st.session_state.tag_dict[selected_tag] = sorted(existing)
    st.sidebar.success(f"Updated '{selected_tag}'")

new_tag_name = st.sidebar.text_input("Or create new tag", placeholder="e.g., Camera Quality")
new_tag_phrases = st.sidebar.text_input("New tag phrases (comma-separated)", placeholder="e.g., blurry camera, poor camera")
if st.sidebar.button("Create New Tag") and new_tag_name.strip() and new_tag_phrases.strip():
    st.session_state.tag_dict[new_tag_name.strip()] = sorted(
        {p.strip().lower() for p in new_tag_phrases.split(",") if p.strip()}
    )
    st.sidebar.success(f"Added new tag '{new_tag_name.strip()}'")

with st.sidebar.expander("View / Download Active Dictionary JSON"):
    st.json(st.session_state.tag_dict)
    st.download_button(
        "Download tag_dictionary.json",
        data=json.dumps(st.session_state.tag_dict, indent=2),
        file_name="tag_dictionary.json",
        mime="application/json",
    )

# ---------------- MAIN DASHBOARD UI ----------------
st.title("Product Review Tagging Pipeline")
st.caption("Rule-based & pattern-driven NLP using spaCy PhraseMatcher, dependency negation handling, and customizable tag dictionaries.")

tagger = ReviewTagger(st.session_state.tag_dict, nlp)

tab1, tab2, tab3 = st.tabs(["Single Review Tester", "Batch Dataset & Visuals", "100-Sample Precision Audit"])

with tab1:
    st.subheader("Test Individual Customer Review")
    sample_text = st.text_area(
        "Enter or paste a customer review:",
        value="Not a bad sound quality for this budget, fast delivery too!",
        height=100,
    )
    if st.button("Analyze Review", type="primary"):
        prep = preprocess_review(sample_text)
        tags = tagger.predict_tags(prep["clean_text"])
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Preprocessed Clean Text:**")
            st.code(prep["clean_text"])
            st.markdown("**Stemmed Text:**")
            st.code(prep["stemmed_text"])
        with col2:
            st.markdown("**Predicted Tags:**")
            if tags:
                for t in tags:
                    st.success(t)
            else:
                st.warning("No matching attribute tags detected.")

with tab2:
    st.subheader("Batch Review Processing & Tag Frequency Charts")
    source_mode = st.radio(
        "Choose Data Source:",
        ["Built-in Sample Reviews", "Upload CSV Dataset", "Scrape Flipkart Review URL (<= 1,000)"],
        horizontal=True,
    )

    raw_df = None
    if source_mode == "Built-in Sample Reviews":
        raw_df = pd.DataFrame(SAMPLE_REVIEWS)
    elif source_mode == "Upload CSV Dataset":
        uploaded = st.file_uploader("Upload CSV with review text & rating columns", type=["csv"])
        if uploaded:
            df_up = pd.read_csv(uploaded)
            text_col = next((c for c in df_up.columns if "review" in c.lower() or "text" in c.lower()), df_up.columns[0])
            rate_col = next((c for c in df_up.columns if "rating" in c.lower() or "star" in c.lower()), None)
            raw_df = pd.DataFrame({
                "review_text": df_up[text_col].astype(str),
                "rating": df_up[rate_col] if rate_col else None,
            }).dropna(subset=["review_text"]).head(1000)
    else:
        url_input = st.text_input("Paste Flipkart product reviews URL:")
        limit = st.slider("Max reviews to scrape", min_value=20, max_value=1000, value=100, step=20)
        if st.button("Scrape Reviews") and url_input.strip():
            with st.spinner("Scraping Flipkart reviews..."):
                raw_df = scrape_flipkart_reviews(url_input.strip(), max_reviews=limit)

    if raw_df is not None and not raw_df.empty:
        prep_df = raw_df["review_text"].apply(preprocess_review).apply(pd.Series)
        result_df = pd.concat([raw_df.reset_index(drop=True), prep_df], axis=1)
        result_df["predicted_tags"] = result_df["clean_text"].apply(tagger.predict_tags)

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Reviews Processed", len(result_df))
        tagged_count = (result_df["predicted_tags"].str.len() > 0).sum()
        m2.metric("Reviews with >= 1 Tag", f"{tagged_count} ({tagged_count / len(result_df):.0%})")
        total_mentions = result_df["predicted_tags"].str.len().sum()
        m3.metric("Total Tag Mentions", int(total_mentions))

        render_charts(result_df)

        display_df = result_df[["review_text", "rating", "clean_text", "predicted_tags"]].copy()
        display_df["predicted_tags_str"] = display_df["predicted_tags"].apply(lambda x: ", ".join(x))
        st.dataframe(display_df[["review_text", "rating", "clean_text", "predicted_tags_str"]], use_container_width=True)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Download Tagged Reviews (CSV)",
                data=display_df[["review_text", "rating", "clean_text", "predicted_tags_str"]]
                .rename(columns={"predicted_tags_str": "predicted_tags"})
                .to_csv(index=False),
                file_name="tagged_reviews.csv",
                mime="text/csv",
            )
        with dl2:
            st.download_button(
                "Download Tagged Reviews (JSON)",
                data=display_df[["review_text", "rating", "clean_text", "predicted_tags"]].to_json(orient="records", indent=2),
                file_name="tagged_reviews.json",
                mime="application/json",
            )

with tab3:
    st.subheader("100-Sample Precision Validation (>= 80% Target)")
    st.write("Upload a labeled CSV containing `review_text` and `true_tags` (comma- or pipe-separated) to verify pipeline precision.")
    eval_file = st.file_uploader("Upload Labeled Test CSV (e.g., 100 samples)", type=["csv"], key="eval_csv")
    if eval_file:
        eval_df = pd.read_csv(eval_file)
        if "review_text" in eval_df.columns and "true_tags" in eval_df.columns:
            eval_df["clean_text"] = eval_df["review_text"].apply(lambda x: preprocess_review(x)["clean_text"])
            eval_df["predicted_tags"] = eval_df["clean_text"].apply(tagger.predict_tags)
            metrics = evaluate_precision(eval_df)

            c1, c2, c3 = st.columns(3)
            c1.metric("Precision (Target >= 80%)", f"{metrics['precision']:.1%}")
            c2.metric("Recall", f"{metrics['recall']:.1%}")
            c3.metric("F1 Score", f"{metrics['f1']:.1%}")

            if not metrics["false_positives_df"].empty:
                st.warning("False Positive Cases (Refine tag_dictionary.json using these rows):")
                st.dataframe(metrics["false_positives_df"], use_container_width=True)
            else:
                st.success("Zero false positives detected on this test set!")
        else:
            st.error("CSV must contain 'review_text' and 'true_tags' columns.")

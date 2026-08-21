# Amazon Reviews — Sentiment Analysis

## Overview

This project analyzes Amazon product reviews to understand customer sentiment using Natural Language Processing (NLP). Review text is cleaned, tokenized, and scored using the VADER sentiment lexicon to classify each review as **Positive**, **Negative**, or **Neutral**. The NRC emotion lexicon is then used to identify specific emotions (such as joy, trust, anger, and sadness) expressed in the review text.

The project combines a Jupyter notebook that performs the full exploratory and NLP analysis with a Flask web dashboard that visualizes sentiment and rating patterns and lets a user test the sentiment classifier on their own text.

This is a lexicon-based sentiment analysis project — it does not use a trained or supervised machine learning model. Sentiment is derived directly from VADER's rule-based scoring, and emotions are derived from NRC lexicon word matches.

---

## Objectives

- Understand the structure and quality of the Amazon reviews dataset
- Clean and prepare review text for NLP analysis
- Tokenize review text and remove stopwords
- Apply VADER sentiment scoring to classify reviews as Positive, Negative, or Neutral
- Apply the NRC emotion lexicon to identify emotions expressed in review text
- Compare sentiment classifications against original star ratings
- Analyze the relationship between sentiment, emotion, and product ratings
- Visualize sentiment and emotion distributions
- Build a web dashboard to present the results interactively

---

## Dataset

- **File:** `1429_1.csv`
- **Original size:** 34,660 rows × 21 columns
- Contains Amazon product and review information, including product name, brand, category, review rating, review text and title, helpful votes, recommendation status, review date, and reviewer details.

**Data quality notes (from the notebook's inspection):**

- No duplicate rows were found.
- `reviews.text` was missing in 1 row; `reviews.rating` was missing in 33 rows.
- Several columns were almost entirely empty and not used in the analysis, including `reviews.userCity`, `reviews.userProvince`, `reviews.didPurchase`, and `reviews.id`.
- `reviews.dateAdded` was missing in roughly 31% of rows.

**After cleaning** (removing rows with missing review text):

- 34,659 rows retained.
- A focused analysis subset was created using the columns `name`, `reviews.date`, `reviews.numHelpful`, `reviews.rating`, and `reviews.text`, to which engineered NLP and sentiment/emotion columns were added.

---

## Key Analysis Performed

- Dataset structure, data type, and missing-value inspection
- Duplicate record check
- Validation of key variables (rating, helpful votes, review text, review date)
- Review text cleaning and normalization
- Tokenization and stopword removal
- VADER sentiment scoring and classification
- Sentiment distribution analysis
- Sentiment vs. product rating comparison (counts and percentages)
- Correlation between product rating and sentiment score
- NRC emotion lexicon scoring across 8 core emotions plus positive/negative word counts
- Emotion distribution analysis and emotion patterns across product ratings
- Correlation between product rating and individual emotions
- Manual testing of the sentiment classifier on example reviews

---

## NLP / Sentiment Analysis Methodology

Review text is processed through the following pipeline before sentiment scoring:

1. Convert text to lowercase
2. Remove URLs and HTML tags
3. Remove punctuation
4. Normalize whitespace
5. Tokenize the cleaned text
6. Remove English stopwords
7. Rejoin the filtered tokens into processed text

**Sentiment scoring** is performed using **VADER (Valence Aware Dictionary and sEntiment Reasoner)**, a lexicon and rule-based sentiment analysis tool. VADER produces a compound score for each review, which is used for classification.

**Emotion scoring** is performed using the **NRC Emotion Lexicon** (via the `nrclex` package), which maps words in the processed review text to eight core emotions — anger, anticipation, disgust, fear, joy, sadness, surprise, and trust — along with general positive and negative word counts.

---

## Sentiment Classification

The VADER compound score is converted into three categories:

| Compound Score | Sentiment |
|---|---|
| ≥ 0.05 | Positive |
| ≤ -0.05 | Negative |
| Between -0.05 and 0.05 | Neutral |

---

## Results / Findings

**Rating distribution:** The dataset is dominated by high ratings — the average product rating is **4.58**, with 5-star and 4-star reviews making up the large majority of records.

**Sentiment distribution:** Of the 34,660 analyzed reviews:

- **31,230** classified as Positive
- **1,881** classified as Negative
- **1,549** classified as Neutral

Positive sentiment strongly dominates, consistent with the high proportion of 4- and 5-star ratings.

**Sentiment vs. rating:** Sentiment becomes increasingly positive as star rating increases — for example, 1-star reviews are roughly 41% negative and 44% positive by sentiment, while 5-star reviews are about 93% positive and only 3% negative. The correlation between product rating and VADER compound score is **0.31**, a weak-to-moderate positive relationship — indicating that star rating and review text sentiment capture related but distinct signals.

**Emotion patterns:** Across all reviews, *positive*, *joy*, *anticipation*, and *trust* are the most frequently detected emotional signals, while *disgust* and *anger* are the least frequent. Negative emotions consistently decrease as product rating increases — for example, average *negative*, *anger*, *disgust*, and *sadness* scores are all higher for 1-star reviews than for 5-star reviews. Of these, *negative* (-0.12) and *anger* (-0.12) show the strongest (though still weak) negative correlation with rating.

**Classifier testing:** The classifier was manually tested on three example reviews and correctly identified each:

| Review | Compound Score | Result |
|---|---|---|
| "I absolutely love this product! It works perfectly and is amazing." | 0.93 | Positive |
| "This product is terrible. It stopped working and I am very disappointed." | -0.81 | Negative |
| "The product arrived today." | 0.00 | Neutral |

---

## Web Dashboard

`app.py` runs a Flask dashboard that loads the dataset, scores every review with VADER, and displays:

- Total review count and average rating
- Positive, Negative, and Neutral review counts
- A bar chart of rating distribution (1–5 stars)
- A bar chart of sentiment distribution
- A line chart of sentiment counts across each star rating
- A live **review analyzer** — a text box where a user can type any review and instantly see its VADER compound score and sentiment classification

Charts are rendered client-side with **Chart.js**, and the page itself is served as a single templated HTML page (no separate template files).

---

## Technologies Used

- Python
- Pandas
- NumPy
- NLTK (stopwords, tokenization, and VADER lexicon data)
- VADER Sentiment Analysis
- NRCLex (NRC Emotion Lexicon)
- Matplotlib
- Flask
- HTML / CSS / JavaScript
- Chart.js
- Jupyter Notebook

---

## Project Structure

```text
Amazon_Reviews_Sentiment_Analysis/
│
├── 1429_1.csv
├── SENTIMENT_ANALYSIS.ipynb
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

1. Clone or download the project folder.
2. Open a terminal in the project directory (Windows example below).

```bash
python -m venv venv
venv\Scripts\activate
```

3. Install the dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```
---

## How to Run the Notebook

The required Python packages are installed through `requirements.txt`.

Then open the notebook:

```bash
jupyter notebook SENTIMENT_ANALYSIS.ipynb
```

Run the cells in order. The first code cell downloads the required NLTK data (`vader_lexicon`, `punkt`, `punkt_tab`, `stopwords`).

---

## How to Run the Flask Web Application

With the dependencies from `requirements.txt` installed, and `1429_1.csv` in the same folder as `app.py`, run:

```bash
python app.py
```

Then open a browser and go to:

```text
http://127.0.0.1:5000
```

The first request downloads the VADER lexicon (via NLTK) if it isn't already cached locally.

---

## Testing

The sentiment classifier was tested with three manually written reviews covering a clearly positive, a clearly negative, and a neutral case. All three were classified correctly, confirming that the compound-score thresholds behave as expected on straightforward inputs. This is not an automated test suite — it is a manual sanity check performed within the notebook.

---

## Future Improvements

- Add automated unit tests for the text-cleaning and classification functions
- Allow the dashboard to filter charts by product or by date range
- Extend the emotion analysis with word-level breakdowns (e.g., which words most often drive negative classifications)
- Deploy the Flask dashboard so it can be viewed without running it locally

---

## Author

**Mantasha Shadab**
B.Tech Computer Science & Engineering
Jamia Hamdard University
from flask import Flask, render_template_string, request
import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer


# ============================================================
# Flask App
# ============================================================

app = Flask(__name__)


# ============================================================
# NLTK Setup
# ============================================================

nltk.download("vader_lexicon", quiet=True)

sia = SentimentIntensityAnalyzer()


# ============================================================
# Load Dataset
# ============================================================

df = pd.read_csv("1429_1.csv")

df["reviews.rating"] = pd.to_numeric(
    df["reviews.rating"],
    errors="coerce"
)

df["reviews.text"] = df["reviews.text"].fillna("")


# ============================================================
# Sentiment Analysis
# ============================================================

df["compound_score"] = df["reviews.text"].apply(
    lambda text: sia.polarity_scores(str(text))["compound"]
)


def classify_sentiment(score):

    if score >= 0.05:
        return "Positive"

    elif score <= -0.05:
        return "Negative"

    else:
        return "Neutral"


df["sentiment"] = df["compound_score"].apply(
    classify_sentiment
)


# ============================================================
# Dashboard
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    # --------------------------------------------------------
    # Dataset Statistics
    # --------------------------------------------------------

    total_reviews = len(df)

    average_rating = df["reviews.rating"].mean()

    positive_reviews = (
        df["sentiment"] == "Positive"
    ).sum()

    negative_reviews = (
        df["sentiment"] == "Negative"
    ).sum()

    neutral_reviews = (
        df["sentiment"] == "Neutral"
    ).sum()


    # --------------------------------------------------------
    # Rating Distribution
    # --------------------------------------------------------

    rating_counts = (
        df["reviews.rating"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    rating_labels = list(rating_counts.keys())
    rating_values = list(rating_counts.values())


    # --------------------------------------------------------
    # Sentiment Distribution
    # --------------------------------------------------------

    sentiment_counts = (
        df["sentiment"]
        .value_counts()
        .reindex(
            ["Positive", "Negative", "Neutral"],
            fill_value=0
        )
        .to_dict()
    )

    sentiment_labels = list(sentiment_counts.keys())
    sentiment_values = list(sentiment_counts.values())


    # --------------------------------------------------------
    # Sentiment vs Rating
    # --------------------------------------------------------

    sentiment_rating = pd.crosstab(
        df["reviews.rating"],
        df["sentiment"]
    )

    sentiment_rating = sentiment_rating.reindex(
        columns=["Negative", "Neutral", "Positive"],
        fill_value=0
    )

    sentiment_rating_labels = (
        sentiment_rating.index
        .astype(str)
        .tolist()
    )

    sentiment_rating_data = {
        column: sentiment_rating[column].tolist()
        for column in sentiment_rating.columns
    }


    # --------------------------------------------------------
    # Analyze User Review
    # --------------------------------------------------------

    review_text = ""
    review_result = ""
    review_score = None

    if request.method == "POST":

        review_text = request.form.get(
            "review",
            ""
        ).strip()

        if review_text:

            review_score = sia.polarity_scores(
                review_text
            )["compound"]

            if review_score >= 0.05:
                review_result = "Positive 😊"

            elif review_score <= -0.05:
                review_result = "Negative 😞"

            else:
                review_result = "Neutral 😐"


    # ========================================================
    # HTML Dashboard
    # ========================================================

    return render_template_string(
        """
<!DOCTYPE html>

<html>

<head>

    <meta charset="UTF-8">

    <meta name="viewport"
          content="width=device-width, initial-scale=1.0">

    <title>
        Amazon Reviews Sentiment Analysis
    </title>


    <!-- Chart.js -->

    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>


    <!-- ====================================================
         CSS
         ==================================================== -->

    <style>

        * {
            box-sizing: border-box;
        }


        body {

            font-family: Arial, sans-serif;

            background: #f5f7fb;

            margin: 0;

            padding: 40px;

            color: #222;
        }


        h1 {

            text-align: center;

            font-size: 46px;

            margin-bottom: 10px;
        }


        .subtitle {

            text-align: center;

            color: #666;

            font-size: 20px;

            margin-bottom: 45px;
        }


        /* =================================================
           Statistics Cards
           ================================================= */

        .cards {

            display: flex;

            gap: 25px;

            justify-content: center;

            flex-wrap: wrap;

            margin-bottom: 40px;
        }


        .card {

            background: white;

            padding: 35px 25px;

            width: 250px;

            border-radius: 15px;

            text-align: center;

            box-shadow:
                0 4px 15px rgba(0,0,0,0.08);
        }


        .card h2 {

            margin: 0;

            font-size: 38px;
        }


        .card p {

            color: #666;

            font-size: 18px;

            margin-top: 18px;
        }


        /* =================================================
           Sections
           ================================================= */

        .section {

            background: white;

            margin: 35px auto;

            padding: 35px;

            max-width: 1100px;

            border-radius: 15px;

            box-shadow:
                0 4px 15px rgba(0,0,0,0.08);
        }


        .section h2 {

            font-size: 30px;

            margin-top: 0;

            margin-bottom: 30px;
        }


        /* =================================================
           Tables
           ================================================= */

        table {

            width: 100%;

            border-collapse: collapse;
        }


        th,
        td {

            padding: 15px;

            border-bottom:
                1px solid #ddd;

            text-align: center;

            font-size: 17px;
        }


        th {

            background: #f0f2f6;

            font-weight: bold;
        }


        /* =================================================
           Charts
           ================================================= */

        .chart-container {

            position: relative;

            width: 100%;

            height: 450px;
        }


        /* =================================================
           Review Analyzer
           ================================================= */

        textarea {

            width: 100%;

            padding: 15px;

            border:
                1px solid #ccc;

            border-radius: 10px;

            font-family: Arial, sans-serif;

            font-size: 16px;

            resize: vertical;

            min-height: 130px;
        }


        textarea:focus {

            outline: none;

            border-color: #555;
        }


        .analyze-button {

            margin-top: 15px;

            padding: 13px 28px;

            border: none;

            border-radius: 8px;

            background: #222;

            color: white;

            font-size: 16px;

            cursor: pointer;
        }


        .analyze-button:hover {

            background: #444;
        }


        .result {

            margin-top: 25px;

            padding: 25px;

            background: #f0f2f6;

            border-radius: 10px;

            text-align: center;
        }


        .result h3 {

            margin-top: 0;

            font-size: 20px;
        }


        .result-sentiment {

            font-size: 28px;

            font-weight: bold;
        }


        .score {

            color: #666;

            font-size: 17px;
        }


        /* =================================================
           Footer
           ================================================= */

        footer {

            text-align: center;

            margin-top: 50px;

            padding: 25px;

            color: #666;

            font-size: 15px;
        }


        /* =================================================
           Responsive Design
           ================================================= */

        @media (max-width: 768px) {

            body {

                padding: 20px;
            }


            h1 {

                font-size: 32px;
            }


            .subtitle {

                font-size: 16px;
            }


            .section {

                padding: 20px;
            }


            .chart-container {

                height: 350px;
            }
        }

    </style>

</head>


<body>


    <!-- ====================================================
         Header
         ==================================================== -->

    <h1>
        📊 Amazon Reviews Sentiment Analysis
    </h1>


    <p class="subtitle">

        Interactive analysis of Amazon customer
        reviews, ratings and sentiment.

    </p>


    <!-- ====================================================
         Statistics Cards
         ==================================================== -->

    <div class="cards">


        <div class="card">

            <h2>
                {{ total_reviews }}
            </h2>

            <p>
                Total Reviews
            </p>

        </div>


        <div class="card">

            <h2>
                {{ average_rating }}
            </h2>

            <p>
                Average Rating
            </p>

        </div>


        <div class="card">

            <h2>
                {{ positive_reviews }}
            </h2>

            <p>
                Positive Reviews
            </p>

        </div>


        <div class="card">

            <h2>
                {{ negative_reviews }}
            </h2>

            <p>
                Negative Reviews
            </p>

        </div>


    </div>


    <!-- ====================================================
         Rating Distribution Table
         ==================================================== -->

    <div class="section">

        <h2>
            ⭐ Rating Distribution
        </h2>


        <table>

            <tr>

                <th>
                    Rating
                </th>

                <th>
                    Number of Reviews
                </th>

            </tr>


            {% for rating, count in rating_counts.items() %}

            <tr>

                <td>
                    {{ rating }}
                </td>

                <td>
                    {{ count }}
                </td>

            </tr>

            {% endfor %}

        </table>

    </div>


    <!-- ====================================================
         Rating Distribution Chart
         ==================================================== -->

    <div class="section">

        <h2>
            📊 Rating Distribution Chart
        </h2>


        <div class="chart-container">

            <canvas id="ratingChart"></canvas>

        </div>

    </div>


    <!-- ====================================================
         Sentiment Distribution Table
         ==================================================== -->

    <div class="section">

        <h2>
            😊 Sentiment Distribution
        </h2>


        <table>

            <tr>

                <th>
                    Sentiment
                </th>

                <th>
                    Number of Reviews
                </th>

            </tr>


            {% for sentiment, count in sentiment_counts.items() %}

            <tr>

                <td>
                    {{ sentiment }}
                </td>

                <td>
                    {{ count }}
                </td>

            </tr>

            {% endfor %}

        </table>

    </div>


    <!-- ====================================================
         Sentiment Distribution Chart
         ==================================================== -->

    <div class="section">

        <h2>
            😊 Sentiment Distribution Chart
        </h2>


        <div class="chart-container">

            <canvas id="sentimentChart"></canvas>

        </div>

    </div>


    <!-- ====================================================
         Sentiment vs Rating
         ==================================================== -->

    <div class="section">

        <h2>
            📈 Sentiment Across Product Ratings
        </h2>


        <div class="chart-container">

            <canvas id="sentimentRatingChart"></canvas>

        </div>

    </div>


    <!-- ====================================================
         Analyze Your Own Review
         ==================================================== -->

    <div class="section">

        <h2>
            🔍 Analyze Your Own Review
        </h2>


        <p>

            Enter a customer review below to
            determine its sentiment.

        </p>


        <form method="POST">


            <textarea
                name="review"
                placeholder="Example: This product is amazing and I really love it!"
            >{{ review_text }}</textarea>


            <button
                type="submit"
                class="analyze-button"
            >

                Analyze Review

            </button>


        </form>


        {% if review_result %}

        <div class="result">


            <h3>
                Analysis Result
            </h3>


            <div class="result-sentiment">

                {{ review_result }}

            </div>


            <p class="score">

                Compound Score:
                {{ "%.4f"|format(review_score) }}

            </p>


        </div>

        {% endif %}


    </div>


    <!-- ====================================================
         Footer
         ==================================================== -->

    <footer>

        Amazon Reviews Sentiment Analysis |
        CodeAlpha Data Analyst Internship

    </footer>


    <!-- ====================================================
         JavaScript / Charts
         ==================================================== -->

    <script>


        // ---------------------------------------------------
        // Rating Distribution Chart
        // ---------------------------------------------------

        const ratingLabels =
            {{ rating_labels | tojson }};

        const ratingValues =
            {{ rating_values | tojson }};


        new Chart(

            document.getElementById(
                "ratingChart"
            ),

            {

                type: "bar",

                data: {

                    labels: ratingLabels,

                    datasets: [{

                        label:
                            "Number of Reviews",

                        data:
                            ratingValues

                    }]

                },

                options: {

                    responsive: true,

                    maintainAspectRatio: false,

                    scales: {

                        y: {

                            beginAtZero: true,

                            title: {

                                display: true,

                                text:
                                    "Number of Reviews"

                            }

                        },

                        x: {

                            title: {

                                display: true,

                                text:
                                    "Product Rating"

                            }

                        }

                    }

                }

            }

        );


        // ---------------------------------------------------
        // Sentiment Distribution Chart
        // ---------------------------------------------------

        const sentimentLabels =
            {{ sentiment_labels | tojson }};

        const sentimentValues =
            {{ sentiment_values | tojson }};


        new Chart(

            document.getElementById(
                "sentimentChart"
            ),

            {

                type: "bar",

                data: {

                    labels: sentimentLabels,

                    datasets: [{

                        label:
                            "Number of Reviews",

                        data:
                            sentimentValues

                    }]

                },

                options: {

                    responsive: true,

                    maintainAspectRatio: false,

                    scales: {

                        y: {

                            beginAtZero: true,

                            title: {

                                display: true,

                                text:
                                    "Number of Reviews"

                            }

                        },

                        x: {

                            title: {

                                display: true,

                                text:
                                    "Sentiment"

                            }

                        }

                    }

                }

            }

        );


        // ---------------------------------------------------
        // Sentiment vs Rating Chart
        // ---------------------------------------------------

        const sentimentRatingLabels =
            {{ sentiment_rating_labels | tojson }};


        const sentimentRatingData =
            {{ sentiment_rating_data | tojson }};


        const sentimentRatingDatasets =
            Object.keys(
                sentimentRatingData
            ).map(

                sentiment => ({

                    label: sentiment,

                    data:
                        sentimentRatingData[
                            sentiment
                        ],

                    tension: 0.3,

                    fill: false

                })

            );


        new Chart(

            document.getElementById(
                "sentimentRatingChart"
            ),

            {

                type: "line",

                data: {

                    labels:
                        sentimentRatingLabels,

                    datasets:
                        sentimentRatingDatasets

                },

                options: {

                    responsive: true,

                    maintainAspectRatio: false,

                    scales: {

                        y: {

                            beginAtZero: true,

                            title: {

                                display: true,

                                text:
                                    "Number of Reviews"

                            }

                        },

                        x: {

                            title: {

                                display: true,

                                text:
                                    "Product Rating"

                            }

                        }

                    }

                }

            }

        );


    </script>


</body>

</html>
        """,

        # ----------------------------------------------------
        # Variables passed to HTML
        # ----------------------------------------------------

        total_reviews=total_reviews,

        average_rating=
            f"{average_rating:.2f}",

        positive_reviews=
            positive_reviews,

        negative_reviews=
            negative_reviews,

        neutral_reviews=
            neutral_reviews,

        rating_counts=
            rating_counts,

        sentiment_counts=
            sentiment_counts,

        rating_labels=
            rating_labels,

        rating_values=
            rating_values,

        sentiment_labels=
            sentiment_labels,

        sentiment_values=
            sentiment_values,

        sentiment_rating_labels=
            sentiment_rating_labels,

        sentiment_rating_data=
            sentiment_rating_data,

        review_text=
            review_text,

        review_result=
            review_result,

        review_score=
            review_score
    )


# ============================================================
# Run Application
# ============================================================

if __name__ == "__main__":

    app.run(debug=True)
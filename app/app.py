
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

from pathlib import Path


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Feedback Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "cleaned_data" / "processed_app_reviews.csv"
)


# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #F3F8EA;
}

.block-container {
    padding-top: 4rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background-color: #E7F0D9;
    border-right: 1px solid #D7E4C7;
}

[data-testid="stSidebar"] * {
    color: #29452C;
}

.dashboard-title {
    font-size: 28px;
    font-weight: 700;
    color: #263D27;
}

.dashboard-subtitle {
    color: #71816B;
    font-size: 13px;
    margin-bottom: 22px;
}

.section-title {
    color: #344B31;
    font-size: 17px;
    font-weight: 650;
    margin-bottom: 8px;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2EBD9;
    padding: 14px;
    border-radius: 10px;
}

[data-testid="stMetricLabel"] {
    color: #71816B;
}

[data-testid="stMetricValue"] {
    color: #304D2C;
}

div[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #E2EBD9;
    border-radius: 10px;
    padding: 8px;
}

.footer {
    text-align: center;
    color: #82917A;
    font-size: 12px;
    padding-top: 25px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_model_report():

    metrics = (
        pd.read_csv(
            BASE_DIR / "reports" / "final_test_metrics.csv"
        )
        .set_index("Metric")["Score"]
    )

    report = pd.read_csv(
        BASE_DIR / "reports" / "final_test_classification_report.csv",
        index_col=0
    )

    config = joblib.load(
        BASE_DIR / "models" / "model_config.joblib"
    )

    return metrics, report, config


try:
    df = load_data()

except Exception as e:
    st.error(f"Dataset loading failed: {e}")
    st.stop()


df["sentiment"] = (
    df["sentiment"]
    .astype(str)
    .str.strip()
    .str.lower()
)


# ==========================================
# LABELS AND COLOURS
# ==========================================

label_columns = [
    "usability",
    "performance",
    "user interface",
    "stability & reliability",
    "Enhancement Requests",
    "External Issues",
    "not related ux"
]

SENTIMENT_COLORS = {
    "positive": "#78B94A",
    "negative": "#527C35",
    "mixed": "#B8D99B"
}

available_labels = [
    col for col in label_columns if col in df.columns
]


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## Feedback Analytics")

    st.caption("CUSTOMER INTELLIGENCE")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Feedback Analysis",
            "AI Classification",
            "Explore Reviews",
            "Model Performance"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.caption("PROJECT")

    st.write("Customer Feedback Classification")

    st.caption("Powered by Python and Machine Learning")


# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.markdown(
        '<div class="dashboard-title">'
        'Customer Feedback Analytics Dashboard'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="dashboard-subtitle">'
        'A visual overview of customer reviews, sentiment and feedback patterns'
        '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Based on the labelled dataset, not model predictions."
    )

    # --------------------------------------
    # FILTERS
    # --------------------------------------

    f1, f2 = st.columns(2)

    with f1:

        apps = ["All Applications"] + sorted(
            df["app_name"].dropna().unique().tolist()
        )

        selected_app = st.selectbox(
            "Select Application",
            apps
        )

    with f2:

        domains = ["All Domains"] + sorted(
            df["domain"].dropna().unique().tolist()
        )

        selected_domain = st.selectbox(
            "Select Domain",
            domains
        )

    filtered_df = df.copy()

    if selected_app != "All Applications":

        filtered_df = filtered_df[
            filtered_df["app_name"] == selected_app
        ]

    if selected_domain != "All Domains":

        filtered_df = filtered_df[
            filtered_df["domain"] == selected_domain
        ]

    st.divider()

    # --------------------------------------
    # KPI CARDS
    # --------------------------------------

    total_reviews = len(filtered_df)

    total_apps = filtered_df["app_name"].nunique()

    total_domains = filtered_df["domain"].nunique()

    negative_count = (
        filtered_df["sentiment"] == "negative"
    ).sum()

    k1, k2, k3, k4 = st.columns(4)

    k1.metric("Total Reviews", f"{total_reviews:,}")

    k2.metric("Applications", total_apps)

    k3.metric("Domains", total_domains)

    k4.metric("Negative Reviews", f"{negative_count:,}")

    st.divider()

    # --------------------------------------
    # SENTIMENT DONUT + TOP APPS
    # --------------------------------------

    left, right = st.columns(2)

    with left:

        st.markdown(
            '<div class="section-title">Sentiment Distribution</div>',
            unsafe_allow_html=True
        )

        sentiment_data = (
            filtered_df["sentiment"]
            .value_counts()
            .rename_axis("Sentiment")
            .reset_index(name="Reviews")
        )

        if not sentiment_data.empty:

            fig_sentiment = px.pie(
                sentiment_data,
                names="Sentiment",
                values="Reviews",
                hole=0.60,
                color="Sentiment",
                color_discrete_map=SENTIMENT_COLORS
            )

            fig_sentiment.update_traces(
                textposition="inside",
                textinfo="percent",
                marker=dict(
                    line=dict(color="white", width=2)
                )
            )

            fig_sentiment.update_layout(
                height=310,
                margin=dict(t=15, b=15, l=10, r=10),
                legend_title="",
                paper_bgcolor="white",
                plot_bgcolor="white"
            )

            st.plotly_chart(
                fig_sentiment,
                width="stretch"
            )

        else:

            st.info("No sentiment data available.")

    with right:

        st.markdown(
            '<div class="section-title">Top 10 Applications</div>',
            unsafe_allow_html=True
        )

        app_data = (
            filtered_df["app_name"]
            .value_counts()
            .head(10)
            .sort_values()
            .reset_index()
        )

        app_data.columns = ["Application", "Reviews"]

        if not app_data.empty:

            fig_apps = px.bar(
                app_data,
                x="Reviews",
                y="Application",
                orientation="h",
                text="Reviews",
                color_discrete_sequence=["#78B94A"]
            )

            fig_apps.update_traces(
                textposition="outside"
            )

            fig_apps.update_layout(
                height=310,
                margin=dict(t=15, b=15, l=10, r=35),
                xaxis_title="Number of Reviews",
                yaxis_title="",
                showlegend=False,
                paper_bgcolor="white",
                plot_bgcolor="white"
            )

            st.plotly_chart(
                fig_apps,
                width="stretch"
            )

        else:

            st.info("No application data available.")

    # --------------------------------------
    # REVIEW SCORES + FEEDBACK CATEGORIES
    # --------------------------------------

    left, right = st.columns(2)

    with left:

        st.markdown(
            '<div class="section-title">Review Score Distribution</div>',
            unsafe_allow_html=True
        )

        score_data = pd.to_numeric(
            filtered_df["review_score"],
            errors="coerce"
        ).dropna()

        if not score_data.empty:

            score_counts = (
                score_data.round().astype(int)
                .value_counts().sort_index().reset_index()
            )

            score_counts.columns = [
                "Review Score",
                "Reviews"
            ]

            fig_score = px.bar(
                score_counts,
                x="Review Score",
                y="Reviews",
                color_discrete_sequence=["#78B94A"]
            )

            fig_score.update_layout(
                height=300,
                margin=dict(t=15, b=15, l=10, r=10),
                xaxis_title="Review Score",
                yaxis_title="Number of Reviews",
                paper_bgcolor="white",
                plot_bgcolor="white"
            )

            st.plotly_chart(
                fig_score,
                width="stretch"
            )

        else:

            st.info("No valid review scores available.")

    with right:

        st.markdown(
            '<div class="section-title">Top Feedback Categories</div>',
            unsafe_allow_html=True
        )

        if available_labels:

            category_data = pd.DataFrame({
                "Category": available_labels,

                "Reviews": [
                    pd.to_numeric(
                        filtered_df[col],
                        errors="coerce"
                    ).fillna(0).sum()

                    for col in available_labels
                ]
            }).sort_values("Reviews")

            fig_categories = px.bar(
                category_data,
                x="Reviews",
                y="Category",
                orientation="h",
                text="Reviews",
                color_discrete_sequence=["#527C35"]
            )

            fig_categories.update_traces(
                textposition="outside"
            )

            fig_categories.update_layout(
                height=300,
                margin=dict(t=15, b=15, l=10, r=35),
                xaxis_title="Number of Reviews",
                yaxis_title="",
                paper_bgcolor="white",
                plot_bgcolor="white"
            )

            st.plotly_chart(
                fig_categories,
                width="stretch"
            )

        else:

            st.info("No feedback category columns found.")

    # --------------------------------------
    # DOMAIN ANALYSIS
    # --------------------------------------

    st.markdown(
        '<div class="section-title">Reviews by Business Domain</div>',
        unsafe_allow_html=True
    )

    domain_data = (
        filtered_df["domain"]
        .value_counts()
        .head(10)
        .sort_values()
        .reset_index()
    )

    domain_data.columns = ["Domain", "Reviews"]

    if not domain_data.empty:

        fig_domain = px.bar(
            domain_data,
            x="Reviews",
            y="Domain",
            orientation="h",
            text="Reviews",
            color_discrete_sequence=["#91C76A"]
        )

        fig_domain.update_traces(
            textposition="outside"
        )

        fig_domain.update_layout(
            height=350,
            margin=dict(t=15, b=15, l=10, r=35),
            xaxis_title="Number of Reviews",
            yaxis_title="",
            paper_bgcolor="white",
            plot_bgcolor="white"
        )

        st.plotly_chart(
            fig_domain,
            width="stretch"
        )

    else:

        st.info("No domain data available.")


# ==========================================
# FEEDBACK ANALYSIS
# ==========================================

elif page == "Feedback Analysis":

    st.title("Feedback Analysis")

    st.caption(
        "Understand customer sentiment, recurring issues "
        "and feedback patterns across applications."
    )

    st.caption(
        "Based on the labelled dataset, not model predictions."
    )

    st.divider()

    # --------------------------------------
    # FILTERS
    # --------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        selected_sentiment = st.selectbox(
            "Filter by Sentiment",
            ["All", "positive", "negative", "mixed"]
        )

    with col2:

        selected_domain = st.selectbox(
            "Filter by Domain",
            ["All"] + sorted(
                df["domain"].dropna().unique().tolist()
            )
        )

    feedback_df = df.copy()

    if selected_sentiment != "All":

        feedback_df = feedback_df[
            feedback_df["sentiment"] == selected_sentiment
        ]

    if selected_domain != "All":

        feedback_df = feedback_df[
            feedback_df["domain"] == selected_domain
        ]

    # --------------------------------------
    # SENTIMENT METRICS
    # --------------------------------------

    st.subheader("Sentiment Overview")

    sentiment_counts = feedback_df["sentiment"].value_counts()

    total = len(feedback_df)

    positive = sentiment_counts.get("positive", 0)

    negative = sentiment_counts.get("negative", 0)

    mixed = sentiment_counts.get("mixed", 0)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Reviews", f"{total:,}")

    c2.metric("Positive", f"{positive:,}")

    c3.metric("Negative", f"{negative:,}")

    c4.metric("Mixed", f"{mixed:,}")

    st.divider()

    # --------------------------------------
    # SENTIMENT DISTRIBUTION + REVIEW SCORE
    # --------------------------------------

    left, right = st.columns(2)

    with left:

        st.subheader("Sentiment Distribution")

        sentiment_data = (
            sentiment_counts
            .rename_axis("Sentiment")
            .reset_index(name="Reviews")
        )

        if not sentiment_data.empty:

            fig = px.pie(
                sentiment_data,
                names="Sentiment",
                values="Reviews",
                hole=0.60,
                color="Sentiment",
                color_discrete_map=SENTIMENT_COLORS
            )

            fig.update_traces(
                textinfo="percent+label",
                textposition="inside"
            )

            fig.update_layout(
                height=350,
                margin=dict(t=20, b=20),
                paper_bgcolor="white",
                plot_bgcolor="white"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        else:

            st.info("No sentiment data available for these filters.")

    with right:

        st.subheader("Sentiment by Review Score")

        score_data = feedback_df[
            ["review_score", "sentiment"]
        ].copy()

        score_data["review_score"] = pd.to_numeric(
            score_data["review_score"],
            errors="coerce"
        )

        score_data = score_data.dropna(
            subset=["review_score", "sentiment"]
        )

        if not score_data.empty:

            score_summary = (
                score_data.groupby(
                    ["review_score", "sentiment"]
                )
                .size()
                .reset_index(name="Reviews")
            )

            fig = px.bar(
                score_summary,
                x="review_score",
                y="Reviews",
                color="sentiment",
                barmode="group",
                color_discrete_map=SENTIMENT_COLORS,
                category_orders={
                    "sentiment": [
                        "positive",
                        "negative",
                        "mixed"
                    ]
                }
            )

            fig.update_layout(
                height=350,
                margin=dict(t=20, b=20),
                xaxis_title="Review Score",
                yaxis_title="Number of Reviews",
                paper_bgcolor="white",
                plot_bgcolor="white",
                legend_title="Sentiment"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        else:

            st.info(
                "No valid review scores available for these filters."
            )

    st.divider()

    # --------------------------------------
    # FEEDBACK CATEGORY ANALYSIS
    # --------------------------------------

    st.subheader("Feedback Category Analysis")

    available_feedback_labels = [
        col for col in label_columns
        if col in feedback_df.columns
    ]

    category_data = pd.DataFrame()

    if available_feedback_labels:

        category_data = pd.DataFrame({

            "Category": available_feedback_labels,

            "Review Count": [
                pd.to_numeric(
                    feedback_df[col],
                    errors="coerce"
                ).fillna(0).sum()

                for col in available_feedback_labels
            ]

        }).sort_values(
            "Review Count",
            ascending=True
        )

        fig = px.bar(
            category_data,
            x="Review Count",
            y="Category",
            orientation="h",
            text="Review Count",
            color_discrete_sequence=["#78B94A"]
        )

        fig.update_traces(
            textposition="outside"
        )

        fig.update_layout(
            height=400,
            xaxis_title="Number of Reviews",
            yaxis_title="",
            paper_bgcolor="white",
            plot_bgcolor="white"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    else:

        st.info("No feedback category columns found.")

    # --------------------------------------
    # SENTIMENT BY BUSINESS DOMAIN
    # --------------------------------------

    st.divider()

    st.subheader("Sentiment by Business Domain")

    domain_sentiment = (
        feedback_df.groupby(
            ["domain", "sentiment"]
        )
        .size()
        .reset_index(name="Reviews")
    )

    top_domains = (
        feedback_df["domain"]
        .value_counts()
        .head(10)
        .index
    )

    domain_sentiment = domain_sentiment[
        domain_sentiment["domain"].isin(top_domains)
    ]

    if not domain_sentiment.empty:

        fig = px.bar(
            domain_sentiment,
            x="domain",
            y="Reviews",
            color="sentiment",
            barmode="stack",
            color_discrete_map=SENTIMENT_COLORS
        )

        fig.update_layout(
            height=420,
            xaxis_title="Business Domain",
            yaxis_title="Number of Reviews",
            paper_bgcolor="white",
            plot_bgcolor="white",
            legend_title="Sentiment"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    else:

        st.info("No domain sentiment data available.")

    # --------------------------------------
    # BUSINESS INSIGHTS
    # --------------------------------------

    st.divider()

    st.subheader("Key Feedback Insights")

    if total > 0:

        negative_percentage = negative / total * 100

        if negative_percentage >= 50:

            st.warning(
                f"{negative_percentage:.1f}% of the filtered "
                "reviews are negative. This deserves investigation."
            )

        else:

            st.info(
                f"{negative_percentage:.1f}% of the filtered "
                "reviews are negative."
            )

        if not category_data.empty:

            top_category = category_data.iloc[-1]

            st.write(
                f"Most frequently reported category: "
                f"**{top_category['Category']}** "
                f"({int(top_category['Review Count']):,} reviews)."
            )

    else:

        st.info("No reviews available for the selected filters.")


# ==========================================
# AI CLASSIFICATION
# ==========================================

elif page == "AI Classification":

    st.title("AI Feedback Classification")

    st.caption(
        "Analyze customer reviews using your trained "
        "multi-label machine learning model."
    )

    st.divider()

    # --------------------------------------
    # LAZY MODEL LOADING
    # --------------------------------------

    try:

        from predictor import predict_review

    except Exception as e:

        st.error(f"The prediction model could not be loaded: {e}")
        st.stop()

    st.subheader("Enter Customer Review")

    with st.form("feedback_prediction_form"):

        review_text = st.text_area(
            "Customer Review",
            placeholder=(
                "Example: The application crashes frequently "
                "and I cannot log in to my account."
            ),
            height=150
        )

        submitted = st.form_submit_button(
            "🔍 Analyze Review",
            width="stretch"
        )

    if submitted:

        if not review_text.strip():

            st.warning("Please enter a customer review.")

        else:

            try:

                results = predict_review(review_text)

                predicted_categories = results[
                    results["Predicted"] == True
                ]

                st.divider()

                st.subheader("Classification Results")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Categories Detected",
                    len(predicted_categories)
                )

                col2.metric(
                    "Total Categories",
                    len(results)
                )

                if len(predicted_categories) > 0:

                    st.success(
                        "Feedback categories identified successfully."
                    )

                    for category in predicted_categories["Category"]:

                        st.markdown(
                            f"- **{category}**"
                        )

                else:

                    st.warning(
                        "No feedback category crossed its "
                        "prediction threshold."
                    )

                st.subheader("Detailed Prediction Scores")

                st.caption(
                    "A score above the threshold means the category "
                    "is detected. It is not a probability."
                )

                display_results = results.copy()

                display_results["Decision Score"] = (
                    display_results["Decision Score"].round(4)
                )

                display_results["Threshold"] = (
                    display_results["Threshold"].round(4)
                )

                display_results["Prediction"] = (
                    display_results["Predicted"]
                    .map({
                        True: "Detected",
                        False: "Not detected"
                    })
                )

                st.dataframe(
                    display_results[
                        [
                            "Category",
                            "Decision Score",
                            "Threshold",
                            "Prediction"
                        ]
                    ],
                    width="stretch",
                    hide_index=True
                )

                csv_data = display_results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="⬇ Download Prediction Report",
                    data=csv_data,
                    file_name="feedback_prediction.csv",
                    mime="text/csv",
                    width="stretch"
                )

            except Exception as e:

                st.error(f"Prediction failed: {e}")


# ==========================================
# EXPLORE REVIEWS
# ==========================================

elif page == "Explore Reviews":

    st.title("Explore Customer Reviews")

    st.caption(
        "Search, filter and inspect individual customer feedback."
    )

    st.divider()

    # --------------------------------------
    # SEARCH
    # --------------------------------------

    search_text = st.text_input(
        "Search Reviews",
        placeholder="Enter a keyword, e.g. login, crash, payment..."
    )

    # --------------------------------------
    # FILTERS
    # --------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        app_options = ["All"] + sorted(
            df["app_name"].dropna().unique().tolist()
        )

        app_filter = st.selectbox(
            "Application",
            app_options
        )

    with col2:

        sentiment_options = [
            "All",
            "positive",
            "negative",
            "mixed"
        ]

        sentiment_filter = st.selectbox(
            "Sentiment",
            sentiment_options
        )

    with col3:

        domain_options = ["All"] + sorted(
            df["domain"].dropna().unique().tolist()
        )

        domain_filter = st.selectbox(
            "Business Domain",
            domain_options
        )

    # --------------------------------------
    # APPLY FILTERS
    # --------------------------------------

    explore_df = df.copy()

    if search_text.strip():

        explore_df = explore_df[
            explore_df["review_text"]
            .fillna("")
            .str.contains(
                search_text.strip(),
                case=False,
                regex=False
            )
        ]

    if app_filter != "All":

        explore_df = explore_df[
            explore_df["app_name"] == app_filter
        ]

    if sentiment_filter != "All":

        explore_df = explore_df[
            explore_df["sentiment"] == sentiment_filter
        ]

    if domain_filter != "All":

        explore_df = explore_df[
            explore_df["domain"] == domain_filter
        ]

    # --------------------------------------
    # RESULTS SUMMARY
    # --------------------------------------

    st.divider()

    st.subheader("Search Results")

    result_count = len(explore_df)

    st.metric(
        "Matching Reviews",
        f"{result_count:,}"
    )

    # --------------------------------------
    # DISPLAY REVIEWS
    # --------------------------------------

    display_columns = [
        "review_id",
        "app_name",
        "review_text",
        "review_score",
        "sentiment",
        "domain"
    ]

    display_columns = [
        col for col in display_columns
        if col in explore_df.columns
    ]

    if result_count > 0:

        st.dataframe(
            explore_df[display_columns],
            width="stretch",
            hide_index=True
        )

        csv_data = explore_df[display_columns].to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Filtered Reviews",
            data=csv_data,
            file_name="filtered_customer_reviews.csv",
            mime="text/csv",
            width="stretch"
        )

    else:

        st.warning(
            "No reviews match your search and selected filters."
        )


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("Model Performance")

    st.caption(
        "Evaluate the performance of the machine learning model "
        "used for customer feedback classification."
    )

    st.divider()

    # --------------------------------------
    # LOAD SAVED MODEL REPORTS
    # --------------------------------------

    try:

        metrics, report, config = load_model_report()

    except Exception as e:

        st.error(f"Could not load model reports: {e}")
        st.stop()

    # --------------------------------------
    # MODEL INFORMATION
    # --------------------------------------

    st.subheader("Model Information")

    info1, info2, info3 = st.columns(3)

    info1.metric("Algorithm", config["algorithm"])

    info2.metric("Classification", config["classification"])

    info3.metric("Feature Extraction", "TF-IDF")

    config1, config2, config3 = st.columns(3)

    config1.metric(
        "Maximum Features",
        f"{config['max_features']:,}"
    )

    config2.metric(
        "N-gram Range",
        f"{config['ngram_range'][0]}–{config['ngram_range'][1]}"
    )

    config3.metric(
        "Regularization (C)",
        config["C"]
    )

    st.caption(
        "Evaluated on the held-out test set (1,491 reviews)."
    )

    st.divider()

    # --------------------------------------
    # OVERALL EVALUATION METRICS
    # --------------------------------------

    st.subheader("Overall Evaluation Metrics")

    micro_f1 = metrics["Micro F1"]

    macro_f1 = metrics["Macro F1"]

    hamming_loss = metrics["Hamming Loss"]

    exact_match = metrics["Exact-Match Accuracy"]

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Micro F1-Score", f"{micro_f1:.3f}")

    m2.metric("Macro F1-Score", f"{macro_f1:.3f}")

    m3.metric("Hamming Loss", f"{hamming_loss:.4f}")

    m4.metric("Exact Match Ratio", f"{exact_match:.1%}")

    st.divider()

    # --------------------------------------
    # METRIC EXPLANATIONS
    # --------------------------------------

    st.subheader("Understanding the Metrics")

    st.markdown("""
    - **Micro F1-Score:** Overall precision and recall across all categories.
    - **Macro F1-Score:** Average F1 across categories, each counted equally.
    - **Hamming Loss:** Proportion of wrong label decisions (lower is better).
    - **Exact Match Ratio:** How often all seven labels are right for a review.
    """)

    st.divider()

    # --------------------------------------
    # CATEGORY-WISE F1 SCORES
    # --------------------------------------

    st.subheader("Category-wise F1-Score")

    category_metrics = pd.DataFrame({

        "Category": [
            c.title().replace("Ux", "UX")
            for c in label_columns
        ],

        "F1-Score": [
            report.loc[c, "f1-score"]
            for c in label_columns
        ]

    }).sort_values(
        "F1-Score",
        ascending=True
    )

    fig = px.bar(
        category_metrics,
        x="F1-Score",
        y="Category",
        orientation="h",
        text="F1-Score",
        color="F1-Score",
        color_continuous_scale=[
            "#E6B84A",
            "#91C76A",
            "#527C35"
        ],
        range_color=[0, 1]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside"
    )

    fig.update_layout(
        height=420,
        xaxis_title="F1-Score",
        yaxis_title="",
        xaxis_range=[0, 1],
        coloraxis_showscale=False,
        paper_bgcolor="white",
        plot_bgcolor="white"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.divider()

    # --------------------------------------
    # MODEL PERFORMANCE INSIGHTS
    # --------------------------------------

    st.subheader("Model Performance Insights")

    best_category = category_metrics.iloc[-1]

    weakest_category = category_metrics.iloc[0]

    col1, col2 = st.columns(2)

    with col1:

        st.success(
            f"**Strongest Category:** "
            f"{best_category['Category']} "
            f"(F1-Score: {best_category['F1-Score']:.2f})"
        )

    with col2:

        st.warning(
            f"**Weakest Category:** "
            f"{weakest_category['Category']} "
            f"(F1-Score: {weakest_category['F1-Score']:.2f})"
        )

    st.info(
        "The strongest and weakest categories above show "
        "where the model needs more training data."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown(
    '<div class="footer">'
    'Customer Feedback Analytics | Data Intelligence Platform'
    '</div>',
    unsafe_allow_html=True
)
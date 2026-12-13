# Customer Feedback Classification and Analytics Dashboard

**Author:** Sahal Gafoor  
**Education:** Bachelor of Computer Applications (BCA) in AI, ML and Robotics  
**Institution:** Yenepoya (Deemed to be University), Bengaluru

---

## Project Overview

Customer reviews contain valuable information about user experiences, application issues, and feature requests. However, analysing thousands of reviews manually is time-consuming.

This project uses Natural Language Processing (NLP) and Machine Learning to automatically classify app reviews into multiple feedback categories. It also provides an interactive Streamlit dashboard for exploring customer feedback and classifying new reviews.

## Objectives

- Analyse customer reviews from multiple applications and business domains.
- Understand sentiment and feedback patterns.
- Identify common usability, performance, and reliability issues.
- Build and evaluate a multi-label text classification model.
- Develop an interactive dashboard for data exploration and prediction.

## Dataset

The project uses a manually annotated, multi-domain app review dataset.

### Dataset Overview

| Attribute | Details |
|---|---|
| Total reviews | 10,011 |
| Language | English |
| Applications | 35 |
| Business domains | 22 |
| Review period | May 2010 – April 2025 |
| Feedback categories | 7 |
| Sentiment classes | 3 |
| Classification type | Multi-label |

Approximately 97% of the reviews are from 2018 onward.

Two annotators independently labelled the reviews using written guidelines containing 17 IF-THEN rules. Annotation agreement was measured using Krippendorff's alpha (α = 0.84) on 500 difficult cases. Disagreements were resolved through discussion.

### Feedback Categories

The dataset contains seven feedback categories:

1. Usability
2. Performance
3. User Interface
4. Stability & Reliability
5. Enhancement Requests
6. External Issues
7. Not Related to UX

Each review can belong to multiple categories. Approximately 29% of the reviews have two or more labels, making this a multi-label classification problem.

## Dataset Source and License

**Dataset:** A Multi-Domain Annotated Corpus for UX Aspect and Sentiment Classification of App Store Reviews (Version 1.0)

**Curator:** Asmaa Abdelraheem

**Platform:** Zenodo

**Dataset link:** https://zenodo.org/records/22370774

**DOI:** https://doi.org/10.5281/zenodo.22370774

The UX aspect and sentiment annotations are the original work of the dataset authors.

The underlying review texts were sampled from the *Play Market 2025 – 1M Reviews, 500+ Titles* dataset by Dmytro Buhai on Kaggle. The source dataset is listed on Kaggle under the MIT License and is not intended for commercial use.

This project is intended for educational and non-commercial purposes. Anyone reusing the dataset should follow the applicable source dataset and Zenodo licensing and attribution requirements.

### Dataset Citation

> Abdelraheem, A. (2026). *A Multi-Domain Annotated Corpus for UX Aspect and Sentiment Classification of App Store Reviews* (Version 1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.22370774

## Machine Learning Pipeline

The project follows an end-to-end machine learning workflow.

1. **Data Understanding:** Inspect dataset structure, data quality, and label distribution.
2. **Data Cleaning:** Validate labels, ratings, dates, and inconsistencies.
3. **Exploratory Data Analysis:** Analyse patterns by rating, domain, application, sentiment, and year.
4. **Text Preprocessing:** Convert text to lowercase, remove URLs and HTML, and expand negations. Stopwords are retained because negations can change sentence meaning.
5. **Train/Validation/Test Split:** Split the dataset into 70% training, 15% validation, and 15% testing using group-aware and multi-label-stratified splitting. Identical review texts are kept together, with zero text overlap between splits.
6. **TF-IDF Feature Extraction:** Convert text into numerical features using unigrams and bigrams. The vectorizer is fitted on the training data only.
7. **Model Training and Comparison:** Train and compare Logistic Regression and Linear SVM models.
8. **Hyperparameter and Threshold Tuning:** Tune class weights, regularization, vocabulary size, and per-label decision thresholds using validation data.
9. **Final Evaluation:** All model selection, tuning, and threshold choices use only the training and validation sets. The held-out test set is used only to evaluate the final model.
10. **Model Saving and Dashboard Integration:** Save the trained model and integrate it into the Streamlit dashboard, which runs locally.

### Final Model Configuration

| Parameter | Configuration |
|---|---|
| Algorithm | Linear SVM |
| Classification strategy | One-vs-Rest |
| Feature extraction | TF-IDF |
| Maximum features | 20,000 |
| N-gram range | (1, 2) |
| Regularization (C) | 2 |
| Decision thresholds | Tuned individually for each label |

## Project Notebooks

The project is organised into seven Jupyter notebooks.

| Notebook | Purpose |
|---|---|
| 01_Data_Understanding | Inspect dataset structure, quality, and label distribution |
| 02_Data_Cleaning | Validate and clean the dataset |
| 03_Exploratory_Data_Analysis | Explore patterns by rating, domain, application, and label |
| 04_Text_Preprocessing | Prepare review text for modelling |
| 05_Train_Validation_Test_Split | Create leakage-safe, label-balanced data splits |
| 06_TF_IDF_Feature_Extraction | Convert text into numerical features |
| 07_Model_Training | Train, tune, evaluate, and save the final model |

Run the notebooks in order to reproduce the workflow.

## Model Performance

The final model was evaluated on the held-out test set containing 1,491 reviews.

### Overall Evaluation Metrics

| Metric | Score |
|---|---:|
| Micro F1-Score | 0.694 |
| Macro F1-Score | 0.634 |
| Hamming Loss | 0.1163 |
| Exact Match Ratio | 0.450 |

### Per-Category Evaluation

| Category | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Usability | 0.66 | 0.67 | 0.67 | 521 |
| Performance | 0.80 | 0.60 | 0.68 | 99 |
| User Interface | 0.43 | 0.56 | 0.49 | 48 |
| Stability & Reliability | 0.79 | 0.77 | 0.78 | 579 |
| Enhancement Requests | 0.65 | 0.36 | 0.46 | 97 |
| External Issues | 0.47 | 0.59 | 0.52 | 280 |
| Not Related to UX | 0.87 | 0.79 | 0.83 | 368 |

The model performs best on **Not Related to UX** and **Stability & Reliability**. Enhancement Requests, User Interface, and External Issues are the categories with the lowest F1-scores.

The complete evaluation reports are available in:

- `reports/final_test_metrics.csv`
- `reports/final_test_classification_report.csv`

### Understanding the Evaluation Metrics

- **Micro F1-Score:** Measures overall precision and recall across all labels.
- **Macro F1-Score:** Calculates the average F1-score across categories, giving each category equal importance.
- **Hamming Loss:** Measures the proportion of incorrect label decisions. Lower values indicate better performance.
- **Exact Match Ratio:** Measures how often all seven predicted labels exactly match the actual labels for a review.

## Dashboard Screenshots

The following screenshots show the five main sections of the Streamlit dashboard.

### Overview

![Overview Dashboard](screenshot/01-overview-dashboard.webp)

![Overview Review Charts](screenshot/02-overview-review-charts.webp)

### Feedback Analysis

![Feedback Analysis Overview](screenshot/03-feedback-analysis-overview.webp)

![Feedback Category Analysis](screenshot/05-feedback-category-analysis.webp)

![Customer Sentiment Insights](screenshot/06-Customer%20Sentiment%20Insights.webp)

### AI Classification

![AI Classification Input](screenshot/07-ai-classification-input.webp)

![AI Prediction Scores](screenshot/08-ai-prediction-scores.webp)

### Explore Reviews

![Review Search Filters](screenshot/09-review-search-filters.webp)

![Review Search Results](screenshot/10-review-search-results.webp)

### Model Performance

![Model Performance Overview](screenshot/04-model-performance-overview.webp)

![Model Performance Metrics](screenshot/11-model-performance-overview.webp)

![Model Metric Explanations](screenshot/12-model-metric-explanations.webp)

![Model Category F1 Insights](screenshot/13-model-category-f1-insights.webp)

## Streamlit Dashboard Features

The project includes an interactive dashboard with five main sections.

1. **Overview**
   - Total review counts.
   - Sentiment distribution.
   - Top applications.
   - Review scores.
   - Common feedback categories.

2. **Feedback Analysis**
   - Sentiment by review score.
   - Feedback category distribution.
   - Business domain analysis.

3. **AI Classification**
   - Enter a new customer review.
   - Predict multiple feedback categories.
   - View decision scores and thresholds.
   - Download classification results.

4. **Explore Reviews**
   - Search customer reviews.
   - Filter by application, sentiment, and business domain.

5. **Model Performance**
   - View model configuration.
   - Explore overall evaluation metrics.
   - Compare category-wise F1-scores.

**Note:** The Overview and Feedback Analysis pages display the original dataset labels, not model predictions.

## Example Prediction

**Input review:**

```text
the app keeps crashing and i cant log in
```

The AI Classification page displays the predicted feedback categories, their decision scores, and the corresponding thresholds.

A category is detected when its decision score meets or exceeds its threshold. These decision scores are not probabilities.

## Project Structure

The public GitHub repository contains the application code, notebooks, trained model artifacts, and evaluation reports. Dataset files and generated review data are excluded from the repository because their redistribution terms need to be respected.

```text
Customer-Feedback-Classification/
│
├── .streamlit/
│   └── config.toml
│
├── app/
│   ├── app.py
│   ├── predictor.py
│   └── check_preprocessing.py
│
├── cleaned_data/
│   └── final_test_classification_report.csv
│
├── models/
│   ├── final_feedback_model.joblib
│   ├── final_tfidf_vectorizer.joblib
│   ├── final_thresholds.joblib
│   ├── model_config.joblib
│   └── tfidf_vectorizer.joblib
│
├── notebook/
│   ├── 01_Data_Understanding.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_Exploratory_Data_Analysis.ipynb
│   ├── 04_Text_Preprocessing.ipynb
│   ├── 05_Train_Validation_Test_Split.ipynb
│   ├── 06_TF_IDF_Feature_Extraction.ipynb
│   └── 07_Model_Training.ipynb
│
├── reports/
│   ├── final_test_classification_report.csv
│   └── final_test_metrics.csv
│
├── .gitignore
└── requirements.txt
```

**Local data files:** The notebooks and dashboard use local files that are intentionally not committed to GitHub. Follow the setup steps below to obtain and generate them.

## Installation and Setup

### Requirements

- Python (use a version compatible with the package versions in `requirements.txt`)
- pip
- Jupyter Notebook or JupyterLab

### 1. Clone the Repository

```bash
git clone https://github.com/sahaaal2633-sys/Customer-Feedback-Classification.git
cd Customer-Feedback-Classification
```

### 2. Obtain the Dataset

Download the dataset from the [Zenodo dataset record](https://zenodo.org/records/22370774). Review the dataset record and the underlying source dataset's licence and attribution terms before downloading or reusing the review text.

Place the downloaded source CSV in the following local path:

```text
dataset/App Review.csv
```

The dataset and generated review CSV files are excluded from this GitHub repository. Do not upload or redistribute them unless their applicable licence terms explicitly permit it.

### 3. Create and Activate a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

On Windows, activate it with:

```powershell
venv\\Scripts\\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Generate the Local Data Files

Open and run the notebooks in order, starting with Notebook 01. In particular:

- Notebook 02 creates `cleaned_data/cleaned_app_reviews.csv`.
- Notebook 04 creates `cleaned_data/processed_app_reviews.csv`, which is required by the Streamlit dashboard and preprocessing checker.

Run the notebooks from the project root using Jupyter, or adjust their relative paths if you choose a different working directory.

### 6. Run the Streamlit Application

After `cleaned_data/processed_app_reviews.csv` has been generated, run this command from the project root:

```bash
python3 -m streamlit run app/app.py
```

Open the local URL displayed in the terminal, usually:

http://localhost:8501

The trained model artifacts are included in the `models/` directory. If those files are missing, run the model-training workflow in Notebook 07 to regenerate them. Use compatible versions of scikit-learn and the other dependencies when loading saved model files.

## Verifying Text Preprocessing

The application must preprocess new reviews in the same way as Notebook 04 to maintain consistency with model training.

First, complete the dataset setup and run Notebook 04 so that `cleaned_data/processed_app_reviews.csv` exists. Then run the following command from the project root:

```bash
python3 app/check_preprocessing.py
```

The script compares application preprocessing with the saved `cleaned_review_text` values and should report:

```text
Mismatches: 0
```

## Limitations

- **Annotation Subjectivity:** Although annotation agreement was high (Krippendorff's α = 0.84 on a difficult subset), some labels may still involve subjective judgement.
- **Rare Categories:** User Interface, Enhancement Requests, and External Issues have comparatively lower F1-scores.
- **Random Split Across Applications:** The same applications appear in training and testing. Therefore, the evaluation reflects performance on reviews from known applications, not entirely new applications.
- **Threshold Tuning:** Per-label thresholds were tuned using validation data, so validation scores are slightly optimistic. The final test metrics provide the held-out evaluation.
- **Text Style:** The model was trained on lowercase text without punctuation. Significantly different writing styles may affect prediction performance.
- **Dataset-Based Dashboard Pages:** Overview and Feedback Analysis display original dataset labels rather than model-generated predictions.

## Future Improvements

- Experiment with transformer-based models such as DistilBERT and BERT.
- Analyse misclassified reviews to improve weaker categories.
- Evaluate performance on applications not included in the training data.
- Collect more examples of rare feedback categories.
- Add customer feedback trend monitoring.
- Deploy the dashboard online.

## Conclusion

This project demonstrates an end-to-end machine learning workflow for customer feedback classification, covering data understanding, cleaning, exploratory analysis, NLP preprocessing, TF-IDF feature extraction, multi-label classification, model evaluation, and interactive dashboard development.

It combines Data Analytics, Natural Language Processing, and Machine Learning to turn unstructured customer reviews into useful feedback insights.
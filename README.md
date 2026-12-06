# EmotionAI – Emotion Analysis Using NLP with Machine Learning

EmotionAI is a machine learning-based web application that predicts the emotion expressed in a given text sentence.

The application uses **TF-IDF (Term Frequency–Inverse Document Frequency)** for text vectorization and **Logistic Regression** for emotion classification. It provides an interactive interface built using Streamlit.

## Features

- Predicts emotions from user-provided text.
- Supports six emotion categories:
  - Joy
  - Sadness
  - Anger
  - Fear
  - Love
  - Surprise
- Displays prediction probabilities for each emotion.
- Provides model performance metrics.
- Visualizes the model's confusion matrix.
- Interactive web interface built with Streamlit.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data handling |
| Scikit-learn | Machine learning and text vectorization |
| TF-IDF | Text feature extraction |
| Logistic Regression | Emotion classification |
| Joblib | Saving and loading the trained model |
| Plotly | Interactive visualizations |
| Streamlit | Web application |

## Project Structure

```text
nlp_emotion/
│
├── app.py                 # Streamlit application
├── train_model.py         # Model training and evaluation
├── preprocessing.py       # Text preprocessing function
├── train.txt              # Emotion classification dataset from Kaggle
├── emotion_model.pkl      # Saved machine learning pipeline
├── metrics.json           # Model evaluation results
├── requirements.txt       # Project dependencies
├── README.md              # Project documentation
└── .gitignore             # Files excluded from Git
```

## Dataset

The project uses a text emotion classification dataset containing 16,000 text samples across six emotion categories.

The target categories are:

- Joy
- Sadness
- Anger
- Fear
- Love
- Surprise

## Dataset Source

The dataset used in this project was obtained from Kaggle:

**Emotions Dataset for NLP**

- **Dataset Author:** Praveen Govi
- **Platform:** Kaggle
- **Dataset Link:** https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp

Credit goes to the original dataset author for making the dataset available for machine learning and NLP applications.

## Machine Learning Workflow

1. Load the text dataset.
2. Clean and preprocess the text.
3. Split the dataset into training and testing sets.
4. Convert text into numerical features using TF-IDF.
5. Train a Logistic Regression classifier.
6. Evaluate the model using classification metrics.
7. Save the trained pipeline using Joblib.
8. Load the model into the Streamlit application.
9. Predict emotions for user-provided text.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Akshay-2007-git/EmotionAI.git
cd EmotionAI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows:

```powershell
.\venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Train the Model Again

To retrain the model using the dataset:

```bash
python train_model.py
```

This generates the saved model (`emotion_model.pkl`) and evaluation results (`metrics.json`).

## Model Evaluation

The application displays model evaluation results, including:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The actual results are generated during model training and stored in `metrics.json`.

## Deployment

The application is designed for deployment using **Streamlit Community Cloud**.

## Author

**Akshay Chandra Abburi**

GitHub: [Akshay-2007-git](https://github.com/Akshay-2007-git)

---

*EmotionAI is an educational machine learning project. Predictions are model-generated estimates and should not be treated as definitive assessments of a person's emotional state.*
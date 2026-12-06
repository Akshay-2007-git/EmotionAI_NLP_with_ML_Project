from preprocessing import clean_text
import streamlit as st
import pandas as pd
import joblib
import json
import plotly.express as px

# ----------------------------------
# 1. Page configuration
# ----------------------------------

st.set_page_config(
    page_title="EmotionAI",
    page_icon="🧠",
    layout="wide"
)

# ----------------------------------
# 2. Load saved model and metrics
# ----------------------------------

@st.cache_resource
def load_model():
    return joblib.load("emotion_model.pkl")

@st.cache_data
def load_metrics():
    with open("metrics.json", "r") as file:
        return json.load(file)

model = load_model()
metrics = load_metrics()

# ----------------------------------
# 3. Emotion information
# ----------------------------------

emotion_details = {
    "joy": ("😊", "Positive and happy"),
    "sadness": ("😢", "Feeling unhappy or low"),
    "anger": ("😠", "Feeling frustrated or angry"),
    "fear": ("😨", "Feeling afraid or worried"),
    "love": ("❤️", "Affection and care"),
    "surprise": ("😲", "Unexpected or surprising feelings")
}

# ----------------------------------
# 4. Sidebar navigation
# ----------------------------------

st.sidebar.title("🧠 EmotionAI")
st.sidebar.caption("AI-Powered Emotion Detection")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Model Performance", "About"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "EmotionAI uses TF-IDF and Logistic Regression "
    "to classify text into six emotion categories."
)

# ----------------------------------
# 5. Home page
# ----------------------------------

if page == "Home":

    st.title("🧠 EmotionAI")
    st.subheader("Understand the emotion behind your words")

    st.write(
        "Enter a sentence below and let our machine learning "
        "model predict the emotion expressed in the text."
    )

    user_text = st.text_area(
        "Enter your text",
        placeholder="Example: I am feeling very happy today!",
        height=150
    )

    if st.button("Analyze Emotion", type="primary"):

        if user_text.strip() == "":
            st.warning("Please enter some text first.")

        else:
            # Predict emotion
            prediction = model.predict([user_text])[0]

            # Get probability distribution
            probabilities = model.predict_proba([user_text])[0]

            emoji, description = emotion_details[prediction]

            st.markdown("---")
            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Emotion",
                    f"{emoji} {prediction.capitalize()}"
                )

            with col2:
                st.metric(
                    "Estimated Model Probability",
                    f"{max(probabilities) * 100:.2f}%"
                )

            st.info(description)

            # Probability chart
            st.subheader("Emotion Probability Distribution")

            probability_df = pd.DataFrame({
                "Emotion": [
                    emotion.capitalize()
                    for emotion in model.classes_
                ],
                "Probability": probabilities
            })

            probability_df["Probability (%)"] = (
                probability_df["Probability"] * 100
            )

            fig = px.bar(
                probability_df,
                x="Emotion",
                y="Probability (%)",
                color="Emotion",
                text_auto=".2f",
                title="Predicted probability for each emotion"
            )

            fig.update_layout(
                yaxis_range=[0, 100],
                showlegend=False
            )

            st.plotly_chart(fig, use_container_width=True)

            st.caption(
                "Probabilities are model estimates, not guaranteed "
                "measurements of a person's actual emotional state."
            )

# ----------------------------------
# 6. Model performance page
# ----------------------------------

elif page == "Model Performance":

    st.title("📊 Model Performance")
    st.write("Evaluation results on the held-out test dataset.")

    accuracy = metrics["accuracy"] * 100

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Accuracy", f"{accuracy:.2f}%")

    with col2:
        st.metric("Training Samples", "12,800")

    with col3:
        st.metric("Testing Samples", "3,200")

    st.markdown("---")

    st.subheader("Classification Report")

    report = metrics["classification_report"]

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        width="stretch"
    )

    st.subheader("Confusion Matrix")

    cm = metrics["confusion_matrix"]
    classes = metrics["classes"]

    fig = px.imshow(
        cm,
        x=classes,
        y=classes,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted Emotion",
            "y": "Actual Emotion",
            "color": "Count"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

# ----------------------------------
# 7. About page
# ----------------------------------

elif page == "About":

    st.title("About EmotionAI")

    st.write(
        "EmotionAI is a machine learning application "
        "that identifies emotions expressed in text."
    )

    st.subheader("Dataset")

    st.write(
        "The model is trained using a labeled text dataset "
        "containing six emotion categories."
    )

    st.write(
        "Joy, Sadness, Anger, Fear, Love and Surprise."
    )

    st.subheader("Machine Learning Workflow")

    st.markdown("""
    1. Text preprocessing
    2. TF-IDF vectorization
    3. Logistic Regression classification
    4. Emotion prediction
    5. Probability distribution
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas
    - Scikit-learn
    - TF-IDF Vectorizer
    - Logistic Regression
    - Streamlit
    - Plotly
    """)

    st.subheader("Disclaimer")

    st.warning(
        "EmotionAI is an educational machine learning project. "
        "Its predictions are based on language patterns and "
        "should not be treated as psychological or medical diagnoses."
    )

# ----------------------------------
# 8. Footer
# ----------------------------------

st.markdown("---")
st.caption("EmotionAI | Built with Python and Machine Learning")

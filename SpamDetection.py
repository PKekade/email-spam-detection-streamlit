# Spam Detection Streamlit App (Updated)
# --------------------------------------
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import streamlit as st

# ----------------------------
# Load Dataset
# ----------------------------
data = pd.read_csv(r"spam.csv")

# Clean and prepare data
data.drop_duplicates(inplace=True)
data['Category'] = data['Category'].replace(['ham', 'spam'], ['Not Spam', 'Spam'])

# Split features and labels
mess = data['Message']
cat = data['Category']

# Train-test split
mess_train, mess_test, cat_train, cat_test = train_test_split(mess, cat, test_size=0.2, random_state=42)

# ----------------------------
# Vectorization
# ----------------------------
cv = CountVectorizer(stop_words='english')
features_train = cv.fit_transform(mess_train)
features_test = cv.transform(mess_test)

# ----------------------------
# Train Model
# ----------------------------
model = MultinomialNB()
model.fit(features_train, cat_train)

# ----------------------------
# Model Evaluation
# ----------------------------
pred = model.predict(features_test)

accuracy = accuracy_score(cat_test, pred)
precision = precision_score(cat_test, pred, pos_label='Spam')
recall = recall_score(cat_test, pred, pos_label='Spam')
f1 = f1_score(cat_test, pred, pos_label='Spam')

# Confusion Matrix
cm = confusion_matrix(cat_test, pred)
cm_df = pd.DataFrame(cm, index=['Not Spam', 'Spam'], columns=['Predicted Not Spam', 'Predicted Spam'])

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Spam Detection App", layout="centered")

st.title("📩 Email Spam Detection App")
st.write("This app uses Machine Learning (Naive Bayes) to classify emails as **Spam** or **Not Spam**.")

# User input box
user_input = st.text_area("✉️ Enter your message:", "")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message to predict.")
    else:
        input_features = cv.transform([user_input]).toarray()
        prediction = model.predict(input_features)[0]
        if prediction == "Spam":
            st.error("🚨 This message is classified as **SPAM**.")
        else:
            st.success("✅ This message is classified as **NOT SPAM**.")

# ----------------------------
# Model Performance Section
# ----------------------------
st.subheader("📊 Model Evaluation Metrics")
metrics_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
    'Score': [accuracy, precision, recall, f1]
})

# ✅ Updated: use width='stretch' (instead of use_container_width)
st.dataframe(metrics_df, width='stretch')

# Plot Confusion Matrix
st.subheader("🔹 Confusion Matrix")
fig, ax = plt.subplots()
sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', ax=ax)
plt.ylabel('Actual')
plt.xlabel('Predicted')
st.pyplot(fig)

# Bar Plot of Metrics
st.subheader("📈 Metric Comparison")
fig2, ax2 = plt.subplots()
# ✅ Updated: add hue='Metric' and legend=False to avoid Seaborn warning
sns.barplot(x='Metric', y='Score', data=metrics_df, hue='Metric', palette='coolwarm', legend=False)
plt.ylim(0, 1)
st.pyplot(fig2)

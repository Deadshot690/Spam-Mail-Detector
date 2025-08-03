# spam_detector.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# 1. Load dataset
print("Loading dataset...")
df = pd.read_csv('spam.csv', encoding='latin-1')[['v1', 'v2']]  # Keep only label and message
df.columns = ['label', 'message']

print(f"Dataset preview:\n{df.head(3)}")

# 2. Visualize distribution of spam vs ham
plt.figure(figsize=(6,6))
df['label'].value_counts().plot.pie(autopct='%1.1f%%', colors=['#37f4ac', '#ff9c93'])
plt.title('Spam vs Ham Message Distribution')
plt.ylabel('')
plt.show()

# 3. Preprocessing: lowercase, remove punctuation (simple)
print("\nCleaning messages, making lowercase and removing punctuation...")
df['message'] = df['message'].str.lower()\
                      .str.replace(r"[^a-z0-9\s]", "", regex=True)

# 4. Split into training and test sets
print("Splitting data into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label'],
                                                    test_size=0.2, 
                                                    stratify=df['label'],
                                                    random_state=42)

# 5. Convert text to numeric features using TF-IDF (removes stopwords and weighs words)
print("Transforming text data into numerical TF-IDF features...")
vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 6. Train Naive Bayes Classifier (simple and effective for spam detection)
print("Training the classifier...")
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 7. Test model and evaluate performance
print("Evaluating model on test data...")
y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy*100:.2f}%\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# 8. Plot confusion matrix to visually see model performance
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
plt.title(f"Spam Detector Confusion Matrix (Accuracy: {accuracy*100:.2f}%)")
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# 9. Fun part: Test your own message!
user_message = input("\nType a message to check if it's spam or not: ")
user_message_clean = vectorizer.transform([user_message.lower()])
prediction = model.predict(user_message_clean)[0]
print(f"Prediction: {'🚨 Spam detected!' if prediction == 'spam' else '✅ Not spam.'}")

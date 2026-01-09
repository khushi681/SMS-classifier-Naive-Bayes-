This project is part of my 30-day AI development journey, where I am building and documenting small but meaningful AI/ML projects.

In this project, I built a spam classifier that can automatically classify text messages as spam or ham (not spam) using classical machine learning techniques.

Although the task is conceptually similar to email spam detection, this project uses an SMS Spam dataset from Kaggle.
Problem Statement

Spam messages often contain repetitive and suspicious words such as free, win, offer, etc.
The goal of this project is to train a machine learning model that can learn these patterns and correctly classify unseen SMS messages.

📂 Dataset

Dataset: SMS Spam Collection Dataset

Source: Kaggle

Labels:

ham → Not spam

spam → Spam message

Each data point contains:

A text message

A corresponding spam/ham label

🛠️ Tech Stack & Tools

Python

scikit-learn

Pandas

NumPy

NLTK

TF-IDF Vectorizer

⚙️ Project Workflow

Loaded and explored the SMS spam dataset

Applied minimal text preprocessing (lowercasing, noise removal)

Converted text data into numerical features using TF-IDF

Split data into training and testing sets

Trained a Multinomial Naive Bayes classifier

Evaluated performance using accuracy, confusion matrix, and classification report

🧪 Model Used

Multinomial Naive Bayes

Why this model?

Works efficiently with sparse text data

Well-suited for word frequency–based features

Fast and interpretable

Commonly used as a strong baseline for spam detection

📊 Evaluation Metrics

Accuracy

Precision

Recall

F1-score

These metrics help understand not only how accurate the model is, but also how well it detects spam messages specifically.

📁 Project Structure
email-spam-classifier/
│
├── data/
│   └── spam.csv
├── main.py
├── requirements.txt
├── README.md

🚀 Key Learnings

How text data is converted into numerical form using TF-IDF

Why classical ML models are still powerful for NLP tasks

Difference between deep learning (CNNs) and probabilistic models

Importance of reproducibility using virtual environments and requirements files

🔮 Future Improvements

Compare performance with Logistic Regression or SVM

Test the model on custom user-input messages

Extend to real email datasets

Deploy as a simple web app

 Note

This project uses SMS data, but the same approach can be applied to email spam classification with minimal changes.

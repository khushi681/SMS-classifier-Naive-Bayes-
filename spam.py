import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import re
df = pd.read_csv("data/spam.csv", encoding="latin-1")
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
df['message'] = df['message'].str.lower() #data preprocessig


df['message'] = df['message'].apply(
    lambda x: re.sub(r'[^a-zA-Z\s]', '', x).strip()
)
le = LabelEncoder()  # ML cant understand ham and spam hence labelencoder is used to encode to 0 and 1
df['label'] = le.fit_transform(df['label'])

#vectorization
X = df['message']   
y = df['label']  
tfidf = TfidfVectorizer(
    stop_words='english',  
    max_df=0.95            
)
X_tfidf = tfidf.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# lets test the model 
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)
print(cm)


print(classification_report(y_test, y_pred))

import os
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download stopwords if not already downloaded
nltk.download('stopwords')
from nltk.corpus import stopwords

# Function to clean and preprocess text
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return ' '.join(words)

# Folder containing documents
folder_path = "documents"
documents = []
file_names = []

# Read and preprocess text files
for file in os.listdir(folder_path):
    if file.endswith(".txt"):
        with open(os.path.join(folder_path, file), "r", encoding="utf-8") as f:
            text = f.read()
            documents.append(preprocess_text(text))
            file_names.append(file)

# Convert text to numerical vectors using TF-IDF
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

# Compute cosine similarity between documents
similarity_matrix = cosine_similarity(tfidf_matrix)

# Display plagiarism report
print("\nPlagiarism Report:")
for i in range(len(file_names)):
    for j in range(i + 1, len(file_names)):
        print(f"{file_names[i]} <--> {file_names[j]} : {similarity_matrix[i][j]*100:.2f}% similarity")
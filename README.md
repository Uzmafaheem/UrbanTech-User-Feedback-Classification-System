# UrbanTech-User-Feedback-Classification-System
## Automating Feedback Routing with NLP & Naive Bayes
### 📘 Project Overview
- UrbanTech’s transit navigation app receives hundreds of user feedback messages daily — covering issues from route navigation to app usability. Previously, this feedback was manually sorted, slowing response times and creating inconsistent categorization.
- Developed a text classification system to automatically categorize user feedback into three departments:
    - 🗺️ Navigation Issues – Problems with routes, maps, or directions
    - 🚉 Service Updates – Comments on service information accuracy
    - 📱 App Experience – Issues with app functionality or user interface
- By implementing a Naive Bayes–based NLP pipeline, this project streamlines the feedback handling process — improving both internal efficiency and user satisfaction.
### 🎯 Objectives
- Build a text classification pipeline to categorize feedback messages.
- Use Bag-of-Words (BoW) and TF-IDF feature extraction methods.
- Train and evaluate Multinomial Naive Bayes classifiers.
- Compare models and visualize performance using classification metrics.
- Develop a prediction function for real-time message classification.
### 🧠 Methodology
- Step 1: Data Loading & Exploration
    - Loaded and inspected the feedback dataset.
    - Analyzed class distribution and common word patterns using word frequency visualizations.
- Step 2: Text Preprocessing
    - Applied NLP preprocessing to clean and normalize text:
    - Converted text to lowercase
    - Removed punctuation and special characters
    - Tokenized words
    - Removed stopwords (using nltk)
    - Applied lemmatization to reduce words to base forms
- Step 3: Feature Extraction
     - Transformed clean text into numerical features using:
     - CountVectorizer (Bag of Words)
     - TfidfVectorizer (Term Frequency–Inverse Document Frequency)
     - Experimented with unigrams and bigrams to capture contextual meaning.
- Step 4: Model Building
     - Trained Multinomial Naive Bayes (MNB) models using both BoW and TF-IDF features.
     - Implemented with sklearn.naive_bayes.MultinomialNB
    - Tuned hyperparameter alpha for Laplace smoothing
- Step 5: Model Evaluation
     - Evaluated models using:
     - Accuracy, Precision, Recall, F1-score
     - Confusion Matrix to visualize misclassifications
     - Compared performance between BoW and TF-IDF representations
- Step 6: Model Improvement
    - Improved model through:
    - Hyperparameter tuning (alpha values)
    - Inclusion of bigrams
    - Adjusted preprocessing for optimal feature extraction
- Step 7: Prediction Function
      - Built a reusable function: This function integrates directly into UrbanTech’s feedback system to auto-route new feedback messages in real-time.

 ###  📊 Results Summary
Vectorization	              Model	           Accuracy         	F1-Score	        Best Alpha
CountVectorizer        	MultinomialNB	         0.89	              0.88	             1.0
TF-IDF	                MultinomialNB	          0.91	             0.90	             0.5
 - TF-IDF slightly outperformed BoW in both precision and recall.
 - Most indicative words per category provided interpretable insights into user pain points.

### ⚙️ Technologies & Libraries
 - Language: Python 🐍
- Libraries:
      - pandas, numpy – Data manipulation
      - scikit-learn – Machine learning & evaluation
      - nltk – Text preprocessing
      - matplotlib, seaborn – Visualization
 ### 💡 Key Insights
- Automating feedback classification reduces manual sorting time by over 80%.
- Naive Bayes provides transparent, interpretable word-level probabilities, helping UrbanTech understand user concerns.
- Future improvements:
     - Integrate real-time API deployment (e.g., FastAPI or Flask).
     - Experiment with BERT embeddings for richer context understanding.






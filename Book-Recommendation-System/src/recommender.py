import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

def get_recommendations(book_title, df):
    # Prepare features
    df['features'] = df['authors'] + " " + df['title']
    
    # TF-IDF Vectorization
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['features'])
    
    # Calculate similarity
    cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
    
    # Get index
    indices = pd.Series(df.index, index=df['title']).drop_duplicates()
    idx = indices[book_title]
    
    # Get similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:6]  # Top 5 recommendations
    
    # Get book indices
    book_indices = [i[0] for i in sim_scores]
    
    return df.iloc[book_indices]
import pandas as pd

def load_and_clean_data(file_path):
    # Load dataset
    df = pd.read_csv(file_path, on_bad_lines='skip')
    
    # Clean data
    df = df[['title', 'authors', 'average_rating', 'isbn', 'language_code', 'ratings_count']]
    df = df.dropna()
    df = df[df['language_code'] == 'eng']
    
    # Generate cover URLs
    df['image_url'] = df['isbn'].apply(
        lambda x: f"https://covers.openlibrary.org/b/isbn/{x}-L.jpg"
    )
    
    return df
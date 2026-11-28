import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import urllib.parse

# ---------------------- Custom CSS Styling ----------------------
def inject_css(is_login=False):
    if is_login:
        bg_url = "https://www.vis.com.tw/assets/images/overview-page/overview.gif"
    else:
        bg_url = "https://img95.lovepik.com/photo/40106/6069.gif_wh860.gif"

    st.markdown(f"""
    <style>
        .stApp {{
            background-image: url("{bg_url}");
            background-size: cover;
            background-attachment: fixed;
        }}

        /* Sidebar Styling */
        [data-testid="stSidebar"] {{
            background: rgba(255, 255, 255, 0.95) !important;
            border-radius: 15px;
            padding: 20px;
            margin: 10px;
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }}

        /* Book Cards */
        .book-card {{
            background: rgba(255, 255, 255, 0.95);
            border-radius: 15px;
            padding: 20px;
            margin: 15px 0;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            transition: transform 0.3s ease;
        }}
        .book-card:hover {{
            transform: scale(1.02);
        }}

        /* Title Styling */
        h1 {{
            color: { 'white' if is_login else '#2c3e50' } !important;
            border-bottom: 5px solid { 'white' if is_login else '#3498db' };
            padding-bottom: 10px;
        }}

        /* Username & Password Labels */
        label {{
            font-size: 100px !important;
            color: white !important;
            font-weight: bold !important;
        }}
    </style>
    """, unsafe_allow_html=True)

# ---------------------- Data Loading ----------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/books.csv", on_bad_lines='skip')
    df = df[['title', 'authors', 'average_rating', 'isbn', 'ratings_count']].dropna()
    df['image_url'] = df['isbn'].apply(lambda x: f"https://covers.openlibrary.org/b/isbn/{x}-L.jpg")
    return df

# ---------------------- Recommendation System ----------------------
def get_recommendations(title, df):
    tfidf = TfidfVectorizer(stop_words='english')
    df['features'] = df['title'] + ' ' + df['authors']
    tfidf_matrix = tfidf.fit_transform(df['features'])
    cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
    idx = df[df['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    return df.iloc[[i[0] for i in sim_scores[1:6]]]

# ---------------------- User Authentication ----------------------
def login_page():
    inject_css(is_login=True)

    st.title("🔐 Login to Book Recommender")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "admin123":
            st.session_state['logged_in'] = True
            st.session_state['username'] = username
            st.experimental_rerun()
        else:
            st.error("⚠️ Invalid username or password")

def logout():
    if st.button("Logout"):
        st.session_state['logged_in'] = False
        st.session_state['username'] = None
        st.experimental_rerun()

# ---------------------- Main App ----------------------
def main():
    inject_css()
    df = load_data()

    # Sidebar Navigation
    with st.sidebar:
        st.image("https://classroomclipart.com/images/gallery/Animations/girl-reading-book-animated-clipart.gif", width=400)
        st.markdown("## 📚 Navigation")
        page = st.radio("", [
            "🔍 Search", 
            "🌟 Trending", 
            "🤖 Recommendations", 
            "📈 Statistics",
            "🛠️ Settings",
            "📚 About"
        ])
        st.markdown("---")

        if page != "📈 Statistics":
            st.markdown("### Top Rated Books")
            top_books = df.sort_values(by='average_rating', ascending=False).head(5)
            for _, row in top_books.iterrows():
                st.write(f"**{row['title']}** - ⭐ {row['average_rating']}")

        if page == "🛠️ Settings":
            st.markdown("### Settings")
            st.write("Here you can add your app settings later.")
        elif page == "📚 About":
            st.markdown("### About This App")
            st.write("Discover books using AI-powered recommendations.")
            st.write("Built with ❤️ using Streamlit.")

        logout()

    # Main Content
    if page == "🔍 Search":
        st.header("📚 SmartReads 📚")
        search_query = st.text_input("Search by title or author:")
        if search_query:
            results = df[df['title'].str.contains(search_query, case=False) | 
                         df['authors'].str.contains(search_query, case=False)]
            for _, row in results.head(10).iterrows():
                amazon_search_url = f"https://www.amazon.in/s?k={urllib.parse.quote(row['title'])}+book"
                st.markdown(f"""
                <div class="book-card">
                    <div style="display: flex; gap: 20px;">
                        <img src="{row['image_url']}" width="120" style="border-radius: 8px;">
                        <div>
                            <h3>{row['title']}</h3>
                            <p>👤 {row['authors']}</p>
                            <p>⭐ {row['average_rating']} ({row['ratings_count']} ratings)</p>
                            <a href="{amazon_search_url}" target="_blank" style="text-decoration:none;">
                                <button style="
                                    background-color: #FF9900;
                                    color: white;
                                    border: none;
                                    padding: 8px 16px;
                                    border-radius: 5px;
                                    cursor: pointer;
                                    font-weight: bold;
                                    margin-top: 10px;">
                                    Buy on Amazon
                                </button>
                            </a>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    elif page == "🌟 Trending":
        st.header("Trending Books")
        trending_books = df.sort_values(['ratings_count', 'average_rating'], ascending=False).head(10)
        cols = st.columns(2)
        for idx, (_, row) in enumerate(trending_books.iterrows()):
            amazon_search_url = f"https://www.amazon.in/s?k={urllib.parse.quote(row['title'])}+book"
            with cols[idx % 2]:
                st.markdown(f"""
                <div class="book-card">
                    <img src="{row['image_url']}" width="100%" style="border-radius: 8px;">
                    <h4>{row['title']}</h4>
                    <p>👤 {row['authors']}</p>
                    <p>⭐ {row['average_rating']}</p>
                    <a href="{amazon_search_url}" target="_blank" style="text-decoration:none;">
                        <button style="
                            background-color: #FF9900;
                            color: white;
                            border: none;
                            padding: 8px 16px;
                            border-radius: 5px;
                            cursor: pointer;
                            font-weight: bold;
                            margin-top: 10px;">
                            Buy on Amazon
                        </button>
                    </a>
                </div>
                """, unsafe_allow_html=True)

    elif page == "🤖 Recommendations":
        st.header("AI Recommendations")
        selected_book = st.selectbox("Select a book you like:", df['title'])
        if st.button("Generate Recommendations"):
            recommendations = get_recommendations(selected_book, df)
            cols = st.columns(5)
            for idx, (_, row) in enumerate(recommendations.iterrows()):
                amazon_search_url = f"https://www.amazon.in/s?k={urllib.parse.quote(row['title'])}+book"
                with cols[idx % 5]:
                    st.markdown(f"""
                    <div class="book-card">
                        <img src="{row['image_url']}" width="100%" style="border-radius: 8px;">
                        <p style="font-weight:600; margin-top:10px;">{row['title']}</p>
                        <p>⭐ {row['average_rating']}</p>
                        <a href="{amazon_search_url}" target="_blank" style="text-decoration:none;">
                            <button style="
                                background-color: #FF9900;
                                color: white;
                                border: none;
                                padding: 8px 16px;
                                border-radius: 5px;
                                cursor: pointer;
                                font-weight: bold;
                                margin-top: 10px;">
                                Buy on Amazon 🛒
                            </button>
                        </a>
                    </div>
                    """, unsafe_allow_html=True)

    elif page == "📈 Statistics":
        st.header("📊 Statistics and Insights")
        st.write("Distribution of Average Ratings")
        fig, ax = plt.subplots()
        df['average_rating'].hist(bins=20, ax=ax)
        ax.set_xlabel("Average Rating")
        ax.set_ylabel("Number of Books")
        st.pyplot(fig)

# ---------------------- Entry Point ----------------------
def run_app():
    if 'logged_in' not in st.session_state:
        st.session_state['logged_in'] = False
        st.session_state['username'] = None

    if not st.session_state['logged_in']:
        login_page()
    else:
        st.sidebar.write(f"👋 Welcome, **{st.session_state['username']}!**")
        main()

if __name__ == "__main__":
    run_app()

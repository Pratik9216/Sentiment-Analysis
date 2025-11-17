import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from textblob import TextBlob
from wordcloud import WordCloud
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Amazon Food Reviews Sentiment Analysis",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_data(sample_size=50000):
    df = pd.read_csv('attached_assets/Reviews.csv')
    df_sample = df.sample(n=min(sample_size, len(df)), random_state=42)
    
    df_sample['Text'] = df_sample['Text'].fillna("")
    df_sample['Summary'] = df_sample['Summary'].fillna("")
    df_sample['Score'] = df_sample['Score'].fillna(df_sample['Score'].median())
    
    df_sample = df_sample.drop_duplicates(subset=['ProductId', 'Time', 'Text'])
    
    df_sample['Date'] = pd.to_datetime(df_sample['Time'], unit='s')
    df_sample['Year'] = df_sample['Date'].dt.year
    df_sample['Month'] = df_sample['Date'].dt.month
    df_sample['YearMonth'] = df_sample['Date'].dt.to_period('M').astype(str)
    
    return df_sample

@st.cache_data
def perform_sentiment_analysis(df):
    df = df.copy()
    
    def get_sentiment(text):
        try:
            blob = TextBlob(str(text))
            return blob.sentiment.polarity, blob.sentiment.subjectivity
        except:
            return 0, 0
    
    sample_for_sentiment = df.head(10000)
    
    sentiments = sample_for_sentiment['Text'].apply(get_sentiment)
    sample_for_sentiment['Polarity'] = sentiments.apply(lambda x: x[0])
    sample_for_sentiment['Subjectivity'] = sentiments.apply(lambda x: x[1])
    
    sample_for_sentiment['Sentiment'] = sample_for_sentiment['Polarity'].apply(
        lambda x: 'Positive' if x > 0.1 else ('Negative' if x < -0.1 else 'Neutral')
    )
    
    df.loc[sample_for_sentiment.index, 'Polarity'] = sample_for_sentiment['Polarity']
    df.loc[sample_for_sentiment.index, 'Subjectivity'] = sample_for_sentiment['Subjectivity']
    df.loc[sample_for_sentiment.index, 'Sentiment'] = sample_for_sentiment['Sentiment']
    
    df['Polarity'] = df['Polarity'].fillna(0)
    df['Subjectivity'] = df['Subjectivity'].fillna(0)
    df['Sentiment'] = df['Sentiment'].fillna('Neutral')
    
    return df

@st.cache_data
def generate_wordcloud_data(df, sentiment_filter=None):
    if sentiment_filter:
        text = ' '.join(df[df['Sentiment'] == sentiment_filter]['Text'].head(1000))
    else:
        text = ' '.join(df['Text'].head(1000))
    
    if text.strip():
        wordcloud = WordCloud(width=800, height=400, background_color='white', 
                            colormap='viridis', max_words=100).generate(text)
        return wordcloud
    return None

st.sidebar.title("🍔 Navigation")
page = st.sidebar.radio("Go to", [
    "📊 Overview",
    "🔍 Data Exploration", 
    "💭 Sentiment Analysis",
    "📈 Trends & Patterns",
    "📝 Sample Reviews"
])

df = load_data()
df_with_sentiment = perform_sentiment_analysis(df)

if page == "📊 Overview":
    st.title("🍔 Amazon Fine Food Reviews - Sentiment Analysis Dashboard")
    st.markdown("---")
    
    st.markdown("""
    ### 📋 Project Overview
    This dashboard presents a comprehensive sentiment analysis of **Amazon Fine Food Reviews**. 
    The project analyzes customer reviews to uncover insights about product satisfaction, 
    sentiment trends, and review helpfulness.
    
    #### 🎯 Key Objectives:
    - Analyze sentiment patterns in customer reviews
    - Identify correlations between ratings and helpfulness
    - Discover temporal trends in review sentiment
    - Provide interactive data exploration tools
    """)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📊 Total Reviews", f"{len(df):,}")
    with col2:
        st.metric("⭐ Average Rating", f"{df['Score'].mean():.2f}")
    with col3:
        st.metric("🗓️ Time Span", f"{df['Year'].min()} - {df['Year'].max()}")
    with col4:
        st.metric("🛍️ Unique Products", f"{df['ProductId'].nunique():,}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("⭐ Score Distribution")
        score_counts = df['Score'].value_counts().sort_index()
        fig = px.bar(x=score_counts.index, y=score_counts.values,
                    labels={'x': 'Rating', 'y': 'Count'},
                    color=score_counts.values,
                    color_continuous_scale='blues')
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📅 Reviews Over Time")
        reviews_by_year = df.groupby('Year').size().reset_index(name='Count')
        fig = px.line(reviews_by_year, x='Year', y='Count',
                     markers=True)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    st.subheader("🔬 Data Processing Pipeline")
    
    pipeline_cols = st.columns(5)
    with pipeline_cols[0]:
        st.info("**1. Data Loading**\n\n568K+ reviews")
    with pipeline_cols[1]:
        st.info("**2. Cleaning**\n\nDuplicates & nulls")
    with pipeline_cols[2]:
        st.info("**3. Feature Engineering**\n\nDates, sentiment")
    with pipeline_cols[3]:
        st.info("**4. Analysis**\n\nPatterns & trends")
    with pipeline_cols[4]:
        st.info("**5. Visualization**\n\nInteractive charts")

elif page == "🔍 Data Exploration":
    st.title("🔍 Data Exploration")
    st.markdown("---")
    
    tab1, tab2, tab3 = st.tabs(["📊 Statistics", "📈 Distributions", "🔗 Correlations"])
    
    with tab1:
        st.subheader("Dataset Statistics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("##### Numerical Features")
            numeric_stats = df[['Score', 'HelpfulnessNumerator', 'HelpfulnessDenominator']].describe()
            st.dataframe(numeric_stats, use_container_width=True)
        
        with col2:
            st.markdown("##### Categorical Features")
            cat_stats = pd.DataFrame({
                'Unique Products': [df['ProductId'].nunique()],
                'Unique Users': [df['UserId'].nunique()],
                'Unique Profiles': [df['ProfileName'].nunique()],
                'Total Reviews': [len(df)]
            }).T
            cat_stats.columns = ['Count']
            st.dataframe(cat_stats, use_container_width=True)
        
        st.markdown("##### Top 10 Most Reviewed Products")
        top_products = df['ProductId'].value_counts().head(10).reset_index()
        top_products.columns = ['Product ID', 'Number of Reviews']
        st.dataframe(top_products, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Helpfulness Numerator Distribution")
            fig = px.histogram(df[df['HelpfulnessNumerator'] <= 50], 
                             x='HelpfulnessNumerator',
                             nbins=50,
                             color_discrete_sequence=['#636EFA'])
            fig.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Review Length Distribution")
            df['TextLength'] = df['Text'].str.len()
            fig = px.histogram(df[df['TextLength'] <= 2000], 
                             x='TextLength',
                             nbins=50,
                             color_discrete_sequence=['#EF553B'])
            fig.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Score vs Helpfulness")
        help_ratio = df.copy()
        help_ratio['HelpfulnessRatio'] = help_ratio.apply(
            lambda x: x['HelpfulnessNumerator'] / x['HelpfulnessDenominator'] 
            if x['HelpfulnessDenominator'] > 0 else 0, axis=1
        )
        help_ratio = help_ratio[help_ratio['HelpfulnessDenominator'] >= 5]
        
        avg_help = help_ratio.groupby('Score')['HelpfulnessRatio'].mean().reset_index()
        fig = px.bar(avg_help, x='Score', y='HelpfulnessRatio',
                    labels={'HelpfulnessRatio': 'Average Helpfulness Ratio'},
                    color='HelpfulnessRatio',
                    color_continuous_scale='Teal')
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("Feature Correlations")
        
        corr_data = df[['Score', 'HelpfulnessNumerator', 'HelpfulnessDenominator']].corr()
        
        fig = px.imshow(corr_data, 
                       text_auto='.2f',
                       color_continuous_scale='RdBu_r',
                       aspect='auto')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

elif page == "💭 Sentiment Analysis":
    st.title("💭 Sentiment Analysis")
    st.markdown("---")
    
    tab1, tab2, tab3 = st.tabs(["😊 Sentiment Overview", "☁️ Word Clouds", "📊 Polarity Analysis"])
    
    with tab1:
        sentiment_counts = df_with_sentiment['Sentiment'].value_counts()
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("😊 Positive", f"{sentiment_counts.get('Positive', 0):,}")
        with col2:
            st.metric("😐 Neutral", f"{sentiment_counts.get('Neutral', 0):,}")
        with col3:
            st.metric("😞 Negative", f"{sentiment_counts.get('Negative', 0):,}")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Sentiment Distribution")
            fig = px.pie(values=sentiment_counts.values, 
                        names=sentiment_counts.index,
                        color=sentiment_counts.index,
                        color_discrete_map={'Positive': '#00CC96', 
                                          'Neutral': '#FFA15A',
                                          'Negative': '#EF553B'})
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Sentiment by Rating Score")
            sentiment_by_score = df_with_sentiment.groupby(['Score', 'Sentiment']).size().reset_index(name='Count')
            fig = px.bar(sentiment_by_score, x='Score', y='Count', color='Sentiment',
                        barmode='group',
                        color_discrete_map={'Positive': '#00CC96', 
                                          'Neutral': '#FFA15A',
                                          'Negative': '#EF553B'})
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Word Clouds by Sentiment")
        
        sentiment_option = st.selectbox("Select Sentiment", 
                                       ['All Reviews', 'Positive', 'Neutral', 'Negative'])
        
        with st.spinner("Generating word cloud..."):
            if sentiment_option == 'All Reviews':
                wc = generate_wordcloud_data(df_with_sentiment)
            else:
                wc = generate_wordcloud_data(df_with_sentiment, sentiment_option)
            
            if wc:
                fig, ax = plt.subplots(figsize=(12, 6))
                ax.imshow(wc, interpolation='bilinear')
                ax.axis('off')
                st.pyplot(fig)
            else:
                st.warning("Not enough data to generate word cloud")
    
    with tab3:
        st.subheader("Polarity and Subjectivity Analysis")
        
        df_sentiment_filtered = df_with_sentiment[
            (df_with_sentiment['Polarity'] != 0) | 
            (df_with_sentiment['Subjectivity'] != 0)
        ].head(5000)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(df_sentiment_filtered, x='Polarity', 
                             nbins=50,
                             color_discrete_sequence=['#AB63FA'],
                             labels={'Polarity': 'Sentiment Polarity'})
            fig.update_layout(height=350, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.histogram(df_sentiment_filtered, x='Subjectivity', 
                             nbins=50,
                             color_discrete_sequence=['#19D3F3'],
                             labels={'Subjectivity': 'Sentiment Subjectivity'})
            fig.update_layout(height=350, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Polarity vs Subjectivity Scatter")
        fig = px.scatter(df_sentiment_filtered, x='Polarity', y='Subjectivity',
                        color='Score',
                        opacity=0.5,
                        color_continuous_scale='Viridis')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

elif page == "📈 Trends & Patterns":
    st.title("📈 Trends & Patterns")
    st.markdown("---")
    
    tab1, tab2, tab3 = st.tabs(["📅 Time Series", "🔥 Product Insights", "👥 User Behavior"])
    
    with tab1:
        st.subheader("Review Trends Over Time")
        
        monthly_reviews = df.groupby('YearMonth').agg({
            'Score': 'mean',
            'Id': 'count'
        }).reset_index()
        monthly_reviews.columns = ['YearMonth', 'AvgScore', 'Count']
        monthly_reviews = monthly_reviews.sort_values('YearMonth')
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig.add_trace(
            go.Scatter(x=monthly_reviews['YearMonth'], y=monthly_reviews['Count'],
                      name="Review Count", line=dict(color='#636EFA')),
            secondary_y=False
        )
        
        fig.add_trace(
            go.Scatter(x=monthly_reviews['YearMonth'], y=monthly_reviews['AvgScore'],
                      name="Average Score", line=dict(color='#EF553B')),
            secondary_y=True
        )
        
        fig.update_xaxes(title_text="Month")
        fig.update_yaxes(title_text="Number of Reviews", secondary_y=False)
        fig.update_yaxes(title_text="Average Score", secondary_y=True)
        fig.update_layout(height=450)
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Score Distribution by Year")
        score_by_year = df.groupby(['Year', 'Score']).size().reset_index(name='Count')
        fig = px.bar(score_by_year, x='Year', y='Count', color='Score',
                    color_continuous_scale='Blues')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Top Rated Products")
        
        product_stats = df.groupby('ProductId').agg({
            'Score': ['mean', 'count'],
            'HelpfulnessNumerator': 'sum'
        }).reset_index()
        product_stats.columns = ['ProductId', 'AvgScore', 'ReviewCount', 'TotalHelpfulness']
        product_stats = product_stats[product_stats['ReviewCount'] >= 10]
        top_products = product_stats.nlargest(20, 'AvgScore')
        
        fig = px.bar(top_products, x='ProductId', y='AvgScore',
                    color='ReviewCount',
                    hover_data=['ReviewCount', 'TotalHelpfulness'],
                    labels={'AvgScore': 'Average Score'},
                    color_continuous_scale='Greens')
        fig.update_layout(height=400, showlegend=True)
        fig.update_xaxes(showticklabels=False)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Product Performance Matrix")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Products with 5-star average", 
                     f"{len(product_stats[product_stats['AvgScore'] == 5])}")
        with col2:
            st.metric("Products with 10+ reviews", 
                     f"{len(product_stats[product_stats['ReviewCount'] >= 10])}")
    
    with tab3:
        st.subheader("User Activity Analysis")
        
        user_stats = df.groupby('UserId').agg({
            'Score': ['mean', 'count'],
        }).reset_index()
        user_stats.columns = ['UserId', 'AvgScore', 'ReviewCount']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Total Unique Users", f"{df['UserId'].nunique():,}")
            st.metric("Average Reviews per User", f"{user_stats['ReviewCount'].mean():.2f}")
        
        with col2:
            st.metric("Most Active User Reviews", f"{user_stats['ReviewCount'].max()}")
            st.metric("Median Reviews per User", f"{user_stats['ReviewCount'].median():.0f}")
        
        st.subheader("Review Count Distribution")
        review_dist = user_stats['ReviewCount'].value_counts().head(20).sort_index()
        fig = px.bar(x=review_dist.index, y=review_dist.values,
                    labels={'x': 'Number of Reviews', 'y': 'Number of Users'},
                    color=review_dist.values,
                    color_continuous_scale='Purp')
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

elif page == "📝 Sample Reviews":
    st.title("📝 Sample Reviews Browser")
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        score_filter = st.multiselect("Filter by Score", 
                                     options=sorted(df['Score'].unique()),
                                     default=sorted(df['Score'].unique()))
    
    with col2:
        if 'Sentiment' in df_with_sentiment.columns:
            sentiment_filter = st.multiselect("Filter by Sentiment",
                                            options=['Positive', 'Neutral', 'Negative'],
                                            default=['Positive', 'Neutral', 'Negative'])
        else:
            sentiment_filter = []
    
    with col3:
        min_helpfulness = st.slider("Minimum Helpfulness Votes", 
                                   min_value=0, 
                                   max_value=50, 
                                   value=0)
    
    filtered_df = df_with_sentiment[
        (df_with_sentiment['Score'].isin(score_filter)) &
        (df_with_sentiment['HelpfulnessNumerator'] >= min_helpfulness)
    ]
    
    if sentiment_filter and 'Sentiment' in df_with_sentiment.columns:
        filtered_df = filtered_df[filtered_df['Sentiment'].isin(sentiment_filter)]
    
    st.markdown(f"**Showing {len(filtered_df):,} reviews**")
    
    num_display = st.slider("Number of reviews to display", 
                           min_value=5, 
                           max_value=50, 
                           value=10)
    
    sample_reviews = filtered_df.sample(n=min(num_display, len(filtered_df)))
    
    for idx, row in sample_reviews.iterrows():
        with st.expander(f"⭐ {row['Score']} - {row['Summary'][:100]}..."):
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.markdown(f"**Review:** {row['Text'][:500]}...")
                st.markdown(f"**Product ID:** {row['ProductId']}")
                st.markdown(f"**Date:** {row['Date'].strftime('%Y-%m-%d')}")
            
            with col2:
                if 'Sentiment' in row and pd.notna(row['Sentiment']):
                    sentiment_color = {
                        'Positive': '🟢',
                        'Neutral': '🟡', 
                        'Negative': '🔴'
                    }
                    st.markdown(f"**Sentiment:** {sentiment_color.get(row['Sentiment'], '')} {row['Sentiment']}")
                    if pd.notna(row['Polarity']):
                        st.markdown(f"**Polarity:** {row['Polarity']:.3f}")
                
                st.markdown(f"**Helpful:** {row['HelpfulnessNumerator']}/{row['HelpfulnessDenominator']}")

st.sidebar.markdown("---")
st.sidebar.markdown("""
### 📖 About
This dashboard analyzes **Amazon Fine Food Reviews** 
to uncover sentiment patterns and trends.

**Dataset:** 568K+ reviews  
**Time Range:** 2000-2012  
**Features:** Ratings, text, helpfulness
""")

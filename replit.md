# Amazon Food Reviews Sentiment Analysis

## Overview

This project is a sentiment analysis application for Amazon food reviews built with Streamlit. It provides interactive data visualization and natural language processing capabilities to analyze customer sentiment from review data. The application loads review data from a CSV file, performs sentiment analysis using TextBlob, and presents insights through interactive charts and visualizations using Plotly and other visualization libraries.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit for rapid web application development
- **Visualization Libraries**: 
  - Plotly Express and Plotly Graph Objects for interactive charts
  - Seaborn and Matplotlib for statistical visualizations
  - WordCloud for text visualization
- **Layout**: Wide layout with expandable sidebar for controls and filters
- **Caching Strategy**: Uses `@st.cache_data` decorator to cache data loading and sentiment analysis operations, improving performance for repeated operations

### Data Processing Pipeline
- **Data Loading**: CSV-based data source with configurable sampling (default 50,000 records)
- **Data Cleaning**: 
  - Fills missing text fields with empty strings
  - Fills missing scores with median values
  - Removes duplicates based on ProductId, Time, and Text
- **Feature Engineering**:
  - Converts Unix timestamps to datetime objects
  - Extracts Year, Month, and YearMonth for temporal analysis
  - Generates sentiment polarity and subjectivity scores using TextBlob

### Sentiment Analysis Engine
- **NLP Library**: TextBlob for sentiment analysis
- **Metrics Calculated**:
  - Polarity: Measures positive/negative sentiment (-1 to +1)
  - Subjectivity: Measures opinion vs. fact (0 to 1)
- **Error Handling**: Try-except blocks to handle text processing failures gracefully

### Data Model
- **Primary Data Source**: Reviews.csv located in attached_assets directory
- **Key Fields**:
  - ProductId: Product identifier
  - Score: Numerical rating
  - Text: Full review text
  - Summary: Review summary
  - Time: Unix timestamp
  - UserId: User identifier (implied from standard Amazon review datasets)

## External Dependencies

### Python Libraries
- **streamlit**: Web application framework
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **plotly**: Interactive visualization (express and graph_objects modules)
- **seaborn**: Statistical data visualization
- **matplotlib**: Plotting library
- **textblob**: Natural language processing and sentiment analysis
- **wordcloud**: Text visualization for word frequency

### Data Dependencies
- **Reviews.csv**: Amazon food reviews dataset stored in `attached_assets/` directory
- Expected schema includes: ProductId, Score, Text, Summary, Time, UserId (standard Amazon review format)

### Configuration
- **Page Config**: Custom page title, icon (🍔), wide layout, expanded sidebar
- **Warning Suppression**: Configured to ignore Python warnings for cleaner output
- **Random State**: Fixed at 42 for reproducible sampling
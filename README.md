# Player Statistics Predictor

Website: https://player-statistics-predictor.onrender.com/

Player Statistics Predictor is a Python-based project designed to predict season statistics for players in an online college basketball game (http://onlinecollegebasketball.org). By leveraging web scraping, data preprocessing, and machine learning techniques, this project aims to provide accurate predictions of player performance metrics.

## Features

- **Advanced Box Score Analyzer**: Upload a saved game HTML page to get a Barttorvik-style advanced box score with team/player advanced stats (TS%, eFG%, USG%, ORtg/DRtg, rebound/assist/turnover rates using a 0.475 free-throw coefficient), per-player EPM from the EPM+ box-score model, and a PBP breakdown of shot types, distances, drives, and defensive schemes.
- **Web Scraping**: Utilized BeautifulSoup to collect thousands of player statistics from an online college basketball game and store them in a CSV file.
- **Data Preprocessing**: Cleaned and processed over 10,000 data points to ensure the machine learning model received high-quality input data.
- **Machine Learning**: Implemented a Ridge Regression model to predict player statistics, enhancing predictive accuracy through advanced preprocessing techniques.
- **Comprehensive Pipeline**: Integrated data collection, preprocessing, model training, and prediction into a streamlined process.

## Technologies Used

- **Programming Language**: Python
- **Libraries and Tools**:
  - BeautifulSoup (Web scraping)
  - Scikit-Learn (Machine learning)
  - Pandas (Data manipulation and analysis)

## Usage

1. **Make predictions** for player stats:  
   [https://player-statistics-predictor.onrender.com/](https://player-statistics-predictor.onrender.com/)

2. **Input a player URL** from [http://onlinecollegebasketball.org](http://onlinecollegebasketball.org)  
   Example: `http://onlinecollegebasketball.org/player/198167`


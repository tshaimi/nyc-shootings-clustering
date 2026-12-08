# NYC Shooting Incidents: PCA + K-means Clustering

Unsupervised analysis of the public **NYPD Shooting Incident dataset** (NYC Open Data, 2006 to present, about 24,000 incidents) to see whether shootings follow repeatable patterns in time, place, and setting. Unsupervised machine learning course project, Hult International Business School (Spring 2026).

## What I did
1. **Cleaning**: removed duplicates, dropped a location-description column that was about 60% missing, and removed fewer than 150 rows with missing coordinates or jurisdiction, leaving 23,821 incidents.
2. **Feature engineering**: built year, month, day-of-week, and hour features from the timestamp, added two interaction terms, one-hot encoded borough, precinct, and location class, and standardized the numeric features (103 features in total).
3. **PCA**: **26 principal components keep 95.1% of the variance**, so 103 features shrink to 26.
4. **K-means** on the PCA space: the elbow method flattens around 3 to 4 clusters, so I chose **k = 4** and profiled each cluster on the original features.

## Findings
- Shootings peak late at night (about 8 pm to 2 am), on Fridays and Saturdays, and in summer (June to August).
- Brooklyn and the Bronx account for the largest share and Staten Island the smallest. Streets and residential housing are the most common settings.
- The four clusters separate residential-area incidents, late-night street incidents, and borough or precinct hotspots. In other words, the incidents are not random: they group by time, location, and environment.

## Run it
Download the CSV from NYC Open Data ("NYPD Shooting Incident Data (Historic)") and open the notebook in Colab.

**Stack:** Python, pandas, scikit-learn (StandardScaler, PCA, KMeans), seaborn

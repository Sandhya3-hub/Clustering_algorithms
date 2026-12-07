# -*- coding: utf-8 -*-
"""
Created on Wed Feb 16 18:39:09 2022

@author: Dell
"""
# ============================================================
# CRIME DATA ANALYSIS
# USING AGGLOMERATIVE (HIERARCHICAL) CLUSTERING
# ============================================================

# ------------------------------------------------------------
# BUSINESS UNDERSTANDING
# ------------------------------------------------------------
# 1. Business Problem Statement:
# Crime rates vary significantly across different states
# in the United States. Understanding crime patterns using
# multiple crime indicators simultaneously is complex.

# 2. Simplified Context of the Problem:
# Policymakers need to identify states with similar crime
# profiles to allocate law enforcement resources, plan
# interventions, and design crime prevention strategies.

# 3. Problem Identification:
# - Multiple crime indicators
# - Different data scales
# - No predefined crime categories

# 4. Business Objective:
# Maximize: Understanding of similarity among states
# Minimize: Manual and subjective comparison
# Enable: Crime pattern segmentation

# 5. Stakeholder Expectations:
# Government agencies, law enforcement departments,
# policy planners, and researchers expect interpretable clusters.

# 6. Constraints & Limitations:
# - Crime data scale differences
# - Sensitivity to distance metrics
# - Subjective choice of number of clusters

# 7. Feasibility Check:
# Data is numerical and suitable for distance-based clustering.

# 8. Success Criteria:
# Business Success Criteria:
# - Meaningful crime-based state groupings
# - Actionable law & order insights
#
# ML Success Criteria:
# - Reasonable cluster separation
# - Stable and interpretable clusters


# ------------------------------------------------------------
# DATA UNDERSTANDING
# ------------------------------------------------------------
'''
| Feature Name | Description                                   | Type        | Relevance |
|--------------|-----------------------------------------------|-------------|----------|
| State        | Name of the US state                           | Nominal     | Identifier only |
| Murder       | Murder rate per 100,000 population             | Continuous  | High |
| Assault      | Assault rate per 100,000 population            | Continuous  | High |
| UrbanPop     | Percentage of urban population                 | Continuous  | Moderate |
| Rape         | Rape rate per 100,000 population               | Continuous  | High |
| Target       | —                                              | —           | Not applicable |
'''

# Key Insights:
# - Dataset contains only numerical crime indicators
# - No target variable → Unsupervised learning problem
# - Scale normalization is mandatory


# ------------------------------------------------------------
# STEP 1: IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, PowerTransformer

# ------------------------------------------------------------
# STEP 2: LOAD THE DATASET
# ------------------------------------------------------------
crime1 = pd.read_csv("crime_data.csv")

# Preview data
print(crime1.head())


# ------------------------------------------------------------
# STEP 3: BASIC EDA – STRUCTURE CHECK
# ------------------------------------------------------------
print("\nData Types:\n", crime1.dtypes)
print("\nShape:", crime1.shape)
print("Size :", crime1.size)


# ------------------------------------------------------------
# STEP 4: SUMMARY STATISTICS
# ------------------------------------------------------------
print("\nSummary Statistics:\n", crime1.describe())


# ------------------------------------------------------------
# BUSINESS MOMENT DECISIONS
# ------------------------------------------------------------

# First Moment – Mean
print("\nMean:\n", crime1.mean(numeric_only=True))

# Second Moment – Variance & Std Dev
print("\nVariance:\n", crime1.var(numeric_only=True))
print("\nStd Dev:\n", crime1.std(numeric_only=True))

# Third Moment – Skewness
print("\nSkewness:\n", crime1.skew(numeric_only=True))
'''Skewness:
 Murder      0.393956
Assault     0.234410
UrbanPop   -0.226009
Rape        0.801200'''
# Fourth Moment – Kurtosis
print("\nKurtosis:\n", crime1.kurtosis(numeric_only=True))


# ------------------------------------------------------------
# STEP 5: UNIVARIATE ANALYSIS (HISTOGRAMS)
# ------------------------------------------------------------
crime1.select_dtypes(include="number").hist(
    figsize=(10, 8),
    edgecolor="black"
)
plt.suptitle("Histograms of Crime Indicators")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# STEP 6: DATA PREPROCESSING
# ------------------------------------------------------------
# Drop state column (identifier)
crime = crime1.drop(["Unnamed: 0"], axis=1)
#1. Handling  Outliers from Dataset
from feature_engine.outliers import Winsorizer    
outlier=['Assault','Murder','UrbanPop']
for col in outlier: 
    winsor= Winsorizer(
         capping_method= 'iqr',
         tail='both',
         fold=1.5,
         variables=[col]
         )
    #print(crime.columns.tolist())
    df_t=winsor.fit_transform(crime[[col]])
#sns.boxplot(df['Sales'])
    sns.boxplot(df_t[col])


# ------------------------------------------------------------
# STEP 7: NORMALIZATION (MIN–MAX SCALING)
# ------------------------------------------------------------
# Distance-based clustering requires normalization
def norm_func(i):
    return (i - i.min()) / (i.max() - i.min())

df_norm = norm_func(crime)

# Verify normalized data
#print("\nNormalized Data Summary:\n", df_norm.describe())


# Finding optimal K using Elbow Method (with Standardized data)
TWSS=[]
k_range=list(range(2,8))

for k in k_range:
    kmeans=KMeans(n_clusters=k,random_state=42)
    kmeans.fit(df_norm)
    TWSS.append(kmeans.inertia_)
    
   
# plot Elbow Curve
plt.plot(k_range,TWSS,'ro-')
plt.xlabel('M=Number of Clusters')
plt.ylabel('Total WSS')
plt.title('Elbow Curve to detrmine optimal K')

#shows k=4 as an optimal clusters for given data
#-------------------------------------------------------------------------------
#Step 7: KMeans Clustering
#---------------------------------------------------------------------------------
model=KMeans(n_clusters=4,random_state=42)
model.fit(df_norm)

#Add cluster labels to the original dataset
crime['Cluster']=model.labels_

#Rearranging columns to bring cluster first
crime=crime[['Cluster']+list(crime.columns[:-1])]

#now check the data1 dataframe
crime.groupby(crime['Cluster']).mean(numeric_only=True)

# Check how many passengers in cluster
print("Cluster Sizes:\n", crime['Cluster'].value_counts().sort_index())
'''Cluster Sizes:
 Cluster
0    13
1    11
2    17
3     9'''
# ------------------------------------------------------------
# STEP 10: CLUSTER PROFILING
# ------------------------------------------------------------
#Clustering Performance Mertics----------------
from sklearn.metrics import silhouette_score,davies_bouldin_score,calinski_harabasz_score
labels=model.labels_
silhouette=silhouette_score(df_norm,labels)
silhouette
'''
#0.34(KMeans)
#0.31(Agglomerative)
Range: -1 to +1

Meaning: Measures how similar points are to their own cluster vs. other clusters.

Interpretation:

0.7 – 1.0: Strong, well-separated clusters

0.5 – 0.7: Reasonable separation

0.25 – 0.5: Weak to moderate separation

< 0.25: Poor clustering

Your case (0.34):

weak to moderate seperation. clusters may overlapped
 '''

db_index=davies_bouldin_score(df_norm,labels)
db_index
'''
Davies–Bouldin Index =1.03(KMeans)
                     =1.06(Agglomerative)
                    
Range: 0 → ∞

Meaning: Lower means better separation and compactness.

Interpretation:

< 1.0: Good separation

1.0 – 2.0: Acceptable

> 2.0: Poor separation

Your case (1.00):
    indicating reasonable separation between  3  segments without heavy overlap.

'''
ch_index=calinski_harabasz_score(df_norm, labels)
ch_index
'''
Calinski–Harabasz Index = 39.04(KMeans)
                        =36.18(Agglomerative)
Range: No fixed max, higher is better.

Meaning: which measures the ratio of between-cluster separation to within-cluster spread—where a higher number indicates tighter, more distinct clusters.
Interpretation:
Higher values indicate better-defined clusters.
Best used comparatively — check which k gives the highest value.


'''


#Checking Clustering performance metrics for both clustering algorithm with for k=2 to 6
for k in range(2, 7):
     km_labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(df_norm)
    
    
     print(f"k={k} |  "
          f"KMeans CH: {calinski_harabasz_score(df_norm, km_labels):.2f} "
          f"(Sil: {silhouette_score(df_norm, km_labels):.3f})"
          f"(db_index:{davies_bouldin_score(df_norm,km_labels):.3f})")


print("EDA + Agglomerative Clustering on Crime Data Completed Successfully ✅")

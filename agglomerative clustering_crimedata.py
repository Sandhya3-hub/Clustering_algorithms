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

from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import AgglomerativeClustering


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

# ------------------------------------------------------------
# STEP 7: NORMALIZATION (MIN–MAX SCALING)
# ------------------------------------------------------------
# Distance-based clustering requires normalization
def norm_func(i):
    return (i - i.min()) / (i.max() - i.min())

df_norm = norm_func(crime)

# Verify normalized data
#print("\nNormalized Data Summary:\n", df_norm.describe())


# ------------------------------------------------------------
# STEP 8: DENDROGRAM (CLUSTER TENDENCY ANALYSIS)
# ------------------------------------------------------------
z = linkage(
    df_norm,
    method="complete",
    metric="euclidean"
)

plt.figure(figsize=(15, 8))
plt.title("Hierarchical Clustering Dendrogram – Crime Data")
plt.xlabel("State Index")
plt.ylabel("Distance")
dendrogram(z, leaf_rotation=0, leaf_font_size=10)
plt.show()

# Inference:
# Dendrogram suggests approximately 4 clusters


# ------------------------------------------------------------
# STEP 9: AGGLOMERATIVE CLUSTERING MODEL
# ------------------------------------------------------------
from sklearn.cluster import AgglomerativeClustering

h_complete = AgglomerativeClustering(
    n_clusters=4,          # Number of clusters to form
    linkage="complete",    # Complete linkage (max distance between clusters)
    metric="euclidean"     # Distance metric (replaces 'affinity')
)
cluster_labels = h_complete.fit_predict(df_norm)

# Attach cluster labels
crime["clust"] = cluster_labels


# ------------------------------------------------------------
# STEP 10: CLUSTER PROFILING
# ------------------------------------------------------------
# Reorder columns for readability
crime_new = crime.iloc[:, [4, 0, 1, 2, 3]]

print("\nCluster-wise Mean:\n")
print(crime_new.groupby("clust").mean())

print("\nCluster-wise Standard Deviation:\n")
print(crime_new.groupby("clust").std())


# ------------------------------------------------------------
# STEP 11: EXPORT RESULTS
# ------------------------------------------------------------
crime_new.to_csv("crime.csv", encoding="utf-8", index=False)

import os
print("\nWorking Directory:", os.getcwd())


# ------------------------------------------------------------
# FINAL BUSINESS INTERPRETATION
# ------------------------------------------------------------
'''
Cluster 0 – High Crime States
• High murder and assault rates
• Moderate urban population
•  danger regions

Cluster 1 –  low Crime States
• Higher urban population
• low crime levels
• 

Cluster 2 –  low Crime States
• Higher urban population
• low crime levels

Cluster 3 – Urban High-Risk States
• High urban population
• Elevated crime across all indicators
• Priority regions for crime prevention policies

Business Value:
• Enables crime-based state segmentation
• Helps optimize policing & resource allocation
• Supports data-driven law & order decisions
'''
# ------------------------------------------------------------
# STEP 10: CLUSTER PROFILING
# ------------------------------------------------------------
#Clustering Performance Mertics----------------
from sklearn.metrics import silhouette_score,davies_bouldin_score,calinski_harabasz_score
labels=cluster_labels
silhouette=silhouette_score(df_norm,labels)
silhouette
'''
#0.31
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
Davies–Bouldin Index =1.06
                    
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
Calinski–Harabasz Index = 36.18
                        
Range: No fixed max, higher is better.

Meaning: which measures the ratio of between-cluster separation to within-cluster spread—where a higher number indicates tighter, more distinct clusters.
Interpretation:
Higher values indicate better-defined clusters.
Best used comparatively — check which k gives the highest value.


'''
print("EDA + Agglomerative Clustering on Crime Data Completed Successfully ✅")

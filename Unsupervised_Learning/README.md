# Unsupervised Learning - Customer Segmentation

## Project Overview

This project applies K-Means clustering to segment telecom customers based on their usage, billing, service, and behavioral characteristics.

The objective is to identify meaningful customer segments that can support targeted customer retention strategies.

## Dataset

The dataset contains 300,000 customers and 56 features.

Categorical features were encoded using One-Hot Encoding, and the selected features were scaled using StandardScaler before applying K-Means clustering.

## Methodology

1. Data loading and exploration
2. Feature selection
3. Categorical feature encoding
4. Feature scaling
5. Sampling 50,000 customers for selecting K
6. Elbow Method
7. Silhouette Score
8. Selection of K = 3
9. K-Means clustering on the complete dataset
10. Customer cluster distribution
11. Cluster profiling
12. Churn rate analysis by cluster
13. PCA visualization
14. Business recommendations

## Results

Three customer segments were identified using K-Means clustering.

### Cluster 0

Cluster 0 has a churn rate of 20.76%.

It represents a relatively lower-usage customer segment with comparatively higher customer satisfaction.

### Cluster 1

Cluster 1 has the highest churn rate at 41.21%.

This cluster also has the lowest customer satisfaction score and the highest number of complaints.

Therefore, Cluster 1 represents the highest-risk customer segment.

### Cluster 2

Cluster 2 has the lowest churn rate at 17.62%.

It represents a high-usage and highly engaged customer segment with higher monthly charges, call usage, data usage, and mobile application activity.

## Business Recommendations

Cluster 1 should receive the highest priority for customer retention campaigns.

Possible strategies include:

- Faster complaint resolution
- Personalized retention offers
- Service improvement
- Loyalty incentives

Cluster 0 can be targeted with engagement and loyalty programs.

Cluster 2 can be targeted with premium plans, additional services, and loyalty rewards.

## Visualizations

The project includes:

- Elbow Curve
- Silhouette Score
- Customer Cluster Distribution
- PCA Visualization
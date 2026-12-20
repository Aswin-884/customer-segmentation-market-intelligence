# Customer Segmentation and Market Intelligence

## Project Overview
This project implements, evaluates, and compares three unsupervised learning algorithms—**K-Means Clustering**, **Agglomerative Hierarchical Clustering**, and **DBSCAN**—alongside **Principal Component Analysis (PCA)** to extract actionable customer segments from the `Mall_Customers.csv` dataset. By identifying distinct behavioral and demographic profiles, businesses can tailor marketing strategies, optimize inventory, and improve customer retention.

## Dataset Summary
The dataset (`Mall_Customers.csv`) consists of 200 customer records across 5 attributes:
* **`CustomerID`**: Unique identifier for each customer (excluded from modeling to prevent distance distortion).
* **`Gender`**: Categorical attribute (Male/Female), label-encoded for PCA.
* **`Age`**: Numeric attribute ranging from 18 to 69 years (mean $\approx 39.38$).
* **`Annual Income (k$)`**: Numeric attribute ranging from $15k to $120k (mean $\approx 61.06k$).
* **`Spending Score (1-100)`**: Score assigned by the mall based on customer behavior and spending nature (mean $\approx 49.87$).

There are **0 missing values** and **0 duplicate rows** in the dataset.

## Project Workflow
1. **Exploratory Data Analysis (EDA):** Analyzed feature distributions using histograms/KDE plots and examined pairwise linear correlations via a heatmap.
2. **Data Preprocessing:** Label-encoded `Gender` and applied `StandardScaler` to normalize features ($\mu = 0, \sigma = 1$), which is essential for distance-based clustering algorithms.
3. **K-Means Clustering & Elbow Method:** Evaluated $K \in [1, 10]$ using Within-Cluster Sum of Squares (WCSS / Inertia) to determine the optimal cluster count ($K=5$).
4. **Agglomerative Hierarchical Clustering:** Compared `single`, `complete`, `average`, and `ward` linkage methods via Silhouette Score and visualized cluster merging using a Ward linkage dendrogram.
5. **DBSCAN Clustering:** Performed a grid search over $\epsilon \in [0.25, 0.45]$ and $\text{min\_samples} \in \{4, 5\}$ to identify dense clusters, border points, and noise/outliers.
6. **PCA Dimensionality Reduction & Evaluation:** Projected the 4-feature standardized dataset into 2 principal components (retaining **59.3%** of total variance) and compared all three algorithms using Silhouette Score, Davies-Bouldin Index, and Inertia.

## Model Evaluation Comparison

| Algorithm | Silhouette Score | Davies-Bouldin Index | Inertia (WCSS) |
| :--- | :---: | :---: | :---: |
| **K-Means ($K=5$)** | **0.5733** | 0.5306 | 52.37 |
| **Hierarchical (Ward, $K=5$)** | 0.5716 | **0.5285** | N/A |
| **DBSCAN ($\epsilon=0.35$, ms=$5$, 4 clusters)** | 0.4721 | 0.6624 | N/A |

## Actionable Customer Segments (K-Means, $K=5$)
* **Cluster 0 (Careless / Impulsive):** Low Income ($\approx \$27.3\text{k}$), High Spending ($\approx 77.0$). *Strategy: Target with flash sales, trendy products, and buy-now-pay-later promotions.*
* **Cluster 1 (Standard / Average):** Moderate Income ($\approx \$55.8\text{k}$), Moderate Spending ($\approx 49.7$). *Strategy: Retain through steady loyalty programs and seasonal bundle offers.*
* **Cluster 2 (Careful / Frugal):** High Income ($\approx \$90.5\text{k}$), Low Spending ($\approx 16.5$). *Strategy: Emphasize value, durability, and quality warranties to convert cautious spenders.*
* **Cluster 3 (Target / VIP):** High Income ($\approx \$86.5\text{k}$), High Spending ($\approx 78.7$). *Strategy: Prioritize with exclusive memberships, early product launches, and personalized concierge services.*
* **Cluster 4 (Sensible / Budget):** Low Income ($\approx \$27.5\text{k}$), Low Spending ($\approx 25.0$). *Strategy: Offer essential goods, clearance discounts, and cost-effective alternatives.*

## Setup & Execution
1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the Notebook:**
   Ensure `Mall_Customers.csv` is in the same directory as the notebook, then launch Jupyter:
   ```bash
   jupyter notebook
   ```
   Open the notebook and run all cells sequentially.
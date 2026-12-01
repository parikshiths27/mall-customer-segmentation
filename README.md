# Mall Customer Segmentation using Clustering

## Overview

This project explores customer segmentation on the **Mall Customers** dataset using unsupervised machine learning. It applies **K-Means clustering** and **Agglomerative (Hierarchical) Clustering** to group customers based on:

- Age
- Annual Income (k$)
- Spending Score (1–100)

The notebook includes exploratory data analysis, feature scaling, cluster selection, clustering, dimensionality reduction, visualisation, and a comparison of clustering methods.

## Dataset

The notebook expects a CSV file named `Mall_Customers.csv` in the same working directory.

The dataset used in the notebook contains 200 customer records and five columns:

- `CustomerID`
- `Gender`
- `Age`
- `Annual Income (k$)`
- `Spending Score (1-100)`

**Important:** The CSV is not embedded in the notebook. Add `Mall_Customers.csv` to this repository (if you are permitted to redistribute the dataset), or update the notebook's data-loading path to match where you store it.

## Methods and Workflow

1. **Exploratory Data Analysis**
   - Dataset shape, sample records, descriptive statistics
   - Missing-value and duplicate checks
   - Histograms, box plots, gender distribution, pair plot, and correlation heatmap

2. **Preprocessing**
   - Select Age, Annual Income, and Spending Score
   - Split the data into training and test sets (80:20)
   - Standardise features using `StandardScaler`

3. **K-Means Clustering**
   - Evaluate cluster counts using the Elbow method (WCSS)
   - Evaluate cluster counts using the Silhouette Score
   - Fit K-Means and visualise customer groups

4. **Hierarchical Clustering**
   - Generate a Ward-linkage dendrogram
   - Apply Agglomerative Clustering
   - Calculate the Silhouette Score

5. **Visualisation and Comparison**
   - Use PCA to project the three scaled features into two dimensions
   - Visualise cluster assignments
   - Compare K-Means and Hierarchical Clustering using Silhouette Scores

## Results recorded in the notebook

- The Silhouette Score scan for K-Means (K = 2 to 10) reports its highest score at **K = 6 (0.4242)**.
- The Hierarchical Clustering run with six clusters reports a Silhouette Score of **0.4253**.
- The PCA projection reports **77.09%** total explained variance across its first two components.

These are the values recorded in the notebook's saved outputs; results may vary if the data, random state, or library versions change.

## Repository Structure

```text
mall-customer-segmentation/
├── ML_Case_Study.ipynb
├── Mall_Customers.csv
└── README.md
```

If you do not include the dataset, omit it from the structure above and add instructions for obtaining it.

## Requirements

The notebook uses:

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- SciPy

Install the dependencies with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

## How to Run

### Google Colab

1. Open `ML_Case_Study.ipynb` in Google Colab.
2. Upload `Mall_Customers.csv` to the Colab session, or mount Google Drive and update the CSV path.
3. Run the notebook cells in order.

### Run locally

1. Clone this repository.
2. Install the requirements.
3. Place `Mall_Customers.csv` next to the notebook.
4. Open the notebook in Jupyter Notebook or JupyterLab and run the cells in order.

## Notes

The notebook currently contains experiments with both five and six K-Means clusters. The model-comparison section uses the later six-cluster labels. Review the cluster-selection and model-fitting cells if you want one consistent final configuration throughout the notebook.

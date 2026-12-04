# Mobile Product Segmentation and Recommendation System

A beginner-friendly implementation of the uploaded project brief using Python, Pandas, Scikit-learn, Plotly and Streamlit.

## 1. Project workflow
1. Upload the Global Mobile Reviews CSV dataset.
2. Read the CSV into a Pandas DataFrame.
3. Remove duplicate rows and identify missing values.
4. Convert numeric-looking columns to numeric values.
5. Select numeric product features and apply median imputation and StandardScaler.
6. Apply K-Means clustering (four clusters when the dataset has at least four rows).
7. Explore brands, numeric distributions and price/rating patterns when those columns exist.
8. Recommend similar mobiles using cosine similarity.
9. Display tables, charts and insights in Streamlit.

## 2. Requirements
- Python 3.10 or later
- Visual Studio Code
- Global Mobile Reviews CSV dataset from the dataset link in the project brief

## 3. Run in VS Code (Windows)
1. Extract this ZIP file.
2. Open VS Code → File → Open Folder → select `mobile_product_segmentation_project`.
3. Open Terminal → New Terminal.
4. Create a virtual environment:

   ```powershell
   python -m venv venv
   ```

5. Activate it:

   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run this once in that terminal:
   `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
   Then activate again. Alternatively use Command Prompt:
   `venv\Scripts\activate.bat`

6. Install libraries:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

7. Run the application:

   ```powershell
   streamlit run app.py
   ```

8. Streamlit opens in your browser. Use the left-side file uploader to upload the CSV.

## 4. Dataset
Download the **Global Mobile Reviews Dataset** using the dataset link shown on page 5 of the project brief. Keep the downloaded CSV somewhere easy to find. Upload it in the Streamlit app.

The app detects common column names such as Product Name, Model, Brand, Price and Rating. It also lists available numeric columns in the sidebar. Select suitable numeric columns such as price, rating, RAM, storage, battery capacity and camera specifications if present.

If your dataset uses unusual column names or stores all specifications as text, inspect the column names and data types first. The app can only cluster numeric features; do not assume a text column is a numeric feature.

## 5. Important files
- `app.py` — data cleaning, EDA, K-Means, cosine similarity and Streamlit interface
- `requirements.txt` — Python libraries
- `data/` — place to keep your dataset (optional; the app currently uses the uploader)

## 6. How to explain the project
This project analyzes mobile product data to discover groups of similar phones and recommend products with similar specifications. Pandas handles data loading and cleaning. StandardScaler puts numeric features on comparable scales. K-Means assigns products to clusters. Cosine similarity ranks products that are closest to the selected product in the scaled feature space. Streamlit provides an interactive interface.

## 7. Notes about interpretation
- The brief says to use four clusters as an example. This implementation uses up to four clusters, depending on the number of rows.
- The app assigns Budget/Mid-range/Premium/High-end labels according to cluster median price when a numeric price column is detected. These are indicative interpretations.
- The recommendations are content-based (product-feature similarity). Collaborative filtering would require user-product interaction data such as user IDs and product ratings; this starter implementation does not claim to implement that.
- The exact dataset column names were not specified in the brief, so the app detects common names and lets you choose numeric features. If you share the CSV, the feature mapping can be tailored precisely.

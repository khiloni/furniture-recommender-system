# 🛋️ FurniFind — AI-Powered Furniture Recommendation System

An intelligent furniture recommendation engine built with **Flask** and **scikit-learn**. This system uses a **Hybrid Recommendation Approach** combining **Content-Based Filtering (TF-IDF)**, **Collaborative Filtering (K-Nearest Neighbors)**, and **Popularity-Based Ranking** to deliver personalised furniture suggestions — all with prices displayed in **₹ (Indian Rupees)**.

> **Academic Project** — Recommendation Systems (RS), Semester 6

---

## 📸 Output Screenshots

### 🏠 Homepage — Hero Section & Search
The landing page features a premium dark-themed hero banner with an AI-powered search card that supports category filters, rating filters, and price range (₹) filters.

![Homepage](static/screenshots/homepage.png)

### 🛒 Product Cards Grid
Product cards show furniture images, brand, category, star ratings, review counts, and prices in ₹. Cards animate on hover and clicking opens a detailed modal view.

![Product Cards](static/screenshots/product_cards.png)

### 🔍 Product Detail Modal
Clicking any product opens a full-detail modal with image, title, category badge, star rating, description, price in ₹, Amazon link, and **Frequently Bought Together (FBT)** recommendations.

![Product Modal](static/screenshots/product_modal.png)

### ❤️ Favourites Panel
Users can save products to a persistent favourites collection (stored in localStorage). The favourites panel slides down from the navbar showing all saved pieces with their ₹ prices.

![Favourites Panel](static/screenshots/favourites_panel.png)

---

## 🚀 Features

| Feature | Description |
|---|---|
| **Hybrid Recommendation Engine** | Combines TF-IDF (50%), KNN (30%), and Popularity (20%) scores for smart recommendations |
| **Smart Autocomplete** | Suggests categories first, then product titles as you type (min 2 characters) |
| **Dynamic Filters** | Filter by Category, Minimum Rating (3+, 4+, 4.5+), and Price Range (₹) |
| **Frequently Bought Together (FBT)** | Cross-selling recommendations based on same category + same price tier |
| **Favourites System** | Persistent local storage-based collection to save favourite furniture pieces |
| **Pagination** | Server-side pagination with 10 products per page and smart page navigation |
| **Product Detail Modal** | Full product details with image, ratings, description, Amazon link, and FBT |
| **Responsive UI** | Premium dark-brown + cream design with smooth animations and skeleton loaders |
| **Prices in ₹ (Rupees)** | All prices displayed in Indian Rupees (₹) |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | Python 3.x, Flask |
| **Machine Learning** | scikit-learn (TF-IDF Vectorizer, NearestNeighbors), NumPy, Pandas |
| **Frontend** | Vanilla JavaScript (ES6+), CSS3, HTML5, Jinja2 Templates |
| **Data Source** | Amazon Furniture Dataset (305 unique products) |
| **Fonts** | Google Fonts — Playfair Display (headings), Outfit (body) |

---

## 🔬 How It Works — In Detail

### 1. 📥 Data Loading & Cleaning (`app.py` — Step 1)

The system loads a CSV dataset (`dataset/final_amazon_furniture.csv`) containing 305 unique furniture products scraped from Amazon. The cleaning pipeline performs:

- **Deduplication** — Removes duplicate entries based on ASIN (Amazon Standard Identification Number)
- **Price Parsing** — Extracts numeric price from string values like `"$24.99"`, fills missing prices with the median
- **Category Extraction** — Parses nested category lists (e.g., `['Home & Kitchen', 'Furniture', 'Chairs']`) and picks the most specific sub-category, ignoring generic top-level ones
- **Rating & Review Extraction** — Uses regex to extract star ratings (`4.5 out of 5 stars`) and review counts from the `specifications` column
- **Feature Combination** — Combines `title`, `category`, `description`, `about_item`, `brand`, and `style` into a single `combined_features` text column for ML processing

### 2. 🧠 TF-IDF Vectorisation (Content-Based Filtering — Step 2)

```
TF-IDF Weight = TF(t,d) × IDF(t)
```

- **TF (Term Frequency)** — How often a word appears in a product's combined text
- **IDF (Inverse Document Frequency)** — Downweights common words across all products
- Uses `TfidfVectorizer` with `max_features=5000` and English stop-words removal
- Produces a sparse matrix of shape `(305 × 5000)` — each product becomes a 5000-dimensional vector
- A full **cosine similarity matrix** `(305 × 305)` is precomputed for instant lookups

### 3. 🏘️ K-Nearest Neighbors (Collaborative Filtering — Step 3)

```python
knn = NearestNeighbors(n_neighbors=20, metric="cosine", algorithm="brute")
knn.fit(tfidf_mat)
```

- Uses the same TF-IDF matrix as input features
- Finds the 20 nearest products to any query using **cosine distance**
- When a user searches, the query is vectorised and the KNN model returns the 50 closest products with ranked scores

### 4. 📊 Popularity Score (Step 4)

```
Popularity = Rating × log(1 + Review Count)
```

- Products with high ratings AND many reviews get higher popularity scores
- Scores are normalised to `[0, 1]` range using min-max scaling
- Acts as a fallback when content/KNN signals are weak

### 5. 🔀 Hybrid Scoring (Step 5 — The Core Algorithm)

When a user submits a search query, the system computes a **weighted hybrid score** for every product:

```
Final Score = 0.5 × TF-IDF Score + 0.3 × KNN Score + 0.2 × Popularity Score
```

| Component | Weight | What It Measures |
|---|---|---|
| TF-IDF Score | 50% | Text similarity between query and product features |
| KNN Score | 30% | Neighbourhood proximity in feature space |
| Popularity | 20% | General product quality (ratings × reviews) |

**Filtering Pipeline:**
1. Apply price range filter (₹ min – ₹ max)
2. Apply minimum rating filter
3. Apply category filter (substring match, case-insensitive)
4. Multiply scores by filter mask (filtered-out products get score = 0)
5. Sort by final score descending
6. If no results match, fallback to popularity-sorted products within filters

### 6. 🧺 Frequently Bought Together (FBT — Association Rule Concept)

For each product, the system generates FBT suggestions using:
- **Same category** — Products from the same furniture sub-category
- **Same price tier** — Products in the same budget bracket:
  - 🟢 Budget: < ₹4,000
  - 🟡 Mid-range: ₹4,000 – ₹15,000
  - 🔴 Premium: > ₹15,000
- Returns up to 4 complementary product suggestions

### 7. 🌐 Flask Web Application (Step 6)

The Flask app serves the frontend and exposes several API routes:

| Route | Method | Description |
|---|---|---|
| `/` | GET | Homepage — renders initial popular products |
| `/recommend` | POST | Hybrid search with query, filters, and pagination |
| `/product/<pid>` | GET | Full product detail + FBT for the modal |
| `/api/products` | POST | Bulk product fetch by IDs (for favourites panel) |
| `/autocomplete` | GET | Returns category + title suggestions for search input |

---

## 🖥️ Frontend Architecture

### JavaScript (`static/js/main.js`)
- **IIFE Pattern** — Entire app wrapped in an immediately-invoked function expression
- **AJAX Search** — Asynchronous `fetch()` calls to `/recommend` endpoint
- **Autocomplete** — Debounced (200ms) suggestions with category vs. title distinction
- **Product Cards** — Dynamically rendered with hover animations and eye icon
- **Modal System** — Click-to-open with product image, details, stars, FBT, and favourite toggle
- **Favourites** — Uses `localStorage` (`ff_favs` key) for persistent save/remove
- **Skeleton Loaders** — Shows 8 shimmer cards while data loads
- **Pagination** — Smart page buttons with ellipsis for large result sets
- **Toast Notifications** — Brief pop-up messages for add/remove actions

### CSS (`static/css/style.css`)
- **Design System** — CSS custom properties (tokens) for colours, shadows, borders, and transitions
- **Dark Brown + Cream Palette** — `#493627` (dark), `#d4af37` (gold), `#f5efe6` (cream)
- **Typography** — Playfair Display (serif headings) + Outfit (sans body text)
- **Responsive Grid** — `auto-fill, minmax(260px, 1fr)` product grid
- **Animations** — Card hover lift, skeleton shimmer, modal slide-in, favourites panel slide-down
- **Glassmorphism** — Modal backdrop with `blur(4px)` overlay

---

## 📂 Project Structure

```
furniture/
├── app.py                          # Main Flask app + ML pipeline (all-in-one)
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── dataset/
│   └── final_amazon_furniture.csv  # Amazon furniture dataset (305 products)
├── templates/
│   └── index.html                  # Jinja2 HTML template (single-page app)
├── static/
│   ├── css/
│   │   └── style.css               # Complete design system (1089 lines)
│   ├── js/
│   │   └── main.js                 # Frontend logic (489 lines)
│   └── screenshots/                # Output screenshots for README
│       ├── homepage.png
│       ├── product_cards.png
│       ├── product_modal.png
│       └── favourites_panel.png
└── .gitignore
```

---

## 📦 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Steps

1. **Clone the repository**:
   ```bash
   git clone https://github.com/khiloni/furniture-recommender-system.git
   cd furniture-recommender-system
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv

   # On Windows:
   venv\Scripts\activate

   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**:
   ```bash
   python app.py
   ```

5. **Open in browser**:
   ```
   http://127.0.0.1:5000
   ```

---

## 📄 Requirements

```
Flask
numpy
pandas
scikit-learn
```

---

## 🔄 Application Workflow

```
User opens browser → GET / → Flask renders index.html with popular products
       │
       ├── User types in search box
       │     └── GET /autocomplete?q=... → Returns category + title suggestions
       │
       ├── User clicks "Find Furniture"
       │     └── POST /recommend → Hybrid scoring → Filtered + paginated results
       │
       ├── User clicks a product card
       │     └── GET /product/<id> → Full details + FBT → Modal opens
       │
       ├── User clicks ❤️ in modal
       │     └── Product ID saved to localStorage → Favourites count updates
       │
       └── User opens Favourites panel
             └── POST /api/products → Fetches saved product details → Panel renders
```

---

## 📊 Dataset Details

| Field | Description |
|---|---|
| `asin` | Amazon Standard Identification Number |
| `title` | Product name |
| `brand` | Manufacturer/brand name |
| `price` | Original price string |
| `categories` | Nested category hierarchy |
| `primary_image` | Product image URL |
| `description` | Product description text |
| `about_item` | Bullet-point feature list |
| `specifications` | Includes ratings, dimensions, materials |
| `style` | Product style (Modern, Rustic, etc.) |

**Total Products**: 305 unique items after deduplication

---

## 💡 Key Algorithms Summary

| Algorithm | Library | Purpose |
|---|---|---|
| **TF-IDF** | `sklearn.feature_extraction.text.TfidfVectorizer` | Convert text to numerical vectors for similarity comparison |
| **Cosine Similarity** | `sklearn.metrics.pairwise.cosine_similarity` | Measure text similarity between query and products |
| **K-Nearest Neighbors** | `sklearn.neighbors.NearestNeighbors` | Find similar products in feature space |
| **Min-Max Normalisation** | NumPy | Normalise popularity scores to [0, 1] |
| **Association Rules (FBT)** | Custom logic | Cross-sell products from same category + price tier |

---

## 👩‍💻 Author

**Khiloni** — GLS University, Semester 6  
Recommendation Systems Academic Project

---

## 📝 License

This project is for **academic/educational purposes only**. The dataset is sourced from publicly available Amazon product listings.

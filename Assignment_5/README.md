# CS 4372: Assignment #5
## Assignment #5 - Recommender Systems
Teammates: **Dylan Ramdhan** & **Taylor Mitchell**

**Datasets:**
- [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) (built into `surprise`)
- [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) (GitHub mirror)
- [Goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) (Goodreads book ratings)

| Notebook | Tasks |
|---|---|
| `CS_4372_Assignment_5.ipynb` | Building, Tuning, and Comparing Recommender Systems (Baselines, KNN, and Latent Factor Models) on Movie and Book Ratings |


### Summary:
In this assignment, we are using the _surprise_ and _scikit-learn_ libraries to build, tune, and compare recommender systems on three rating datasets: _MovieLens 100K_, _MovieLens 1M_, and _Goodbooks-10k_. We compare simple baselines, neighborhood-based collaborative filtering (KNN), and latent factor models (SVD, SVD++, NMF), evaluate them with RMSE and MAE, and use the learned factors to make recommendations and find similar items.


### Where the Data Is Loaded From
All datasets are loaded directly from public URLs, so no local paths are used:
```
MovieLens 100K: https://files.grouplens.org/datasets/movielens/ml-100k.zip   (downloaded by surprise's Dataset.load_builtin("ml-100k"))
MovieLens 1M:   https://raw.githubusercontent.com/khanhnamle1994/movielens/master/
Goodbooks-10k:  https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/
```
No login or API key is needed.

### How to Run the Code:
The notebook runs top to bottom in Google Colab.
1. Open `CS_4372_Assignment_5.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Run the first code cell to install `scikit-surprise`.
3. Run all remaining cells in order (**Runtime → Run all**). A full run takes about 10–15 minutes.

#### Requirements
- Google Colab (or Python 3.10 or newer)
- Packages (installed by the first code cell of the notebook):
  ```
  pip install scikit-surprise
  ```
- All other libraries (NumPy, Pandas, Matplotlib, SciPy, scikit-learn) come pre-installed in Google Colab. To run locally, also install them with `pip install numpy pandas matplotlib scipy scikit-learn`.



### Assumptions:
- Each dataset is split 80/20 into training and testing sets with `random_state=42`, and all models use `random_state=0`, so results can be reproduced.
- Hyperparameters are tuned with `GridSearchCV` (3-fold cross-validation) on the MovieLens 100K **training data only**. The cross-validation folds are chosen at random, so the best parameters can differ slightly between runs.
- The hyperparameters tuned on MovieLens 100K are reused, without re-tuning, on MovieLens 1M and Goodbooks-10k.
- Goodbooks-10k uses a random sample of 8,000 users (seed 42) to keep the run time short. Item-based KNN is skipped on Goodbooks, since it would need a 10,000 × 10,000 similarity matrix.
- The scikit-learn `TruncatedSVD` comparison (Part 3.3) treats missing ratings as 0 after centering each movie's ratings.
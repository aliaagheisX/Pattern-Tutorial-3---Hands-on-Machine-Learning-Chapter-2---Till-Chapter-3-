## Data Preparation
1. sklearn.datasets
    1. load datasets
    2. make_blobs
    3. load openml datasets
2. Imputation (filling missing values)
    1. SimpleImputer
    2. KNNImputer
    3. IterativeImputer
    4. MultivariantImputer
3. Preprocessing
    1. Standardizations/Normalization
        1. MinMaxScalar
        2. StandardScalar
    2. EncodingCategorical Features
        1. OneHotEncoder
        2. OrdinalEncoder
        3. `TargetEncoder`
            it build table of `category -> target mean`
            ```table
            category  | prob_y=Class_A | prob_y=Class_B | prob_y=Class_C
            Paris     | 0.2            | 0.5            | 0.3
            London    | 0.1            | 0.6            | 0.3
            Tokyo     | 0.4            | 0.2            | 0.4
            ```
            it replace Paris with [0.2, 0.5, 0.3]
            - **notice** to not overfit, we use smoothing
            $$ P(y=c|x) = \frac{N_c \cdot P(y=c) + N(x,c) \cdot P(y=c|x)}{N_c + N(x,c)} $$
            where
            - $N_c$ is the number of samples with class c
            - $N(x,c)$ is the number of samples with category x and class c
            - $P(y=c)$ is the prior probability of class c
            - $P(y=c|x)$ is the conditional probability of class c given category x

**[Optional TODO]: Compare these three encoding methods using the Mushroom dataset from Kaggle and your favorite machine learning model.**

## Model Selection & Metrics
### 1. Metrics
1. Accuracy, Recall, Precision, F1-score, auc, confusion matrix, etc...
2. @TODO: add precision-recall-curve, roc-curve, etc...
3. L1, L2 metrics
4. R2 metric ?
    $$
    R^2 = 1 - \frac{{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2} = \text{My Regression}}{{\sum_{i=1}^{n} (y_i - \bar{y})^2 = \text{Naiive Regression}}}
    $$

    It measures the improvement of your model over the most naive regressor which just predicts the average of the target. That is, if your $R^2$ is 0.7 then you have reduced the errors done by the naive regressor by $70\%$ compared to an ideal regressor with zero error.

### 2. Cross Validation
1. simple k-fold
2. repeated k-fold
3. stratified k-fold

### 3. Hyperparameter Search

> very true, most process -> 1. search docs -> 2. see hyperparameter tips -> 3. apply it -> 4. draw it to understand


1. Manual Search: QDA - Validation Curves Case Study
    * validation curve on reg_params
    * validation curve on training sample
2. Grid Search & Random: SVM 
3. @TODO Optuna

## Features Engineering
### 1. Feature Extraction
- conclusion of essam notebook: very week in scikit
- my comment: kinda make sense - mostly it depend on problem and even general problems like (Text, Image) tasks have their special libraries to extract general features

### 2. Feature Selection
1. Sequential Feature Selection
2. Variance Threshold
3. Select using Model (eg. use Simple LogisticRegression and use its weights as feature importance)
4. @TODO: add embedding methods -- very important

### 3. Features Visualization
using UMAP or TSNE to visualize features

### My Comment on Order

usually process of Feature Engineering come like this [reference geeksforgeeks](https://www.geeksforgeeks.org/machine-learning/what-is-feature-engineering/)

1. Feature Creation (Domain/Task Knowledge - Data Observation - Created from combinations of other features)
2. Feature Transformation 
    1. Normalization
    2. Encoding Cat.
    3. Mathematical transformations: Like logarithmic transformations for skewed data.
3. Feature Extraction
    1. Dimensionality Reduction
    2. Aggregation & Combination -- @TODO search more about this
4. Feature Selection

## Coding & Development

### 1. Write Scikit more as pro
1. pipeline
2. custom pipelines

### 2. FastAPI for deployment

## Extras

### 1. Multi Outputs

### 2. Probability Calibration (i.e Platt-Scaling)
## Reference

* hands on machine learning (Chapter 2 and 3, 4)
* [Essam tutorials](https://github.com/EssamWisam/Applied-Machine-Learning-CU)

## Folder Structure
1. docs folder - fast or past summarys - used for me
2. knowledge folder - (collect resources) 
both are used to inject inside prompts, agents fast

3. nbs - where notebooks are
4. src - if I want to just dump python code from my notebooks

@TODO - add .cursorrules or ruled folder for agents

## 0. Overview on Scikit API

- **Consistency of objects**
    all have same simple interface
    - `fit()`: try to estimate something by learning from datasets -- inputs: X, (X, y)
    - `tranform(_dataset)`: transform dataset -- inputs: X
    - `fit_transform()`: fit & transform -- inputs: X, (X, y)
    - `predict()`: **take** dataset of new instances & **return**  dataset of new prediction
    - `score()`: measure quality of prediction **given** test set
    
    - ***Estimators***
    - ***Transformers***
    - ***Predictors***
        
- **Inspection**
    - all hyperparameters can be accessed as direct attributes eg: `imputer.strategy`
    - all learned parameters can be accessed directly with suffix at end_ eg: `imputer.statistics_`

- **Nonproliferation of classes ⇒** all datasets are either (NumPy | SciPy sparse) matrix
- **Sensible defaults ⇒** provides reasonable default values for most hyperparameters

## 1. Preprocessing Step/Pipeline
[notebook](nbs/00_chapter_2_ml_prepocessing_pipeline.ipynb)
### Summary
1. Test Sampling
    - Random Sampling `train_test_split`
    - Startified Sampling `StratifiedShuffleSplit`
1. Looking for Correlations
1. Filling Missing Values (Imputers)
    1. drop rows of missing values
    2. drop column
    3. fill missing values
        - `SimpleImputer`
        - `KnnImputer`
        - `IterativeImputer`
1. Handling Text and Categorical Attributes
    1. ordinal encoder -- deduce wrong relations between categories 
    2. one hot encoder -- deduce wrong relations -> assume no relation between categories
    3. embedding encoder -- learn to represent classes as vector of numbers [] 
1. Attribute Combinations (Build Sklearn Custom Transformer)
1. Feature Scaling
    1. Normalization
    2. Standardization
1. Pipeline (Sklearn Pipeline)
    - from sklearn.pipeline import `Pipeline`
    - from sklearn.compose import `ColumnTransformer`

## 2. Models
[notebook](nbs/01_chapter_2_ml_models.ipynb)
- Cross Validdation
- Hyperparameter Tuning
    - Grid Search
    - Randomized Search

## 3. Classification

### 3.1. [Binary Classifier Notebook](nbs/03_binary_clfs.ipynb)
- ``MINST`` Dataset
- More on Cross Validation
- More metrics (Precision, Recall, ROC Curve)
- How to Tune thresholds to increase one metric (eg., Precision)
- How to compare models using `ROC AUC`
- Some notes on how to handle inbalanced dataset

### 3.2. [Multi Classifier Notebook](nbs/04_multiclass_clfs.ipynb)
> CAN BE SKIPPED
- Know more about `OvO`(one versus one) or `OvR`(one versus rest) 
- How to analyze Error that made by model
- Some notes on `SVM` (support vector machine)
    - it scale poorly with size of dataset (that's why `OvO` work well with it)

### 3.3. [Other Classifier Notebook](nbs/05_other_classifiers.ipynb)
> CAN BE SKIPPED
0. Average Metric 
    ```py
    f1_score(y_train_multilabel, y_train_knn_pred, average="macro")
    f1_score(y_train_multilabel, y_train_knn_pred, average="weighted")
    ```
    - `macro` will return average/mean of F1_score of each label
    - `weighted` will return weighted mean of F1_score of each label
    - if there's class repeated more will give more importance
    - eg., if there's many faces of "Alice" 

1. Multilabe Classifier
    - such classification that output multiple binary classifications
    - eg., face recogniation of 3 faces, input will be image and output will be (Alice, Bob, Not Jon) [1, 0, 1]
2. Multioutput Classifier
    - its more genreal case of multilabel classification where each label can have multiple class
    - eg., noise removal system where foreach label output intensity multilabel as there's label for each pixel multioutput as there's different output for each label  (here there's thin line between regression & classification) as predict intensity will be more akin to regression

# 4. Training of Models
- Linear Regression and Logisitic Regression
- Gradient descent
- Regularization
- Cross Entropy Loss / MSE Loss

**Notebooks**:
- [linear regression & gradient descent](nbs/06_linear_regression_gradient_decscent.ipynb)
- [polynomial regression (can be skipped)](nbs/07_polynomial_regression.ipynb)
- [regularization](nbs/08_regularization.ipynb)
- [logistic regression](nbs/09_logistic_regression.ipynb)

**PDF Notes**:
- [1 - Regularization](./knowledge/aliaa-handsonml-notes/04%20Training%20Models/docs/1%20-%20Regularization.pdf)
- [2 - Logistic Regression](./knowledge/aliaa-handsonml-notes/04%20Training%20Models/docs/2%20-%20Logistic%20Regression.pdf)
- [3 - Cross Entropy (What's Entropy?)](./knowledge/aliaa-handsonml-notes/04%20Training%20Models/docs/3%20-%20Cross%20Entropy%20Extra.pdf)

# 5. Pytorch
> let's train deep neural network
- CUDA & GPU
- Pytorch tensors
- Steps to train NN using pytorch
- LR schedulers
- Optimizers (Adam is recommended)
- Don't forget `zero_grad()`

**Pesudo Code of trining:**
```py   
for epoch in 15:
    for minibatch in train_data:
        ypred = model.forward(x)
        loss = loss_fn(y, ypred)
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        # --- 
        lr_scheduler.step()
        # -- val loop
```

- [example](./nbs/11_nn_training_tutorial.py) 
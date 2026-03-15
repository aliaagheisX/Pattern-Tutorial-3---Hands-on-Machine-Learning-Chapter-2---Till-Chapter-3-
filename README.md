## Reference

* hands on machine learning (Chapter 2 and 3)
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
[notebook](nbs/00_chapter_2_ml_prepocessing_pipeline.ipynb.ipynb)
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
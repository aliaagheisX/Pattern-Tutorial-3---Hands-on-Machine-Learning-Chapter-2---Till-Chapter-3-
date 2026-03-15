**Reference**
Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow `SECOND EDITION`

# Ch 1. The Machine Learning Landscape & Ch.2 Theoritcal Notes
[compelete notes](../assets/aliaa-handsonml-notes/01%20The%20Machine%20Learning%20Landscape/README.md) first part

! recommended to read chapter or ask GeminiPro to clarify unclarified parts

# Ch.2 End to End Machine learning Project
[compelete notes](../assets/aliaa-handsonml-notes/01%20The%20Machine%20Learning%20Landscape/README.md) second part

!! Very important to read

!! recommended to read chapter or ask GeminiPro to clarify unclarified parts


## 1. Look at Big Picture

1. what’s objective of model ? to decide ⇒   
    - which algorithm used
    - which performance measure you will use to evaluate your model
    - how much effort you will **spend tweaking** it
2. what the current solution looks like (if any) ?
    - will give you reference of performance
3. Frame the problem (supervised / unsupervised, online/batch, etc)
4. Select performance measure
    - **RMSE** (root mean square error) (Euclidean norm) (l_2 norm)
    - **MAE** (average absolute deviation) (Manhattan norm) (l_1 norm)
        - good “when there’s many outlier”
    - More generally: l_k of vector v = (|v_0|^k + |v_1|^k + |v_2|^k +…)^(1/k).l_0
        - the higher **k** ⇒ the more focus on large values and ignore small values
        - that’s why l_2 more sensitive to noise
5. Check the Assumptions

## 2. Get Data

### 1. Look at data (don’t look to much 🫣snoop bias)
> Check Notebook first part of this notebook 
[Chapter 2 Part 1 Notebook](//assets/aliaa-handsonml-notes/02%20End-to-End%20Machine%20Learning%20Project/Ch2_Housing_Problem.ipynb)

### 2. Create Test set
1. pure randomize
    
    ⇒ good with large data sets
    
    - implementation
        - you may randomize  ⇒ but ⇒ every run will select different dataset
        - you may randomize one and save it ⇒ but ⇒ what about when editing data
        - you can hash  and select ratio on <test_ration ⇒ ✅
            - just use scikit_learn
            
            ```python
            sklearn.model_selection import train_test_split 
            ```
            
- ⇒ risk of introducing a significant **sampling bias** in not very large dataset
    - dataset must be representative of population
    - if  population 51% female & 49% male ⇒ the dataset should be same
    
2. this called **stratified sampling**
    
    - population divide into ⇒ homogeneous groups called **strata**
    - and right amount sampled from each **strata**
- there’s other options for sampling dataset (eg: cluster sampling)

## Rest Check notebook
> Check Notebook second part of this notebook 
[Chapter 2 Part 1 Notebook](//assets/aliaa-handsonml-notes/02%20End-to-End%20Machine%20Learning%20Project/Ch2_Housing_Problem.ipynb)
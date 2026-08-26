## 1. Project Overview
This project focuses on predicting credit risk using machine learning classification models.
The main objective is to predict whether a customer is likely to be classified as a good or bad credit customer based on their financial and personal characteristics.
## 2. Dataset
The dataset contains information about customers and their credit-related characteristics.

It includes features related to:

- Checking status
- Duration
- Credit history
- Purpose
- Credit amount
- Savings status
- Employment
- Installment commitment
- Personal status
- Other parties
- Residence since
- Property magnitude
- Age
- Other payment plans
- Housing
- Existing credits
- Job
- Number of dependents
- Own telephone
- Foreign worker

The target variable is class:

- 0 — Good credit
- 1 — Bad credit

## 3. Preprocessing steps

The preprocessing process was divided into two stages.

###  Common Preprocessing

- Loaded the dataset using Pandas
- Performed descriptive statistical analysis
- Created a new feature representing the monthly credit amount
- Converted the target variable into binary format
- The preprocessed dataset was saved as a separate CSV file and used as the input dataset for the Artificial Neural Network model.

### Model Specific Preprocessing

After the common preprocessing stage, additional preprocessing steps were
performed depending on the requirements of each machine learning model.


#### Logistic Regression

**WOE Transformation**

- Numerical variables were transformed into categorical bins using
  quartile-based intervals before WOE calculation. This allowed WOE to be
  calculated for different ranges of numerical values rather than individual
  continuous values.
- Categorical variables were grouped by their categories.
- Good and bad customer distributions were calculated for each group.
- WOE values were calculated based on the good and bad distributions.
- The resulting WOE features were used for further feature selection.

**Distribution and Correlation Analysis**

- The distribution of numerical variables was examined using the
  Kolmogorov-Smirnov test to assess normality.
- Spearman correlation was used to analyze the relationship between features
  and the target variable, as it does not require the variables to follow a
  normal distribution.
- Target correlation was used to identify relevant predictors, while
  intercorrelation between WOE features was examined to identify highly
  correlated variables.
- The variables identified through target correlation analysis were selected
  as the final input features for the Logistic Regression model.



#### K-Nearest Neighbors

**Outlier Treatment**

- Numerical variables were examined using boxplots to identify potential outliers.
- The Interquartile Range (IQR) method was used to identify outlier boundaries.
- Outliers in numerical variables were capped at the lower and upper IQR boundaries.

**Feature Selection**

- Spearman correlation was used to analyze the relationship between numerical features and the target variable.
- Intercorrelation between numerical features was examined to identify highly correlated variables.
- Variance Inflation Factor (VIF) was calculated for selected numerical features to assess multicollinearity.
- Relevant features were selected based on the correlation and multicollinearity analysis.

**Categorical Encoding**

- Categorical variables were encoded using Label Encoding to convert them into numerical values required by the KNN model.


#### Random Forest

**Categorical Encoding**

- Categorical variables were converted into numerical representations using
  Label Encoding.
- Ordinal categorical variables such as checking status, savings status, and
  employment were encoded using manually defined mappings to preserve their
  natural order.



#### Boosting Models

##### XGBoost, CatBoost and LightGBM

- Categorical variables were converted into numerical representations using Label Encoding.

#### CatBoost Custom

- A separate dataset was created for CatBoost Custom to retain categorical features.
- Categorical variables were not encoded, as CatBoost Custom was designed to use them directly during model training.


### Input and Output Preparation

- The input features and target variable were separated before model training.
- Feature scaling was applied specifically to the KNN model, as KNN is distance-based and is sensitive to differences in feature scales.


### Train-Test Split

- The datasets were split into training and testing sets using a 70/30 ratio.
- Each model was trained using its corresponding preprocessed input dataset.

## 4. Modeling

### Model Evaluation

Each model was evaluated on both training and testing datasets using:

- Gini coefficient derived from ROC-AUC
- Classification report
- Confusion matrix

Train and test Gini scores were compared to assess model performance and
generalization.


### Default Modeling

- The models were initially trained and evaluated using their default
configurations to establish baseline performance.

- The models were evaluated using train and test Gini scores, and their
performance was compared based on the test Gini coefficient.


### Hyperparameter Optimization

- Optuna was used to optimize the hyperparameters of KNN, Random Forest,
XGBoost, LightGBM, and CatBoost.



The optimized models were evaluated using the same evaluation framework as
the default models.

- Train and test Gini scores were calculated for each optimized model and
compared with the corresponding default models.

- The absolute difference between Train Gini and Test Gini was also calculated
to compare the performance gap between training and testing data.



### Final Model Selection

Logistic Regression was selected as the final prediction model based on its
stable performance between the training and testing datasets. Although some
optimized boosting models achieved higher Test Gini scores, Logistic
Regression had the smallest Train-Test Gini gap, indicating better
generalization and lower overfitting.

*Logistic Regression achieved a Train Gini of 0.5065 and a Test Gini of 0.4988,
with a Train-Test Gini gap of 0.0077.*


### Univariate Feature Selection

To further improve the selected Logistic Regression model, each feature was
evaluated individually using Logistic Regression. Train and Test Gini scores
were calculated for each variable, and variables meeting the selection
criteria were retained for the final model.

### Final Logistic Regression Model

The selected variables were used to build the final Logistic Regression model.
The dataset was split into training and testing sets using the same 70/30 split,
and the final model was evaluated using Train and Test Gini scores.


### 5. Soft Voting Ensemble

A Soft Voting ensemble model was created by combining Logistic Regression,
LightGBM, and XGBoost.

The ensemble combines the predicted probabilities of the individual models
to produce the final prediction. The model was evaluated using Train and Test
Gini scores.


### 6. Stacking Ensemble

A Stacking ensemble model was created using Logistic Regression, LightGBM,
and XGBoost as base estimators.

Logistic Regression was used as the final estimator. The base models'
predicted probabilities were used as inputs for the final estimator.

The Stacking model was evaluated using Train and Test Gini scores.

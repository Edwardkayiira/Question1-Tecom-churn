edward@Kayiiras-MacBook-Pro telco-customer-churn(EDWARD) % python3 Customer-Churn.py
--- Part A: Initial Data Discovery ---
Dataset contains 7043 rows and 21 features.
   customerID  gender  SeniorCitizen Partner Dependents  ...  PaperlessBilling              PaymentMethod MonthlyCharges TotalCharges Churn
0  7590-VHVEG  Female              0     Yes         No  ...               Yes           Electronic check          29.85        29.85    No
1  5575-GNVDE    Male              0      No         No  ...                No               Mailed check          56.95       1889.5    No
2  3668-QPYBK    Male              0      No         No  ...               Yes               Mailed check          53.85       108.15   Yes
3  7795-CFOCW    Male              0      No         No  ...                No  Bank transfer (automatic)          42.30      1840.75    No
4  9237-HQITU  Female              0      No         No  ...               Yes           Electronic check          70.70       151.65   Yes
5  9305-CDSKC  Female              0      No         No  ...               Yes           Electronic check          99.65        820.5   Yes
6  1452-KIOVK    Male              0      No        Yes  ...               Yes    Credit card (automatic)          89.10       1949.4    No
7  6713-OKOMC  Female              0      No         No  ...                No               Mailed check          29.75        301.9    No
8  7892-POOKP  Female              0     Yes         No  ...               Yes           Electronic check         104.80      3046.05   Yes
9  6388-TABGU    Male              0      No        Yes  ...                No  Bank transfer (automatic)          56.15      3487.95    No

[10 rows x 21 columns]

--- Structural Audit (Feature Types) ---
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 7043 entries, 0 to 7042
Data columns (total 21 columns):
 #   Column            Non-Null Count  Dtype  
---  ------            --------------  -----  
 0   customerID        7043 non-null   object 
 1   gender            7043 non-null   object 
 2   SeniorCitizen     7043 non-null   int64  
 3   Partner           7043 non-null   object 
 4   Dependents        7043 non-null   object 
 5   tenure            7043 non-null   int64  
 6   PhoneService      7043 non-null   object 
 7   MultipleLines     7043 non-null   object 
 8   InternetService   7043 non-null   object 
 9   OnlineSecurity    7043 non-null   object 
 10  OnlineBackup      7043 non-null   object 
 11  DeviceProtection  7043 non-null   object 
 12  TechSupport       7043 non-null   object 
 13  StreamingTV       7043 non-null   object 
 14  StreamingMovies   7043 non-null   object 
 15  Contract          7043 non-null   object 
 16  PaperlessBilling  7043 non-null   object 
 17  PaymentMethod     7043 non-null   object 
 18  MonthlyCharges    7043 non-null   float64
 19  TotalCharges      7043 non-null   object 
 20  Churn             7043 non-null   object 
dtypes: float64(1), int64(2), object(18)
memory usage: 1.1+ MB
None

[TASK 2] Missing values discovered BEFORE handling: 11
[TASK 2] Missing values AFTER removal: 0

--- Sample of Encoded Data ---
   SeniorCitizen  tenure  ...  PaymentMethod_Electronic check  PaymentMethod_Mailed check
0              0       1  ...                            True                       False
1              0      34  ...                           False                        True
2              0       2  ...                           False                        True
3              0      45  ...                           False                       False
4              0       2  ...                            True                       False

[5 rows x 31 columns]

Training set size: 5625 | Testing set size: 1407

--- Model Training Times ---
LogReg: 0.0548s | kNN7: 0.0042s | DTree: 0.0203s

--- Final Performance Metrics ---
           Model  Accuracy  Precision    Recall        F1
0         LogReg  0.786780   0.619355  0.513369  0.561404
1           kNN7  0.754797   0.540845  0.513369  0.526749
2  Decision Tree  0.775409   0.575521  0.590909  0.583113
3    Hard Voting  0.777541   0.591045  0.529412  0.558533
4       Stacking  0.793888   0.643836  0.502674  0.564565

--- ALL TASKS COMPLETED ---
edward@Kayiiras-MacBook-Pro telco-customer-churn(EDWARD) % 
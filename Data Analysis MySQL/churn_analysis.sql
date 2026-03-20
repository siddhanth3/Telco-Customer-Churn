CREATE DATABASE Telecom_DB;
USE Telecom_DB;

DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customerID VARCHAR(50),
    gender VARCHAR(10),
    SeniorCitizen INT,
    Partner VARCHAR(5),
    Dependents VARCHAR(5),
    tenure INT,
    PhoneService VARCHAR(20),
    MultipleLines VARCHAR(20),
    InternetService VARCHAR(20),
    OnlineSecurity VARCHAR(20),
    OnlineBackup VARCHAR(20),
    DeviceProtection VARCHAR(20),
    TechSupport VARCHAR(20),
    StreamingTV VARCHAR(20),
    StreamingMovies VARCHAR(20),
    Contract VARCHAR(20),
    PaperlessBilling VARCHAR(5),
    PaymentMethod VARCHAR(50),
    MonthlyCharges FLOAT,
    TotalCharges VARCHAR(20),
    Churn VARCHAR(5)
);

-- Loaded real-world churn dataset into relational database for analysis.

-- 1.1 Total customers
SELECT COUNT(*) AS total_customers
FROM customers;

-- 1.2  View Sample data
SELECT *
FROM customers
LIMIT 10;

-- 1.3 Check churn distribution , Insight: Understand churn imbalance (Yes vs No). 
SELECT Churn, COUNT(*) AS count
FROM customers
GROUP BY Churn;

-- Data Quality checks
-- 2.1 Find Null
SELECT COUNT(*) 
FROM customers
WHERE TotalCharges IS NULL OR TotalCharges = '';

-- 2.2 Check invalid values
 SELECT DISTINCT Contract
FROM customers;

-- STEP 3: Churn Analysis by Customer Behavior
-- 3.1 Churn by Contract Type (Month-to-month customers churn more.)  
SELECT Contract, COUNT(*) AS churn_count
FROM customers
WHERE Churn = 'Yes'
GROUP BY Contract;

-- 3.2 Churn by Internet Service
SELECT InternetService, COUNT(*) AS churn_count
FROM customers
WHERE Churn = 'Yes'
GROUP BY InternetService;

-- 3.3 Churn by Payment Method 
SELECT PaymentMethod, COUNT(*) AS churn_count
FROM customers
WHERE Churn = 'Yes'
GROUP BY PaymentMethod;

-- STEP 4: Revenue-Focused Analysis
--  4.1 Average monthly charges (churn vs non-churn) 
SELECT Churn, AVG(MonthlyCharges) AS avg_monthly_charge
FROM customers
GROUP BY Churn;

-- 4.2 Revenue at risk  (Estimated revenue loss due to churn using SQL aggregation)
SELECT 
SUM(MonthlyCharges) AS monthly_revenue_lost
FROM customers
WHERE Churn = 'Yes';
  
  
-- STEP 5: Tenure-Based Churn Analysis

--   5.1 Churn by tenure group(New customers are at the highest risk of churn)
SELECT 
  CASE 
    WHEN tenure < 12 THEN '0-1 year'
    WHEN tenure BETWEEN 12 AND 24 THEN '1-2 years'
    ELSE '2+ years'
  END AS tenure_group,
  COUNT(*) AS churn_count
FROM customers
WHERE Churn = 'Yes'
GROUP BY tenure_group;


-- percentage 
SELECT 
  tenure_group,
  churned_customers,
  total_customers,
  ROUND((churned_customers * 100.0) / total_customers, 2) AS churn_percentage
FROM (
    SELECT 
      CASE 
        WHEN tenure < 12 THEN '0-1 year'
        WHEN tenure BETWEEN 12 AND 24 THEN '1-2 years'
        ELSE '2+ years'
      END AS tenure_group,
      COUNT(CASE WHEN Churn = 'Yes' THEN 1 END) AS churned_customers,
      COUNT(*) AS total_customers
    FROM customers
    GROUP BY tenure_group
) t;



--   STEP 6: Feature Preparation for ML (SQL → Python)
SELECT 
    tenure,
    MonthlyCharges,
    Contract,
    PaymentMethod,
    InternetService,
    Churn
FROM customers;








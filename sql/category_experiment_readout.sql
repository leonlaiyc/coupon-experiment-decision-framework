-- Experiment-aware category ITT readout. Economics denominators include every
-- assigned user, including zero-order users.
WITH category_arm_metrics AS (
    SELECT
        experiment_id,
        primary_category,
        "group",
        COUNT(*) AS n_assigned,
        SUM(purchased_d30) AS purchases_d30,
        AVG(purchased_d30) AS purchase_rate_d30,
        SUM(gross_revenue_d180) / COUNT(*) AS gross_revenue_per_assigned_user_d180,
        SUM(discount_cost_d180) / COUNT(*) AS discount_cost_per_assigned_user_d180,
        SUM(net_revenue_d180) / COUNT(*) AS net_revenue_per_assigned_user_d180
    FROM experiment_analysis
    GROUP BY experiment_id, primary_category, "group"
)
SELECT
    experiment_id,
    primary_category,
    SUM(CASE WHEN "group" = 'control' THEN n_assigned ELSE 0 END) AS n_control,
    SUM(CASE WHEN "group" = 'treatment' THEN n_assigned ELSE 0 END) AS n_treatment,
    SUM(CASE WHEN "group" = 'control' THEN purchases_d30 ELSE 0 END) AS control_purchases_d30,
    SUM(CASE WHEN "group" = 'treatment' THEN purchases_d30 ELSE 0 END) AS treatment_purchases_d30,
    MAX(CASE WHEN "group" = 'control' THEN purchase_rate_d30 END) AS control_purchase_rate_d30,
    MAX(CASE WHEN "group" = 'treatment' THEN purchase_rate_d30 END) AS treatment_purchase_rate_d30,
    MAX(CASE WHEN "group" = 'control' THEN gross_revenue_per_assigned_user_d180 END) AS control_gross_revenue_per_assigned_user_d180,
    MAX(CASE WHEN "group" = 'treatment' THEN gross_revenue_per_assigned_user_d180 END) AS treatment_gross_revenue_per_assigned_user_d180,
    MAX(CASE WHEN "group" = 'control' THEN discount_cost_per_assigned_user_d180 END) AS control_discount_cost_per_assigned_user_d180,
    MAX(CASE WHEN "group" = 'treatment' THEN discount_cost_per_assigned_user_d180 END) AS treatment_discount_cost_per_assigned_user_d180,
    MAX(CASE WHEN "group" = 'control' THEN net_revenue_per_assigned_user_d180 END) AS control_net_revenue_per_assigned_user_d180,
    MAX(CASE WHEN "group" = 'treatment' THEN net_revenue_per_assigned_user_d180 END) AS treatment_net_revenue_per_assigned_user_d180
FROM category_arm_metrics
GROUP BY experiment_id, primary_category
ORDER BY experiment_id, primary_category;

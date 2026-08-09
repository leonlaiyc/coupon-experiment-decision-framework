-- Category-level intent-to-treat readout. Revenue denominators are every
-- assigned user in each arm, including users without a purchase.
WITH category_arm_metrics AS (
    SELECT
        primary_category,
        "group",
        COUNT(*) AS n_assigned,
        SUM(made_first_purchase_30d) AS purchases_30d,
        AVG(made_first_purchase_30d) AS purchase_rate_30d,
        SUM(coupon_used) AS coupon_users_30d,
        AVG(coupon_used) AS coupon_usage_rate_30d,
        SUM(gross_revenue_180d) / COUNT(*) AS gross_revenue_per_assigned_user_180d,
        SUM(discount_cost_180d) / COUNT(*) AS discount_cost_per_assigned_user_180d,
        SUM(net_revenue_180d) / COUNT(*) AS net_revenue_per_assigned_user_180d
    FROM experiment_analysis
    GROUP BY primary_category, "group"
),
category_pivot AS (
    SELECT
        primary_category,
        SUM(CASE WHEN "group" = 'control' THEN n_assigned ELSE 0 END) AS n_control,
        SUM(CASE WHEN "group" = 'treatment' THEN n_assigned ELSE 0 END) AS n_treatment,
        SUM(CASE WHEN "group" = 'control' THEN purchases_30d ELSE 0 END) AS control_purchases_30d,
        SUM(CASE WHEN "group" = 'treatment' THEN purchases_30d ELSE 0 END) AS treatment_purchases_30d,
        MAX(CASE WHEN "group" = 'control' THEN purchase_rate_30d END) AS control_purchase_rate_30d,
        MAX(CASE WHEN "group" = 'treatment' THEN purchase_rate_30d END) AS treatment_purchase_rate_30d,
        SUM(CASE WHEN "group" = 'control' THEN coupon_users_30d ELSE 0 END) AS control_coupon_users_30d,
        SUM(CASE WHEN "group" = 'treatment' THEN coupon_users_30d ELSE 0 END) AS treatment_coupon_users_30d,
        MAX(CASE WHEN "group" = 'control' THEN coupon_usage_rate_30d END) AS control_coupon_usage_rate_30d,
        MAX(CASE WHEN "group" = 'treatment' THEN coupon_usage_rate_30d END) AS treatment_coupon_usage_rate_30d,
        MAX(CASE WHEN "group" = 'control' THEN gross_revenue_per_assigned_user_180d END) AS control_gross_revenue_per_assigned_user_180d,
        MAX(CASE WHEN "group" = 'treatment' THEN gross_revenue_per_assigned_user_180d END) AS treatment_gross_revenue_per_assigned_user_180d,
        MAX(CASE WHEN "group" = 'control' THEN discount_cost_per_assigned_user_180d END) AS control_discount_cost_per_assigned_user_180d,
        MAX(CASE WHEN "group" = 'treatment' THEN discount_cost_per_assigned_user_180d END) AS treatment_discount_cost_per_assigned_user_180d,
        MAX(CASE WHEN "group" = 'control' THEN net_revenue_per_assigned_user_180d END) AS control_net_revenue_per_assigned_user_180d,
        MAX(CASE WHEN "group" = 'treatment' THEN net_revenue_per_assigned_user_180d END) AS treatment_net_revenue_per_assigned_user_180d
    FROM category_arm_metrics
    GROUP BY primary_category
)
SELECT
    primary_category,
    n_control,
    n_treatment,
    control_purchases_30d,
    treatment_purchases_30d,
    control_purchase_rate_30d,
    treatment_purchase_rate_30d,
    treatment_purchase_rate_30d - control_purchase_rate_30d AS incremental_purchase_rate_30d,
    control_coupon_users_30d,
    treatment_coupon_users_30d,
    control_coupon_usage_rate_30d,
    treatment_coupon_usage_rate_30d,
    treatment_coupon_usage_rate_30d - control_coupon_usage_rate_30d AS incremental_coupon_usage_rate_30d,
    control_gross_revenue_per_assigned_user_180d,
    treatment_gross_revenue_per_assigned_user_180d,
    treatment_gross_revenue_per_assigned_user_180d - control_gross_revenue_per_assigned_user_180d AS incremental_gross_revenue_per_assigned_user_180d,
    control_discount_cost_per_assigned_user_180d,
    treatment_discount_cost_per_assigned_user_180d,
    treatment_discount_cost_per_assigned_user_180d - control_discount_cost_per_assigned_user_180d AS incremental_discount_cost_per_assigned_user_180d,
    control_net_revenue_per_assigned_user_180d,
    treatment_net_revenue_per_assigned_user_180d,
    treatment_net_revenue_per_assigned_user_180d - control_net_revenue_per_assigned_user_180d AS incremental_net_revenue_per_assigned_user_180d
FROM category_pivot
ORDER BY primary_category;

-- Experiment-aware assigned-user dataset rebuilt from normalized raw tables.
-- All day fields are relative to batch exposure; every assigned user remains in
-- the denominator even when they have no event, redemption, or order.
WITH assigned_users AS (
    SELECT
        exposures.user_id,
        exposures.experiment_id,
        users.primary_category,
        exposures."group",
        exposures.coupon_received,
        users.signup_day,
        exposures.exposure_day
    FROM users
    INNER JOIN experiment_exposures AS exposures
        USING (user_id, experiment_id)
),
early_signal_counts AS (
    SELECT
        user_id,
        experiment_id,
        COUNT(*) FILTER (WHERE event_type = 'repeat_visit' AND event_day BETWEEN 1 AND 14) AS repeat_visits_14d,
        COUNT(*) FILTER (WHERE event_type = 'browse_session' AND event_day BETWEEN 1 AND 14) AS browse_sessions_14d,
        COUNT(*) FILTER (WHERE event_type = 'product_view' AND event_day BETWEEN 1 AND 14) AS product_views_14d,
        COUNT(*) FILTER (WHERE event_type = 'cart_add' AND event_day BETWEEN 1 AND 14) AS cart_adds_14d,
        COUNT(*) FILTER (WHERE event_type = 'discount_page_view' AND event_day BETWEEN 1 AND 14) AS discount_page_views_14d
    FROM web_events
    GROUP BY user_id, experiment_id
),
coupon_window AS (
    SELECT
        user_id,
        experiment_id,
        MAX(CASE WHEN redemption_day BETWEEN 1 AND 30 THEN 1 ELSE 0 END) AS coupon_used,
        COALESCE(SUM(CASE WHEN redemption_day BETWEEN 1 AND 30 THEN coupon_amount ELSE 0 END), 0.0) AS coupon_face_value
    FROM coupon_redemptions
    GROUP BY user_id, experiment_id
),
order_window AS (
    SELECT
        user_id,
        experiment_id,
        MIN(order_day) AS first_purchase_day_180d,
        COUNT(*) FILTER (WHERE order_day BETWEEN 1 AND 30) AS orders_d30,
        COUNT(*) FILTER (WHERE order_day BETWEEN 1 AND 60) AS orders_d60,
        COUNT(*) FILTER (WHERE order_day BETWEEN 1 AND 90) AS orders_d90,
        COUNT(*) FILTER (WHERE order_day BETWEEN 1 AND 180) AS orders_d180,
        COALESCE(SUM(gross_revenue) FILTER (WHERE order_day BETWEEN 1 AND 30), 0.0) AS gross_revenue_d30,
        COALESCE(SUM(gross_revenue) FILTER (WHERE order_day BETWEEN 1 AND 60), 0.0) AS gross_revenue_d60,
        COALESCE(SUM(gross_revenue) FILTER (WHERE order_day BETWEEN 1 AND 90), 0.0) AS gross_revenue_d90,
        COALESCE(SUM(gross_revenue) FILTER (WHERE order_day BETWEEN 1 AND 180), 0.0) AS gross_revenue_d180,
        COALESCE(SUM(discount_cost) FILTER (WHERE order_day BETWEEN 1 AND 30), 0.0) AS discount_cost_d30,
        COALESCE(SUM(discount_cost) FILTER (WHERE order_day BETWEEN 1 AND 60), 0.0) AS discount_cost_d60,
        COALESCE(SUM(discount_cost) FILTER (WHERE order_day BETWEEN 1 AND 90), 0.0) AS discount_cost_d90,
        COALESCE(SUM(discount_cost) FILTER (WHERE order_day BETWEEN 1 AND 180), 0.0) AS discount_cost_d180,
        COALESCE(SUM(net_revenue) FILTER (WHERE order_day BETWEEN 1 AND 30), 0.0) AS net_revenue_d30,
        COALESCE(SUM(net_revenue) FILTER (WHERE order_day BETWEEN 1 AND 60), 0.0) AS net_revenue_d60,
        COALESCE(SUM(net_revenue) FILTER (WHERE order_day BETWEEN 1 AND 90), 0.0) AS net_revenue_d90,
        COALESCE(SUM(net_revenue) FILTER (WHERE order_day BETWEEN 1 AND 180), 0.0) AS net_revenue_d180
    FROM orders
    GROUP BY user_id, experiment_id
)
SELECT
    assigned_users.user_id,
    assigned_users.experiment_id,
    assigned_users.primary_category,
    assigned_users."group",
    assigned_users.coupon_received,
    assigned_users.signup_day,
    assigned_users.exposure_day,
    COALESCE(early_signal_counts.repeat_visits_14d, 0) AS repeat_visits_14d,
    COALESCE(early_signal_counts.browse_sessions_14d, 0) AS browse_sessions_14d,
    COALESCE(early_signal_counts.product_views_14d, 0) AS product_views_14d,
    COALESCE(early_signal_counts.cart_adds_14d, 0) AS cart_adds_14d,
    COALESCE(early_signal_counts.discount_page_views_14d, 0) AS discount_page_views_14d,
    order_window.first_purchase_day_180d,
    CASE WHEN order_window.first_purchase_day_180d <= 30 THEN order_window.first_purchase_day_180d END AS days_to_first_purchase,
    CASE WHEN order_window.first_purchase_day_180d <= 7 THEN 1 ELSE 0 END AS purchased_d7,
    CASE WHEN order_window.first_purchase_day_180d <= 14 THEN 1 ELSE 0 END AS purchased_d14,
    CASE WHEN order_window.first_purchase_day_180d <= 21 THEN 1 ELSE 0 END AS purchased_d21,
    CASE WHEN order_window.first_purchase_day_180d <= 30 THEN 1 ELSE 0 END AS purchased_d30,
    CASE WHEN order_window.first_purchase_day_180d <= 60 THEN 1 ELSE 0 END AS purchased_d60,
    CASE WHEN order_window.first_purchase_day_180d <= 90 THEN 1 ELSE 0 END AS purchased_d90,
    CASE WHEN order_window.first_purchase_day_180d <= 180 THEN 1 ELSE 0 END AS purchased_d180,
    CASE WHEN order_window.first_purchase_day_180d <= 30 THEN 1 ELSE 0 END AS made_first_purchase_30d,
    COALESCE(coupon_window.coupon_used, 0) AS coupon_used,
    COALESCE(coupon_window.coupon_face_value, 0.0) AS coupon_face_value,
    COALESCE(order_window.orders_d30, 0) AS orders_d30,
    COALESCE(order_window.orders_d60, 0) AS orders_d60,
    COALESCE(order_window.orders_d90, 0) AS orders_d90,
    COALESCE(order_window.orders_d180, 0) AS orders_d180,
    COALESCE(order_window.gross_revenue_d30, 0.0) AS gross_revenue_d30,
    COALESCE(order_window.gross_revenue_d60, 0.0) AS gross_revenue_d60,
    COALESCE(order_window.gross_revenue_d90, 0.0) AS gross_revenue_d90,
    COALESCE(order_window.gross_revenue_d180, 0.0) AS gross_revenue_d180,
    COALESCE(order_window.discount_cost_d30, 0.0) AS discount_cost_d30,
    COALESCE(order_window.discount_cost_d60, 0.0) AS discount_cost_d60,
    COALESCE(order_window.discount_cost_d90, 0.0) AS discount_cost_d90,
    COALESCE(order_window.discount_cost_d180, 0.0) AS discount_cost_d180,
    COALESCE(order_window.net_revenue_d30, 0.0) AS net_revenue_d30,
    COALESCE(order_window.net_revenue_d60, 0.0) AS net_revenue_d60,
    COALESCE(order_window.net_revenue_d90, 0.0) AS net_revenue_d90,
    COALESCE(order_window.net_revenue_d180, 0.0) AS net_revenue_d180
FROM assigned_users
LEFT JOIN early_signal_counts USING (user_id, experiment_id)
LEFT JOIN coupon_window USING (user_id, experiment_id)
LEFT JOIN order_window USING (user_id, experiment_id)
ORDER BY assigned_users.experiment_id, assigned_users.user_id;

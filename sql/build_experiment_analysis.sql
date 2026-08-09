-- Rebuild the analysis-ready assigned-user dataset from normalized raw tables.
-- Event and transaction day fields are measured from coupon exposure, so the
-- explicit windows below are relative-to-exposure measurement windows.
WITH assigned_users AS (
    SELECT
        exposures.user_id,
        users.primary_category,
        exposures."group",
        exposures.coupon_received,
        users.signup_day,
        exposures.exposure_day
    FROM users
    INNER JOIN experiment_exposures AS exposures USING (user_id)
),
event_windows AS (
    SELECT
        events.user_id,
        events.event_type,
        CAST(events.event_day AS INTEGER) AS days_from_exposure
    FROM web_events AS events
    INNER JOIN assigned_users USING (user_id)
    WHERE events.event_day BETWEEN 0 AND 30
),
early_signal_counts AS (
    SELECT
        user_id,
        COUNT(*) FILTER (WHERE event_type = 'repeat_visit' AND days_from_exposure BETWEEN 0 AND 14) AS repeat_visits_14d,
        COUNT(*) FILTER (WHERE event_type = 'browse_session' AND days_from_exposure BETWEEN 0 AND 14) AS browse_sessions_14d,
        COUNT(*) FILTER (WHERE event_type = 'product_view' AND days_from_exposure BETWEEN 0 AND 14) AS product_views_14d,
        COUNT(*) FILTER (WHERE event_type = 'cart_add' AND days_from_exposure BETWEEN 0 AND 14) AS cart_adds_14d,
        COUNT(*) FILTER (WHERE event_type = 'discount_page_view' AND days_from_exposure BETWEEN 0 AND 14) AS discount_page_views_14d
    FROM event_windows
    GROUP BY user_id
),
purchase_window AS (
    SELECT
        user_id,
        MAX(CASE WHEN event_type = 'first_purchase' AND days_from_exposure BETWEEN 0 AND 30 THEN 1 ELSE 0 END) AS made_first_purchase_30d
    FROM event_windows
    GROUP BY user_id
),
coupon_window AS (
    SELECT
        redemptions.user_id,
        MAX(CASE WHEN redemptions.redemption_day BETWEEN 0 AND 30 THEN 1 ELSE 0 END) AS coupon_used,
        COALESCE(SUM(CASE WHEN redemptions.redemption_day BETWEEN 0 AND 30 THEN redemptions.coupon_amount ELSE 0 END), 0.0) AS coupon_face_value
    FROM coupon_redemptions AS redemptions
    INNER JOIN assigned_users USING (user_id)
    GROUP BY redemptions.user_id
),
order_window AS (
    SELECT
        orders.user_id,
        COUNT(*) FILTER (WHERE orders.order_day BETWEEN 0 AND 180) AS orders_180d,
        COALESCE(SUM(orders.gross_revenue) FILTER (WHERE orders.order_day BETWEEN 0 AND 180), 0.0) AS gross_revenue_180d,
        COALESCE(SUM(orders.discount_cost) FILTER (WHERE orders.order_day BETWEEN 0 AND 180), 0.0) AS discount_cost_180d,
        COALESCE(SUM(orders.net_revenue) FILTER (WHERE orders.order_day BETWEEN 0 AND 180), 0.0) AS net_revenue_180d
    FROM orders
    INNER JOIN assigned_users USING (user_id)
    GROUP BY orders.user_id
)
SELECT
    assigned_users.user_id,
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
    COALESCE(purchase_window.made_first_purchase_30d, 0) AS made_first_purchase_30d,
    COALESCE(coupon_window.coupon_used, 0) AS coupon_used,
    COALESCE(coupon_window.coupon_face_value, 0.0) AS coupon_face_value,
    COALESCE(order_window.orders_180d, 0) AS orders_180d,
    COALESCE(order_window.gross_revenue_180d, 0.0) AS gross_revenue_180d,
    COALESCE(order_window.discount_cost_180d, 0.0) AS discount_cost_180d,
    COALESCE(order_window.net_revenue_180d, 0.0) AS net_revenue_180d
FROM assigned_users
LEFT JOIN early_signal_counts USING (user_id)
LEFT JOIN purchase_window USING (user_id)
LEFT JOIN coupon_window USING (user_id)
LEFT JOIN order_window USING (user_id)
ORDER BY assigned_users.user_id;

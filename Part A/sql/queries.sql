

-- Q1

SELECT
    p.plan_name,
    ROUND(SUM(r.amount_inr),2) AS total_revenue,
    ROUND(AVG(r.amount_inr),2) AS avg_amount,
    COUNT(DISTINCT s.subscriber_id) AS subscribers

FROM recharges r

INNER JOIN subscribers s
ON s.subscriber_id = r.subscriber_id

INNER JOIN plans p
ON s.plan_id = p.plan_id

WHERE r.status='success'

GROUP BY p.plan_name

ORDER BY total_revenue DESC


-- Q2

SELECT s.*
FROM subscribers s

LEFT JOIN
(
SELECT DISTINCT subscriber_id
FROM recharges
WHERE status='success'
) r

ON s.subscriber_id = r.subscriber_id

WHERE r.subscriber_id IS NULL


-- Q3

WITH totals AS
(
SELECT
s.subscriber_id,
s.city,
SUM(r.amount_inr) total_amount

FROM subscribers s

JOIN recharges r
ON s.subscriber_id=r.subscriber_id

WHERE r.status='success'

GROUP BY
s.subscriber_id,
s.city
)

SELECT
*,

RANK() OVER(
PARTITION BY city
ORDER BY total_amount DESC
) rank_val,

DENSE_RANK() OVER(
PARTITION BY city
ORDER BY total_amount DESC
) dense_rank_val,

ROW_NUMBER() OVER(
PARTITION BY city
ORDER BY total_amount DESC,
subscriber_id
) row_num

FROM totals


-- Q4

SELECT
recharge_id,
recharge_date,
amount_inr,

SUM(amount_inr)
OVER(
ORDER BY recharge_date,
recharge_id
) running_total

FROM recharges

WHERE subscriber_id='TP00010'
AND status='success'

ORDER BY recharge_date,
recharge_id


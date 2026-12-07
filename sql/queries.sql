-- Q1: Revenue by plan (successful recharge rows)
SELECT p.plan_name, ROUND(SUM(r.amount_inr),2) AS revenue_inr,
       ROUND(AVG(r.amount_inr),2) AS avg_recharge_inr,
       COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r JOIN subscribers s USING(subscriber_id)
JOIN plans p USING(plan_id) WHERE r.status='success'
GROUP BY p.plan_name ORDER BY revenue_inr DESC;

-- Q2: Subscribers with no successful recharge
SELECT s.subscriber_id,s.city,s.tenure_months
FROM subscribers s LEFT JOIN recharges r
ON s.subscriber_id=r.subscriber_id AND r.status='success'
WHERE r.recharge_id IS NULL;

-- Q3: Revenue ranking within city
SELECT city,subscriber_id,revenue_inr,
       RANK() OVER(PARTITION BY city ORDER BY revenue_inr DESC) AS rank_in_city,
       DENSE_RANK() OVER(PARTITION BY city ORDER BY revenue_inr DESC) AS dense_rank_in_city,
       ROW_NUMBER() OVER(PARTITION BY city ORDER BY revenue_inr DESC,subscriber_id) AS row_number_in_city
FROM (SELECT s.city,s.subscriber_id,COALESCE(SUM(CASE WHEN r.status='success' THEN r.amount_inr END),0) revenue_inr
      FROM subscribers s LEFT JOIN recharges r USING(subscriber_id) GROUP BY s.city,s.subscriber_id);

-- Q4: Running total for subscriber TP000019
SELECT recharge_id,recharge_date,amount_inr,
       SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id ROWS UNBOUNDED PRECEDING) AS running_total
FROM recharges WHERE subscriber_id='TP000019' AND status='success';

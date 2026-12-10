-- Part 1, Task 3: How likely is congestion, and is weather linked to it?
-- What we mean by each term:
--   * Congestion       : traffic_volume above 5,500
--   * Clear weather    : weather_main is 'Clear'
--   * Cloudy weather   : weather_main is 'Clouds'
--   * High temperature : temp above 292 K
-- "Above" means strictly greater than. Exactly 5,500 or 292 does not count.
-- Every row is used, including repeated hours. So each probability here
-- is the share of ROWS in the file, not the share of unique hours.
-- Temperatures stay in kelvin.

.bail on
.headers on
.mode column


-- Mark each row with simple yes (1) or no (0) answers.
-- Because they are 1s and 0s, adding them up counts the "yes" rows,
-- and averaging them gives the probability.
DROP VIEW IF EXISTS traffic_flags;

CREATE VIEW traffic_flags AS
SELECT
    date_time,
    weather_main,
    CASE WHEN traffic_volume > 5500 THEN 1 ELSE 0 END    AS is_congested,
    CASE WHEN weather_main = 'Clear' THEN 1 ELSE 0 END   AS is_clear,
    CASE WHEN weather_main = 'Clouds' THEN 1 ELSE 0 END  AS is_cloudy,
    CASE WHEN temp > 292 THEN 1 ELSE 0 END               AS is_hot
FROM traffic;


-- 
-- 3.1  Basic probability
-- 

.print
.print === 3.1a The counts behind the probabilities ===

SELECT
    COUNT(*)                     AS total_rows,
    SUM(is_congested)            AS congested_rows,
    SUM(is_clear)                AS clear_rows,
    SUM(is_congested * is_clear) AS congested_and_clear_rows
FROM traffic_flags;


.print
.print === 3.1b P(Congestion), P(Clear) and P(Congestion AND Clear) ===

-- is_congested * is_clear equals 1 only when both are true
SELECT
    ROUND(AVG(is_congested), 4)            AS p_congestion,
    ROUND(AVG(is_clear), 4)                AS p_clear,
    ROUND(AVG(is_congested * is_clear), 4) AS p_congestion_and_clear
FROM traffic_flags;


-- 
-- 3.2  Conditional probability
-- 

.print
.print === 3.2a P(Clear given Congestion) ===

-- "Given congestion" means we look only at the congested rows
SELECT
    SUM(is_clear)           AS clear_rows,
    COUNT(*)                AS congested_rows,
    ROUND(AVG(is_clear), 4) AS p_clear_given_congestion
FROM traffic_flags
WHERE is_congested = 1;


.print
.print === 3.2b P(High temperature given Congestion) ===

SELECT
    SUM(is_hot)           AS hot_rows,
    COUNT(*)              AS congested_rows,
    ROUND(AVG(is_hot), 4) AS p_hot_given_congestion
FROM traffic_flags
WHERE is_congested = 1;


.print
.print === 3.2c For comparison: how common is high temperature overall? ===

SELECT ROUND(AVG(is_hot), 4) AS p_hot_all_rows
FROM traffic_flags;


.print
.print === 3.2d Are clear weather and congestion independent? ===

-- If two events are independent, then
--     P(A and B) = P(A) x P(B)
-- So we compare what we see with what independence would predict.
-- ratio = observed / expected. A ratio of 1 means an exact match.
WITH probabilities AS (
    SELECT
        AVG(is_congested)            AS p_congestion,
        AVG(is_clear)                AS p_clear,
        AVG(is_congested * is_clear) AS p_both
    FROM traffic_flags
)
SELECT
    ROUND(p_both, 4)                             AS observed_p_both,
    ROUND(p_congestion * p_clear, 4)             AS expected_if_independent,
    ROUND(p_both - p_congestion * p_clear, 4)    AS difference,
    ROUND(p_both / (p_congestion * p_clear), 4)  AS ratio
FROM probabilities;


.print
.print === 3.2e The same check for every weather type ===

-- exactly_equal uses whole-number counts, so rounding cannot affect it.
-- Be careful with types that have very few rows.
WITH totals AS (
    SELECT
        COUNT(*)          AS all_rows,
        SUM(is_congested) AS all_congested
    FROM traffic_flags
),
by_weather AS (
    SELECT
        weather_main,
        COUNT(*)          AS weather_rows,
        SUM(is_congested) AS congested_rows
    FROM traffic_flags
    GROUP BY weather_main
)
SELECT
    w.weather_main,
    w.weather_rows,
    w.congested_rows,
    ROUND(1.0 * w.congested_rows / w.weather_rows, 4) AS p_congestion_given_weather,
    ROUND(1.0 * w.congested_rows / t.all_rows, 4)     AS observed_p_both,
    ROUND(
        (1.0 * w.weather_rows / t.all_rows)
      * (1.0 * t.all_congested / t.all_rows),
        4
    )                                                 AS expected_if_independent,
    ROUND(
        (1.0 * w.congested_rows * t.all_rows)
      / (w.weather_rows * t.all_congested),
        3
    )                                                 AS ratio,
    CASE
        WHEN w.congested_rows * t.all_rows = w.weather_rows * t.all_congested
        THEN 'Yes'
        ELSE 'No'
    END                                               AS exactly_equal
FROM by_weather AS w
CROSS JOIN totals AS t
ORDER BY w.weather_rows DESC;


.print
.print === 3.2f Counts for the odds ratio: clear versus cloudy ===

SELECT
    weather_main,
    SUM(is_congested)                                    AS congested_rows,
    COUNT(*) - SUM(is_congested)                         AS not_congested_rows,
    ROUND(AVG(is_congested), 4)                          AS p_congestion,
    ROUND(1.0 * SUM(is_congested)
          / (COUNT(*) - SUM(is_congested)), 4)           AS odds_of_congestion
FROM traffic_flags
WHERE is_clear = 1 OR is_cloudy = 1
GROUP BY weather_main
ORDER BY weather_main;


.print
.print === 3.2g Odds ratio of congestion: clear compared with cloudy ===

-- Odds = congested rows divided by rows that are not congested.
-- Odds ratio = odds in clear weather divided by odds in cloudy weather.
--   Below 1: the odds of congestion are lower when it is clear.
--   Above 1: the odds are higher when it is clear.
--   Equal to 1: the odds are the same.
WITH counts AS (
    SELECT
        SUM(is_clear * is_congested)        AS clear_yes,
        SUM(is_clear * (1 - is_congested))  AS clear_no,
        SUM(is_cloudy * is_congested)       AS cloudy_yes,
        SUM(is_cloudy * (1 - is_congested)) AS cloudy_no
    FROM traffic_flags
)
SELECT
    ROUND(
        (1.0 * clear_yes / clear_no) / (1.0 * cloudy_yes / cloudy_no),
        4
    ) AS odds_ratio_clear_vs_cloudy
FROM counts;


-- 
-- Extra context for the conclusion: does time of day matter?
-- 

.print
.print === 3.2h Chance of congestion by hour: clear versus cloudy ===

-- Comparing within the same hour stops differences between hours
-- from being mistaken for a weather effect.
SELECT
    strftime('%H', date_time) AS hour_of_day,
    ROUND(AVG(is_congested), 4) AS p_congestion_all,
    SUM(is_clear)  AS clear_rows,
    ROUND(AVG(CASE WHEN is_clear = 1 THEN is_congested END), 4)  AS p_congestion_clear,
    SUM(is_cloudy) AS cloudy_rows,
    ROUND(AVG(CASE WHEN is_cloudy = 1 THEN is_congested END), 4) AS p_congestion_cloudy
FROM traffic_flags
GROUP BY hour_of_day
ORDER BY hour_of_day;


.print
.print === 3.2i Clear versus cloudy after matching by hour ===

-- First, count the rows in each hour.
-- Then we ask two questions:
--   1. If clear rows had the same congestion chance as cloudy rows
--      in the same hour, how many congested clear rows would we expect?
--   2. What is the odds ratio when each hour is compared with itself
--      and the hours are then combined?
--      (This is called the Mantel-Haenszel odds ratio.)
WITH hourly AS (
    SELECT
        strftime('%H', date_time)           AS hour_of_day,
        SUM(is_clear * is_congested)        AS clear_yes,
        SUM(is_clear * (1 - is_congested))  AS clear_no,
        SUM(is_cloudy * is_congested)       AS cloudy_yes,
        SUM(is_cloudy * (1 - is_congested)) AS cloudy_no
    FROM traffic_flags
    GROUP BY hour_of_day
)
SELECT
    SUM(clear_yes) AS actual_congested_clear,
    ROUND(
        SUM(
            1.0 * (clear_yes + clear_no)
          * cloudy_yes / (cloudy_yes + cloudy_no)
        ),
        1
    ) AS expected_at_cloudy_rates,
    ROUND(
        SUM(1.0 * clear_yes * cloudy_no
            / (clear_yes + clear_no + cloudy_yes + cloudy_no))
      / SUM(1.0 * clear_no * cloudy_yes
            / (clear_yes + clear_no + cloudy_yes + cloudy_no)),
        4
    ) AS hour_matched_odds_ratio
FROM hourly;


.print
.print === 3.2j Share of rows that fall in hours with no congestion at all ===

WITH quiet_hours AS (
    SELECT strftime('%H', date_time) AS hour_of_day
    FROM traffic_flags
    GROUP BY hour_of_day
    HAVING SUM(is_congested) = 0
)
SELECT
    weather_main,
    COUNT(*) AS total_rows,
    ROUND(
        100.0 * AVG(
            CASE
                WHEN strftime('%H', date_time)
                     IN (SELECT hour_of_day FROM quiet_hours)
                THEN 1 ELSE 0
            END
        ),
        1
    ) AS pct_in_quiet_hours
FROM traffic_flags
WHERE is_clear = 1 OR is_cloudy = 1
GROUP BY weather_main
ORDER BY weather_main;


-- 
-- What the results tell us
-- (These notes describe the results from the supplied CSV file.)
-- 
--
-- 3.1  Basic probability (out of 48,204 rows)
--   * P(Congestion)           =  7,100 / 48,204 = 0.1473
--   * P(Clear)                = 13,391 / 48,204 = 0.2778
--   * P(Congestion and Clear) =  1,763 / 48,204 = 0.0366
--
-- 3.2  Conditional probability
--   * P(Clear | Congestion) = 1,763 / 7,100 = 0.2483.
--     This is a little lower than P(Clear) = 0.2778.
--   * P(Temp above 292 K | Congestion) = 1,867 / 7,100 = 0.2630.
--     This is a little higher than the figure for all rows, 0.2438.
--
-- Independence (product rule)
--   * Observed P(Congestion and Clear) = 0.0366.
--   * Expected if independent = P(Congestion) x P(Clear) = 0.0409.
--   * The two are not equal (ratio 0.894), so clear weather and
--     congestion are not independent in these rows.
--   * No weather type matches exactly. Some are very close, such as
--     Mist (ratio 0.980) and Smoke (1.018).
--   * Smoke and Squall have very few rows, so do not rely on them.
--   * The product rule alone cannot tell us whether a gap is larger
--     than chance would produce.
--
-- Odds ratio
--   * Clear versus cloudy = 0.7354. Overall, the odds of congestion
--     are about 26% lower in clear rows than in cloudy rows.
--     This is a change in odds, not in probability.
--
-- Conclusion: what does this say about weather and congestion?
--   * Looking at all rows together, congestion is less common in clear
--     weather (13.2%) than in cloudy weather (17.1%).
--   * Much of that gap is about timing. About 56.8% of clear rows fall
--     in hours that never have congestion, compared with 43.9% of
--     cloudy rows.
--   * After matching by hour, the odds ratio is about 1.01. We would
--     expect about 1,753 congested clear rows at cloudy-weather rates,
--     and we see 1,763.
--   * So, combined across hours, clear and cloudy weather show almost
--     no difference. Individual hours still differ in both directions.
--   * The data gives no good evidence that clear skies reduce
--     congestion. For planning, time of day is a much stronger signal.
--   * This does not prove that weather has no effect. We have not
--     matched for weekdays, seasons or holidays, and repeated hours
--     can carry more than one weather label.

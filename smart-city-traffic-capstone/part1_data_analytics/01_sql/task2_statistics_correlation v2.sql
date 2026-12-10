-------
-- Part 1, Task 2: Describing traffic volume and its link to temperature
-- * Every row is used, including repeated hours.
-- * Temperatures stay in kelvin. Rows showing 0 K are retained.
-- * Standard deviation and variance use the population formula
--   (we divide by the number of rows).
-- * We calculate both Pearson and Spearman correlations.
-------

.bail on
.headers on
.mode column


-- 
-- 2.1 What does typical traffic look like, and how much variations?
-- 

.print
.print === 2.1a Mean (the simple average) ===

SELECT
    COUNT(*)                      AS total_rows,
    ROUND(AVG(traffic_volume), 2) AS mean_traffic
FROM traffic;


.print
.print === 2.1b Median (the middle value) ===

-- Line up all the traffic values from smallest to largest and number them.
-- With an odd number of rows there is one middle value.
-- With an even number there are two, so we take their average.
-- The two position formulas below handle both cases.
WITH sorted_traffic AS (
    SELECT
        traffic_volume,
        ROW_NUMBER() OVER (ORDER BY traffic_volume) AS position,
        COUNT(*) OVER ()                            AS total_rows
    FROM traffic
)
SELECT AVG(traffic_volume) AS median_traffic
FROM sorted_traffic
WHERE position IN ((total_rows + 1) / 2, (total_rows + 2) / 2);


.print
.print === 2.1c Variance and standard deviation (population) ===

-- Variance: How far each row is from the mean, square that gap,
-- and then average all the squared gaps.
-- Standard deviation is the square root of the variance. It brings
-- the answer back to the same unit as traffic volume.
WITH overall AS (
    SELECT AVG(traffic_volume) AS mean_traffic
    FROM traffic
),
spread AS (
    SELECT
        AVG(
            (t.traffic_volume - o.mean_traffic)
          * (t.traffic_volume - o.mean_traffic)
        ) AS variance
    FROM traffic AS t
    CROSS JOIN overall AS o
)
SELECT
    ROUND(variance, 2)       AS variance_traffic,
    ROUND(SQRT(variance), 2) AS std_dev_traffic
FROM spread;


.print
.print === 2.1d Range (highest minus lowest) ===

SELECT
    MIN(traffic_volume)                       AS lowest_traffic,
    MAX(traffic_volume)                       AS highest_traffic,
    MAX(traffic_volume) - MIN(traffic_volume) AS traffic_range
FROM traffic;


.print
.print === 2.1e Extra context: where do the quarter points fall? ===

-- This splits the sorted rows into four groups of almost equal size.
-- The highest value in each group shows roughly where that quarter ends.
WITH quarters AS (
    SELECT
        traffic_volume,
        NTILE(4) OVER (ORDER BY traffic_volume) AS quarter_number
    FROM traffic
)
SELECT
    quarter_number,
    COUNT(*)            AS total_rows,
    MIN(traffic_volume) AS lowest_traffic,
    MAX(traffic_volume) AS highest_traffic
FROM quarters
GROUP BY quarter_number
ORDER BY quarter_number;


-- 
-- 2.2  Do temperature and traffic volume move together?
-- 

.print
.print === 2.2a Pearson correlation: is there a straight-line pattern? ===

-- Pearson's r always falls between -1 and +1.
--   Above 0: higher temperatures tend to come with more traffic.
--   Below 0: higher temperatures tend to come with less traffic.
--   Near 0 : there is little straight-line pattern.
WITH averages AS (
    SELECT
        AVG(temp)           AS mean_temp,
        AVG(traffic_volume) AS mean_traffic
    FROM traffic
),
gaps AS (
    -- How far is each row from the two averages?
    SELECT
        t.temp - a.mean_temp              AS temp_gap,
        t.traffic_volume - a.mean_traffic AS traffic_gap
    FROM traffic AS t
    CROSS JOIN averages AS a
),
result AS (
    SELECT
        SUM(temp_gap * traffic_gap)
          / SQRT(SUM(temp_gap * temp_gap) * SUM(traffic_gap * traffic_gap)) AS r
    FROM gaps
)
SELECT
    ROUND(r, 4)           AS pearson_r,
    ROUND(r * r, 4)       AS r_squared,
    ROUND(100 * r * r, 1) AS r_squared_pct
FROM result;


.print
.print === 2.2b Spearman correlation: do the rankings move together? ===

-- Spearman is Pearson worked out on ranks instead of the raw values.
-- Rows with the same value share the average of their positions.
-- For example, two rows tied for positions 5 and 6 both get 5.5.
WITH ranked AS (
    SELECT
        RANK() OVER (ORDER BY temp)
          + (COUNT(*) OVER (PARTITION BY temp) - 1) / 2.0           AS temp_rank,
        RANK() OVER (ORDER BY traffic_volume)
          + (COUNT(*) OVER (PARTITION BY traffic_volume) - 1) / 2.0 AS traffic_rank
    FROM traffic
),
averages AS (
    SELECT
        AVG(temp_rank)    AS mean_temp_rank,
        AVG(traffic_rank) AS mean_traffic_rank
    FROM ranked
),
gaps AS (
    SELECT
        r.temp_rank - a.mean_temp_rank       AS temp_gap,
        r.traffic_rank - a.mean_traffic_rank AS traffic_gap
    FROM ranked AS r
    CROSS JOIN averages AS a
)
SELECT
    ROUND(
        SUM(temp_gap * traffic_gap)
          / SQRT(SUM(temp_gap * temp_gap) * SUM(traffic_gap * traffic_gap)),
        4
    ) AS spearman_rho
FROM gaps;


-- 
-- Why a correlation is not proof of cause
-- 

.print
.print === 2.2c Time of day: temperature and traffic both change with it ===

SELECT
    strftime('%H', date_time)     AS hour_of_day,
    COUNT(*)                      AS total_rows,
    ROUND(AVG(temp), 2)           AS average_temp_k,
    ROUND(AVG(traffic_volume), 0) AS average_traffic
FROM traffic
GROUP BY hour_of_day
ORDER BY hour_of_day;

-- Note: the 0 K rows fall between 03:00 and 08:00, so they pull 
-- the average temperature for those hours down slightly.

.print
.print === 2.2d Pearson correlation within each hour of the day ===

-- Each row is compared only with other rows from the same hour.
-- This removes the effect of moving from one hour to another.
-- It does not remove other influences, such as weekends or seasons.
WITH hour_averages AS (
    SELECT
        strftime('%H', date_time) AS hour_of_day,
        AVG(temp)                 AS mean_temp,
        AVG(traffic_volume)       AS mean_traffic
    FROM traffic
    GROUP BY hour_of_day
),
gaps AS (
    SELECT
        a.hour_of_day,
        t.temp - a.mean_temp              AS temp_gap,
        t.traffic_volume - a.mean_traffic AS traffic_gap
    FROM traffic AS t
    JOIN hour_averages AS a
      ON a.hour_of_day = strftime('%H', t.date_time)
)
SELECT
    hour_of_day,
    ROUND(
        SUM(temp_gap * traffic_gap)
          / SQRT(SUM(temp_gap * temp_gap) * SUM(traffic_gap * traffic_gap)),
        4
    ) AS pearson_r
FROM gaps
GROUP BY hour_of_day
ORDER BY hour_of_day;


-- =====================================================================
-- What the results tell us
-- (These notes describe the results from the supplied CSV file.)
-- =====================================================================
--
-- 2.1  Traffic volume
--   * Mean 3,259.82 and median 3,380 vehicles per hour. The mean is
--     about 120 lower, so the two measures of "typical" are fairly close.
--     They do not show the full shape of the data on their own.
--   * The standard deviation is 1,986.84, about 61% of the mean.
--     Traffic varies a lot from one record to another.
--   * The variance is 3,947,533.43, in squared vehicles per hour.
--     The standard deviation is easier to interpret.
--   * The range is 7,280 (from 0 to 7,280). It depends only on the two
--     most extreme values. The two zero-traffic rows should be checked.
--   * The quarter points are roughly 1,193, 3,380 and 4,933, so the
--     middle half of the records spans about 3,740 vehicles per hour.
--   * Average traffic ranges from about 371 at 03:00 to 5,664 at 16:00.
--     Time of day is clearly linked to much of the variation we see.
--
-- 2.2  Temperature and traffic volume
--   * Pearson r = 0.1303. Direction: positive. Warmer records tend to
--     have somewhat more traffic.
--   * Strength: weak. A straight line using temperature accounts for
--     only about 1.7% of the variation in traffic volume.
--   * Spearman rho = 0.1329 also shows a weak positive relationship.
--
-- Why this does not show that temperature causes traffic
--   * A correlation only says that two things tend to move together.
--   * Time of day is linked to both. Afternoons are warmer and busy,
--     while the hours after midnight are cooler and quiet.
--   * The pattern is not that simple: 06:00 to 08:00 is cool but busy.
--   * Within each hour the correlation is still positive (about 0.05 to
--     0.39), so time of day does not explain the whole relationship.
--   * Season, weekends, holidays, other weather and roadworks might
--     also play a part. We have not tested them here, and the file has
--     no roadworks information.
--   * Gaps and repeated hours can also affect the results.
--   * A causal claim would need a study design that deals with these
--     other influences. This calculation cannot do that.

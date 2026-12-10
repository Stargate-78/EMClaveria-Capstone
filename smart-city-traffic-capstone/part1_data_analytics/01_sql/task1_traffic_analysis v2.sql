-------
-- Part 1, Task 1: Looking at traffic on westbound I-94
--
-- How to run it (keep the CSV in the same folder):
--     sqlite3 traffic.db < task1_traffic_analysis.sql
--
-- You need the sqlite3 command-line tool, version 3.32 or newer.
--
-- Two things to know before reading the results:
--   * We use every row in the file, even when the same hour appears
--     more than once. This makes the totals higher than they would be
--     if each hour were counted only once.
--   * Temperatures are left in kelvin, just as they come in the file.
-------

-- Stop at the first error instead of carrying on
.bail on


-- =====================================================================
-- 1.1  Load the data and verify
-- =====================================================================

-- Start with a clean table, so the script can be run again safely
DROP TABLE IF EXISTS traffic;

CREATE TABLE traffic (
    holiday             TEXT,
    temp                REAL,      -- in kelvin
    rain_1h             REAL,
    snow_1h             REAL,
    clouds_all          INTEGER,
    weather_main        TEXT,
    weather_description TEXT,
    date_time           TEXT,      -- looks like 2012-10-02 09:00:00
    traffic_volume      INTEGER
);

-- Bring in the CSV. We skip the first line because it only holds the headings.
.import --csv --skip 1 Metro_Interstate_Traffic_Volume.csv traffic

-- Show the results as neat columns with headings
.headers on
.mode column

.print
.print === 1.1a How many rows are there, and what dates do they cover? ===

-- We expect 48,204 rows
SELECT
    COUNT(*)       AS total_rows,
    MIN(date_time) AS first_record,
    MAX(date_time) AS last_record
FROM traffic;

.print
.print === 1.1b A quick look at the first five rows ===

SELECT *
FROM traffic
LIMIT 5;


.print
.print === 1.1c Is anything blank, or is any date unreadable? ===

-- Each count adds 1 for every problem row, so we hope to see all zeros
SELECT
    COUNT(CASE WHEN holiday IS NULL OR holiday = '' THEN 1 END)               AS blank_holiday,
    COUNT(CASE WHEN temp IS NULL OR temp = '' THEN 1 END)                     AS blank_temp,
    COUNT(CASE WHEN weather_main IS NULL OR weather_main = '' THEN 1 END)     AS blank_weather,
    COUNT(CASE WHEN datetime(date_time) IS NULL THEN 1 END)                   AS bad_dates,
    COUNT(CASE WHEN traffic_volume IS NULL OR traffic_volume = '' THEN 1 END) AS blank_traffic
FROM traffic;


.print
.print === 1.1d What are the lowest and highest values? ===

-- A temperature of 0 K is not possible outdoors, so we count those rows too
SELECT
    MIN(temp)                            AS lowest_temp_k,
    MAX(temp)                            AS highest_temp_k,
    COUNT(CASE WHEN temp = 0 THEN 1 END) AS zero_temp_rows,
    MIN(traffic_volume)                  AS lowest_traffic,
    MAX(traffic_volume)                  AS highest_traffic
FROM traffic;


.print
.print === 1.1e Do some hours appear more than once? ===

-- The difference between all rows and unique hours gives the repeats.
-- We only count them here. They stay in the data.
SELECT
    COUNT(*)                             AS total_rows,
    COUNT(DISTINCT date_time)            AS unique_hours,
    COUNT(*) - COUNT(DISTINCT date_time) AS repeated_rows
FROM traffic;


.print
.print === 1.1f How are holidays recorded? ===

-- Ordinary days have the word None in the holiday column.
-- The last column checks whether a holiday name ever appears after midnight.
SELECT
    holiday,
    COUNT(*) AS total_rows,
    COUNT(CASE WHEN time(date_time) <> '00:00:00' THEN 1 END) AS rows_after_midnight
FROM traffic
GROUP BY holiday
ORDER BY total_rows DESC;

-- 
-- 1.2  How did traffic change from year to year (2012 to 2017)?
-- 
-- Build a yearly summary once, so we can reuse it below.
-- Besides the totals, we note how much data each year really has.

DROP VIEW IF EXISTS yearly_traffic;

CREATE VIEW yearly_traffic AS
SELECT
    strftime('%Y', date_time)                 AS year,
    SUM(traffic_volume)                       AS total_traffic,
    COUNT(*)                                  AS total_rows,
    COUNT(DISTINCT date_time)                 AS hours_recorded,
    COUNT(DISTINCT date(date_time))           AS days_recorded,
    COUNT(DISTINCT strftime('%m', date_time)) AS months_recorded,
    AVG(traffic_volume)                       AS average_per_row
FROM traffic
WHERE date_time >= '2012-01-01'
  AND date_time <  '2018-01-01'
GROUP BY year;


.print
.print === 1.2a Yearly totals, including the details ===

SELECT
    year,
    total_traffic,
    total_rows,
    hours_recorded,
    days_recorded,
    months_recorded,
    ROUND(average_per_row, 1) AS average_per_row
FROM yearly_traffic
ORDER BY year;


.print
.print === 1.2b Did each year go up or down compared with the year before? ===

-- Step 1: LAG places last year's figures next to this year's.
-- Step 2: work out the differences.
-- 2012 is the first year, so it has nothing to compare with.

WITH with_last_year AS (
    SELECT
        year,
        total_traffic,
        total_rows,
        average_per_row,
        LAG(total_traffic)   OVER (ORDER BY year) AS last_total,
        LAG(total_rows)      OVER (ORDER BY year) AS last_rows,
        LAG(average_per_row) OVER (ORDER BY year) AS last_average
    FROM yearly_traffic
)

SELECT
    year,
    total_traffic,
    total_traffic - last_total AS change_in_total,
    ROUND(100.0 * (total_traffic - last_total) / last_total, 1) AS total_change_pct,
    CASE
        WHEN last_total IS NULL         THEN '-'
        WHEN total_traffic > last_total THEN 'Increase'
        WHEN total_traffic < last_total THEN 'Decrease'
        ELSE 'No change'
    END AS direction,
    ROUND(100.0 * (total_rows - last_rows) / last_rows, 1) AS rows_change_pct,
    ROUND(100.0 * (average_per_row - last_average) / last_average, 1) AS average_change_pct
FROM with_last_year
ORDER BY year;


.print
.print === 1.2c Rows in each month of each year (look for the gaps) ===

-- A zero means there is no data at all for that month
SELECT
    strftime('%m', date_time) AS month,
    COUNT(CASE WHEN strftime('%Y', date_time) = '2012' THEN 1 END) AS in_2012,
    COUNT(CASE WHEN strftime('%Y', date_time) = '2013' THEN 1 END) AS in_2013,
    COUNT(CASE WHEN strftime('%Y', date_time) = '2014' THEN 1 END) AS in_2014,
    COUNT(CASE WHEN strftime('%Y', date_time) = '2015' THEN 1 END) AS in_2015,
    COUNT(CASE WHEN strftime('%Y', date_time) = '2016' THEN 1 END) AS in_2016,
    COUNT(CASE WHEN strftime('%Y', date_time) = '2017' THEN 1 END) AS in_2017
FROM traffic
GROUP BY month
ORDER BY month;


-- 
-- 1.3  Temperature on New Year's Day and Labor Day (2015 to 2017)
-- 

-- The holiday name only appears on the midnight row. If we filtered on
-- the name, we would miss most of the day. So we list the dates we want
-- and pick up every row from each of those days.
--
-- For 2017, we treat 1 January as the main New Year's Day. The file puts
-- the holiday name on 2 January, so we keep that date for reference.
DROP TABLE IF EXISTS holiday_dates;

CREATE TABLE holiday_dates (
    holiday_name TEXT,
    year         INTEGER,
    holiday_date TEXT,
    date_type    TEXT       -- 'main' or 'reference'
);

INSERT INTO holiday_dates (holiday_name, year, holiday_date, date_type)
VALUES
    ('New Years Day', 2015, '2015-01-01', 'main'),
    ('New Years Day', 2016, '2016-01-01', 'main'),
    ('New Years Day', 2017, '2017-01-01', 'main'),
    ('New Years Day', 2017, '2017-01-02', 'reference'),
    ('Labor Day',     2015, '2015-09-07', 'main'),
    ('Labor Day',     2016, '2016-09-05', 'main'),
    ('Labor Day',     2017, '2017-09-04', 'main');


-- One summary line for each holiday date.
-- LEFT JOIN keeps a date in the list even when the file has no data for it.
-- NULLIF turns a temperature of 0 into "missing", so it cannot drag down
-- the average or show up as the lowest value.
DROP VIEW IF EXISTS holiday_temperature;

CREATE VIEW holiday_temperature AS
SELECT
    h.holiday_name,
    h.year,
    h.holiday_date,
    h.date_type,
    COUNT(t.date_time)          AS total_rows,
    COUNT(DISTINCT t.date_time) AS hours_recorded,
    AVG(NULLIF(t.temp, 0))      AS average_temp_k,
    MIN(NULLIF(t.temp, 0))      AS lowest_temp_k,
    MAX(t.temp)                 AS highest_temp_k
FROM holiday_dates AS h
LEFT JOIN traffic AS t
       ON date(t.date_time) = h.holiday_date
GROUP BY
    h.holiday_name,
    h.year,
    h.holiday_date,
    h.date_type;


.print
.print === 1.3a How warm or cold was each holiday? (kelvin) ===

SELECT
    holiday_name,
    year,
    holiday_date,
    date_type,
    total_rows,
    hours_recorded,
    ROUND(average_temp_k, 2) AS average_temp_k,
    ROUND(lowest_temp_k, 2)  AS lowest_temp_k,
    ROUND(highest_temp_k, 2) AS highest_temp_k
FROM holiday_temperature
ORDER BY holiday_name DESC, holiday_date;


.print
.print === 1.3b How did each holiday change from the year before? ===

-- PARTITION BY compares New Year with New Year, and Labor Day with Labor Day.
-- An empty value means there was no earlier figure to compare with.
SELECT
    holiday_name,
    year,
    holiday_date,
    ROUND(average_temp_k, 2) AS average_temp_k,
    ROUND(
        average_temp_k
          - LAG(average_temp_k) OVER (PARTITION BY holiday_name ORDER BY year),
        2
    ) AS change_k
FROM holiday_temperature
WHERE date_type = 'main'
ORDER BY holiday_name DESC, year;


.print
.print === 1.3c Was holiday traffic different from a normal day? ===

-- To make a fair comparison, "normal" means the same hour of the day,
-- on the same day of the week, in the same month and year.
-- Holidays are left out of the normal figures.
--
-- Matching hour by hour matters because some holiday hours are missing
-- and others are repeated. A holiday row with no matching normal hour
-- is left out of the comparison.

WITH dates_with_holiday_name AS (
    SELECT DISTINCT date(date_time) AS holiday_date
    FROM traffic
    WHERE holiday <> 'None'
),
normal_hours AS (
    SELECT
        strftime('%Y-%m', date_time) AS year_month,
        strftime('%w', date_time)    AS day_number,     -- 0 is Sunday
        time(date_time)              AS hour_of_day,
        AVG(traffic_volume)          AS normal_traffic
    FROM traffic
    WHERE date(date_time) NOT IN (SELECT holiday_date FROM dates_with_holiday_name)
      AND date(date_time) NOT IN (SELECT holiday_date FROM holiday_dates)
    GROUP BY year_month, day_number, hour_of_day
)
SELECT
    h.holiday_name,
    h.holiday_date,
    h.date_type,
    CASE strftime('%w', h.holiday_date)
        WHEN '0' THEN 'Sun'
        WHEN '1' THEN 'Mon'
        WHEN '5' THEN 'Fri'
    END AS weekday,
    COUNT(*)                     AS rows_compared,
    ROUND(AVG(t.traffic_volume)) AS holiday_average,
    ROUND(AVG(n.normal_traffic)) AS normal_average,
    ROUND(
        100.0 * (SUM(t.traffic_volume) - SUM(n.normal_traffic)) / SUM(n.normal_traffic),
        1
    ) AS difference_pct          -- a minus sign means quieter than normal
FROM holiday_dates AS h
JOIN traffic AS t
  ON date(t.date_time) = h.holiday_date
JOIN normal_hours AS n
  ON  n.year_month  = strftime('%Y-%m', t.date_time)
  AND n.day_number  = strftime('%w', t.date_time)
  AND n.hour_of_day = time(t.date_time)
GROUP BY
    h.holiday_name,
    h.holiday_date,
    h.date_type
ORDER BY h.holiday_name DESC, h.holiday_date;


.print
.print === 1.3d Which hours are missing on each holiday? ===

-- First make a list of the 24 hours in a day (0 to 23).
-- Then pair every holiday date with every hour, and keep only
-- the pairs that we cannot find in the traffic table.
-- Dates with all 24 hours will not appear in this result.
WITH all_hours(hour_number) AS (
    VALUES
        (0),  (1),  (2),  (3),  (4),  (5),
        (6),  (7),  (8),  (9),  (10), (11),
        (12), (13), (14), (15), (16), (17),
        (18), (19), (20), (21), (22), (23)
)
SELECT
    h.holiday_date,
    COUNT(*)                          AS missing_hours,
    group_concat(a.hour_number, ', ') AS which_hours
FROM holiday_dates AS h
CROSS JOIN all_hours AS a
WHERE NOT EXISTS (
    SELECT 1
    FROM traffic AS t
    WHERE t.date_time = h.holiday_date || printf(' %02d:00:00', a.hour_number)
)
GROUP BY h.holiday_date
ORDER BY h.holiday_date;

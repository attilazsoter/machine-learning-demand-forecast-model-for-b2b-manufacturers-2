select
    d::date as date_day,
    extract(isodow from d)::smallint as iso_dow,
    extract(isoyear from d)::smallint as iso_year,
    extract(week from d)::smallint as iso_week,
    date_trunc('week', d::date)::date as week_start,
    date_trunc('month', d::date)::date as month_start,
    to_char(d, 'FMonth') as month_name,
    extract(quarter from d)::smallint as quarter,
    extract(year from d)::smallint as year,
    (extract(isodow from d) in (6, 7))::boolean as is_weekend
from generate_series(date '2011-01-01', date '2016-12-31', interval '1 day') as d

-- Stored seasonal-naive predictions must equal the snapshot's reference feature
-- for the SAME product-month. The naive model's prediction IS that feature by
-- definition, so any difference means the training script's row pairings broke -
-- the exact bug that once shipped 80,037 misattached predictions (the snapshot's
-- physical row order interleaved train/test months; key-uniqueness tests could
-- not see it because every (run, model, product, month) was still unique).
select
    l.product_code,
    l.target_month,
    l.predicted_demand,
    s.ref_seasonal_demand_avg
from {{ source('ml', 'forecast_lines') }} l
join {{ ref('fct_feature_snapshot_monthly') }} s
    on s.product_code = l.product_code
   and s.month = l.target_month
where l.model_name = 'seasonal_naive'
  and s.dataset_split in ('train', 'test')
  and abs(l.predicted_demand - s.ref_seasonal_demand_avg) > 0.001

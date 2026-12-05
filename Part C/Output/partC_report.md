```
Loaded subscribers: (2400, 17)  from /content/subscribers.csv
Loaded test scores: (480, 12)  from /content/test_scores.csv

==============================================================================
TASK 1 - K-means: inertia and silhouette for K = 2..8
==============================================================================
 K  inertia  silhouette
 2   3728.2       0.420
 3   2813.0       0.346
 4   2193.9       0.340
 5   1781.1       0.343
 6   1502.5       0.344
 7   1292.8       0.364
 8   1191.4       0.336

Reading the elbow: inertia drops steeply from K=2 to K=3 and K=4 (about 3728 ->
2813 -> 2194), then the gains shrink (K=5 ~1781, K=6 ~1503, K=7 ~1293, K=8 ~1191);
the bend is around K=4. Silhouette is flat across K=3-5 (0.346 / 0.340 / 0.343),
so it does not separate them. Chosen K = 4: it sits at the elbow, its silhouette
is within 0.01 of K=3 and K=5, and four segments map to clearly different
business stories (Premium, At-Risk, Loyal and an engaged/mid group) while K=3
merges groups that need different actions and K=5 splits hairs.

Why K=8 always has lower inertia than K=2: inertia is the within-cluster sum of
squared distances, and adding clusters can only shrink (or keep) every point's
distance to its nearest centre - at K=n it would be zero - so inertia falls
monotonically and cannot pick K on its own. K=2 has the best silhouette here
because the data has one dominant coarse split (e.g. low-tenure / low-recharge vs
the rest) and there is no sharply separated finer structure, so any further
split cuts through dense regions and lowers cohesion/separation. Neither fact
alone picks K: inertia always favours more clusters and silhouette here favours
the trivially coarse K=2, so we combine the elbow, silhouette and whether the
segments are actionable for the business.

==============================================================================
TASK 2 - Profile, name and assign (K = 4)
==============================================================================
            size  mean_tenure_months  mean_hours_per_week  mean_monthly_recharge_inr  churn_rate        segment_name                                     flag
segment_id                                                                                                                                                   
0            593              23.583                7.077                    301.325       0.224  Engaged Mainstream                                         
1            543              34.162               22.239                    559.727       0.134      Loyal Veterans                                         
2            480              34.202               33.639                    942.323       0.106             Premium  PREMIUM (highest mean monthly recharge)
3            784               6.316               14.851                    513.508       0.328             At-Risk             AT-RISK (highest churn rate)

Recommended actions:
  Segment 0 - Engaged Mainstream: Grow: bundle HD/sports add-ons and nudge towards a higher plan.
  Segment 1 - Loyal Veterans: Reward and upsell: tenure rewards, add-on and annual-plan offers, referral incentives.
  Segment 2 - Premium: Protect: VIP support line, early access to HD/sports bundles, loyalty perks - do not discount.
  Segment 3 - At-Risk: Intervene: proactive retention call, targeted win-back offer or plan downgrade option, fix support issues; onboard new joiners.

Note: cluster numbers (0, 1, 2, ...) are only labels with no order or ranking; they can change with the seed or K. Churn was used only to DESCRIBE segments, never to build them.

==============================================================================
TASK 2 (cont.) - Assign a new subscriber by hand
==============================================================================
Scaled new subscriber: [-1.2063 -0.3226 -0.1429]
  distance to centroid 3 (At-Risk): 0.153
  distance to centroid 0 (Engaged Mainstream): 1.708
  distance to centroid 1 (Loyal Veterans): 2.094
  distance to centroid 2 (Premium): 3.117
Nearest centroid by hand: 3 (At-Risk); kmeans.predict: 3 (At-Risk) -> agree = True

Wrote /content/outputs/segments.csv (2400 rows)

==============================================================================
TASK 3(a) - Correlation matrix and pairs with |r| > 0.9
==============================================================================
                        hours_watched_per_week  hd_hours_per_week  sports_hours_per_week  channels_watched
hours_watched_per_week                   1.000              0.979                  0.947             0.938
hd_hours_per_week                        0.979              1.000                  0.927             0.921
sports_hours_per_week                    0.947              0.927                  1.000             0.891
channels_watched                         0.938              0.921                  0.891             1.000

Pairs with |correlation| > 0.9:
  hours_watched_per_week - hd_hours_per_week: 0.979
  hours_watched_per_week - sports_hours_per_week: 0.947
  hours_watched_per_week - channels_watched: 0.938
  hd_hours_per_week - sports_hours_per_week: 0.927
  hd_hours_per_week - channels_watched: 0.921

==============================================================================
TASK 3(b) - Spend model (churned = 0 only): LinearRegression, Ridge, Lasso
==============================================================================
Rows: train = 1508, test = 378
           model  best_alpha  cv_R2  test_R2  test_MAE  test_RMSE
LinearRegression         NaN 0.9941    0.993     20.16      24.70
           Ridge        0.01 0.9941    0.993     20.16      24.70
           Lasso        0.10 0.9941    0.993     20.11      24.65

==============================================================================
TASK 3(c) - Coefficients Lasso sets exactly to zero
==============================================================================
                         Linear    Ridge    Lasso
monthly_recharge_inr    269.902  269.898  269.600
tenure_months             0.008    0.008    0.000
hours_watched_per_week   -5.194   -5.182   -0.000
hd_hours_per_week        33.833   33.826   30.980
sports_hours_per_week    25.160   25.158   23.867
channels_watched          0.981    0.981    0.000
support_calls_90d        -1.026   -1.026   -0.931

Lasso coefficients exactly zero: ['tenure_months', 'hours_watched_per_week', 'channels_watched']

Why: the L1 penalty charges for every unit of |coefficient|, so when several
features carry nearly the same information (hours, HD hours, sports hours and
channels are correlated above 0.9) the model can get the same fit by keeping one
and zeroing the rest, which lowers the penalty at almost no cost in error. Which
of the redundant features survives is a near-tie, so Lasso's corner solutions
drop the ones that add the least unique signal; Ridge only shrinks them.

==============================================================================
TASK 3(d) - Stability experiment (coef of hours_watched_per_week)
==============================================================================
Subsample  LinearReg coef   Ridge(30) coef
    k=0          -5.731          13.260
    k=1          -1.712          15.554
    k=2          -4.839          13.581
    k=3          -7.736          13.024
    k=4          -4.733          13.786

Population std (np.std, ddof=0): LinearRegression = 1.945, Ridge(alpha=30) = 0.896
(Sample std, ddof=1, for reference: 2.175 vs 1.001)

Interpretation: with highly correlated features, ordinary least squares can trade
weight between near-duplicate columns, so the individual coefficient of
hours_watched_per_week swings a lot between resamples while the predictions stay
equally good. Ridge shrinks and spreads weight across correlated features, so its
coefficient is much steadier. Individual coefficients of correlated features
should therefore not be read as 'the effect of that feature'; trust predictions
and the group of features together, not single coefficients.

==============================================================================
TASK 4 - Revenue at risk (Part B test set)
==============================================================================
subscriber_id  churn_probability  predicted_next_recharge_inr  revenue_at_risk_inr   segment_name  churned
      TP00798               0.82                       973.55               795.99        Premium        1
      TP02346               0.73                      1012.06               735.79        Premium        1
      TP02228               0.58                      1194.10               695.89        Premium        1
      TP00923               0.53                      1298.76               690.81        Premium        1
      TP00986               0.70                       908.66               640.20        At-Risk        1
      TP00453               0.58                      1037.07               597.15        At-Risk        1
      TP00061               0.69                       866.39               596.67        At-Risk        1
      TP01620               0.65                       893.39               583.63        At-Risk        1
      TP00188               0.66                       784.09               515.33 Loyal Veterans        1
      TP02317               0.44                      1116.04               494.27        Premium        1
      TP01548               0.37                      1320.75               483.71        Premium        0
      TP01015               0.40                      1195.13               480.60        Premium        0
      TP00834               0.65                       726.82               473.37        At-Risk        1
      TP00447               0.44                      1059.25               469.76        At-Risk        0
      TP02113               0.75                       621.59               463.35 Loyal Veterans        1

Sum of revenue at risk for the 15: INR 8,716.52
Of these 15, 12 actually churned (base rate in test set = 21.5%). Bar: at least 9 -> MET

Wrote /content/outputs/retention_priority.csv (15 rows)

README note: This priority list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.
```

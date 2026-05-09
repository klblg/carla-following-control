# Experiment design copied from the OVM-model 15-vehicle setup

## Vehicle configuration

The traffic flow contains 15 vehicles in one lane.

| Role | Vehicle ID | Meaning |
|---|---:|---|
| upstream connected vehicle | 2 | `q`, provides historical speed input |
| direct preceding vehicle | 8 | `p`, preceding vehicle of controlled car |
| controlled vehicle | 9 | `h`, ego / host vehicle |

## Baseline and proposed groups

### Baseline / No-Model

All vehicles use the OVM car-following controller:

\[
a_i=\alpha(V_{opt}(d_i)-v_i)+\beta(v_{i-1}-v_i)
\]

This exactly represents the no-learning baseline.

### Proposed / With-Model

Vehicles 1-8 and 10-15 still use OVM. Only vehicle 9 is replaced by the proposed controller after the warm-up stage:

\[
V_q^{past}(5s) \rightarrow \hat V_p(10s) \rightarrow w \rightarrow MPC(1s) \rightarrow a_h
\]

The model uses:

- `q = vehicle 2`
- `p = vehicle 8`
- `h = vehicle 9`
- `dt = 0.05 s`
- `MPC horizon = 20`, i.e. 1 s rolling horizon
- predictor horizon = 200, i.e. 10 s speed prediction

## Fairness rule

The two groups share:

- the same initial vehicle positions and speeds;
- the same leader speed profile;
- the same OVM parameters for all non-controlled vehicles;
- the same vehicle kinematic update;
- the same time step;
- the same safety thresholds;
- the same metrics and plotting pipeline.

The only difference is the vehicle-9 controller:

- Baseline: vehicle 9 uses OVM.
- Proposed: vehicle 9 uses the trained model.

## Figures generated

For each scenario, the script generates:

1. spatial-temporal speed-colored trajectory diagram;
2. all-vehicle velocity overview, emphasizing vehicles 2, 8, and 9;
3. controlled vehicle curves: velocity, acceleration, gap, TTC, jerk;
4. dynamic weights and prediction curve for the proposed method;
5. vehicle-time speed heatmaps;
6. summary metric heatmaps and improvement heatmap.

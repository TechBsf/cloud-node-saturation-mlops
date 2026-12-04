import numpy as np
from sklearn.linear_model import LinearRegression

from scripts.generate_data import COEFFICIENTS, NOISE_STD, OUTPUT, generate, to_csv_text
from src.data.processing import validate_training_data
from src.schema import FEATURES, TARGET, ComputeNodeTelemetry


def test_committed_csv_matches_generator():
    committed = OUTPUT.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert committed == to_csv_text(generate())


def test_generator_is_deterministic_and_valid():
    df = generate(n_rows=300, seed=7)
    assert df.equals(generate(n_rows=300, seed=7))
    assert list(df.columns) == [*FEATURES, TARGET]
    validate_training_data(df, FEATURES, TARGET)
    for row in df[FEATURES].head(50).to_dict("records"):
        ComputeNodeTelemetry(**row)  # every row satisfies the API contract


def test_linear_model_recovers_documented_process():
    df = generate(n_rows=20_000, seed=1)
    model = LinearRegression().fit(df[FEATURES], df[TARGET])
    expected = np.array([COEFFICIENTS.get(feature, 0.0) for feature in FEATURES])
    np.testing.assert_allclose(model.coef_, expected, atol=2e-4)
    residual_std = float(np.std(df[TARGET] - model.predict(df[FEATURES])))
    assert abs(residual_std - NOISE_STD) < 0.002

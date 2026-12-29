import numpy as np

from tensoraerospace.agent.ihdp.Incremental_model import IncrementalModel


def test_incremental_model_identify_and_evaluate():
    selected_states = ["alpha"]
    selected_input = ["u"]
    number_time_steps = 5

    inc = IncrementalModel(
        selected_states,
        selected_input,
        number_time_steps,
        discretisation_time=0.1,
        input_magnitude_limits=1,
        input_rate_limits=10,
    )

    # seed previous values to avoid rate limiting corner-cases
    inc.xt_1 = np.array([[0.0]])
    inc.ut_1 = np.array([[0.0]])

    xt = np.array([[0.1]])
    ut = np.array([[0.05]])
    G = inc.identify_incremental_model_LS(xt, ut)
    assert G.shape == (1, 1)

    xt1_est = inc.evaluate_incremental_model()
    assert xt1_est.shape == (1, 1)
    assert np.isfinite(xt1_est).all()


def test_constant_input_has_no_increment_after_memorizing_measurement():
    model = IncrementalModel(["x"], ["u"], 8)
    model.G[:] = 2.0
    for _ in range(3):
        predicted = model.evaluate_incremental_model([3.0], [0.5])
        np.testing.assert_allclose(predicted, [[3.0]])
        model.update_incremental_model_attributes()


def test_first_clipped_input_has_no_prior_for_a_delta():
    model = IncrementalModel(["x"], ["u"], 8, input_magnitude_limits=1.0)
    model.G[:] = 2.0
    predicted = model.evaluate_incremental_model([3.0], [6.0])
    np.testing.assert_allclose(predicted, [[3.0]])


def test_first_stored_delta_after_clipping():
    model = IncrementalModel(["x"], ["u"], 8, input_magnitude_limits=1.0)
    model.identify_incremental_model_LS([3.0], [6.0])
    np.testing.assert_allclose(model.store_delta_ut[:, 0], [0.0])


def test_no_fictitious_control_effectiveness_from_initial_saturation():
    model = IncrementalModel(["x"], ["u"], 8, input_magnitude_limits=1.0)
    model.identify_incremental_model_LS([3.0], [6.0])
    model.update_incremental_model_attributes()
    model.identify_incremental_model_LS([4.0], [6.0])
    np.testing.assert_allclose(model.store_input[0, :2], [1.0, 1.0])
    np.testing.assert_allclose(model.G, [[0.0]])


def test_preview_does_not_replace_the_last_measured_command_or_state():
    model = IncrementalModel(
        ["x"], ["u"], 8, discretisation_time=0.1, input_rate_limits=1.0
    )
    model.F[:] = 1.0
    model.G[:] = 2.0
    x = np.array([1.0])
    model.evaluate_incremental_model(x, [0.5])
    model.evaluate_incremental_model([0.7])
    model.update_incremental_model_attributes()
    x[0] = 2.0
    estimate = model.evaluate_incremental_model(x, [1.0])
    np.testing.assert_allclose(estimate, [[2.0 + 1.0 + 2.0 * 0.1]])

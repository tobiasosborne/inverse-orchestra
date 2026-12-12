from scripts.duet_grade import average, paired


def test_equal_weight_by_performance_not_by_number_of_attacks():
    table = [{"id": "a", "value": 0.8}, {"id": "a", "value": 0.6}, {"id": "b", "value": 0.3}]
    score = average(table)
    assert score["mean"] == 0.5
    comparisons = {
        "fusion": {"player": score},
        "grouped": {"player": {"by_piece": {"a": 0.4, "b": 0.5}}},
    }
    delta = paired(comparisons, "grouped")
    assert delta["wins"] == delta["losses"] == 1
    assert delta["interval"][0] < 0 < delta["interval"][1]

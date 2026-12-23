"""Policy maths: target level, inventory position, order quantity (D76)."""

import numpy as np
import pytest

from dfio.inventory.policy import inventory_position, order_quantity, target_level


def test_target_level_rounds_up_to_whole_units():
    assert target_level([0.0, 3.0, 3.2, 7.0000001]).tolist() == [0, 3, 4, 7]
    assert target_level([3.0]).dtype == np.int64


@pytest.mark.parametrize("bad", [[-1.0], [np.nan], [np.inf]])
def test_target_level_rejects_invalid_quantiles(bad):
    with pytest.raises(ValueError):
        target_level(bad)


def test_order_uses_inventory_position_not_on_hand():
    ip = inventory_position([8, 5], [12, 9])
    assert ip.tolist() == [20, 14]
    assert order_quantity([20, 18], ip).tolist() == [0, 4]  # on hand alone would order 12 and 13


def test_no_negative_order_when_target_falls():
    assert order_quantity([10], [13]).tolist() == [0]

from decimal import Decimal

import pytest

from auto_clip.config import ProviderConnection
from auto_clip.jobs.history import _estimate


@pytest.mark.parametrize(("inputs", "cached", "price"), [
    (24000, 5000, "0.0048"),
    (40000, 5000, "0.024"),
    (300000, 5000, "0.36"),
])
def test_flash_cost_uses_the_full_input_tier_with_cache_discount(inputs, cached, price):
    connection = ProviderConnection(
        type="bailian", api_key_env="KEY", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    usage = {"input_tokens": inputs, "cached_input_tokens": cached, "output_tokens": 1000}
    assert _estimate(connection, "qwen3.7-flash", usage) == Decimal(price)

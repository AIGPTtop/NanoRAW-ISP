"""面向 INT8 部署的透明伪量化感知训练 (QAT) 模块。"""

from .fake_quant import (
    FakeQuantWeightPerChannel,
    FakeQuantActPerTensor,
    QATConv2d,
    prepare_qat_model,
    convert_qat_to_float,
)

__all__ = [
    "FakeQuantWeightPerChannel",
    "FakeQuantActPerTensor",
    "QATConv2d",
    "prepare_qat_model",
    "convert_qat_to_float",
]
